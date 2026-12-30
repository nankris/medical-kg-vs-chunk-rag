"""B2 closed-packet evaluation. No GPU imports during offline self-test."""

import argparse
import gc
import hashlib
import json
import math
import os
import re
import statistics
import time
from collections import Counter, defaultdict
from datetime import date as calendar_date
from pathlib import Path

DATA = Path(__file__).with_name("b2_medical_kg_120.jsonl")
MODELS = {
    "4B": ("Qwen/Qwen3-4B", "1cfa9a7208912126459214e8b04321603b3df60c"),
    "8B": ("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"),
}
BGE = "BAAI/bge-base-en-v1.5"
BGE_REV = "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a"
DRAWS = 10000
SEED = 2846


def select(cases, pilot):
    if not pilot:
        return cases
    pub = [
        next(c for c in cases if c["answer"] == a and c["group"] == "pubmed")
        for a in ("yes", "no", "maybe")
    ]
    return pub + [
        next(c for c in cases if c["case_id"] == i) for i in ("T000", "T002", "T009")
    ]


def words(text):
    return re.findall(r"\w+", text.lower())


def chunks(c):
    out = []
    for d in c["documents"]:
        tokens = list(re.finditer(r"\S+", d["text"]))
        for start in range(0, len(tokens), 96):
            span = d["text"][
                tokens[start].start() : tokens[min(start + 119, len(tokens) - 1)].end()
            ]
            out.append(dict(d, text=span))
            if start + 120 >= len(tokens):
                break
    return out


def hybrid(q, docs, dense):
    bags = [Counter(words(d["text"])) for d in docs]
    sizes = [sum(b.values()) for b in bags]
    avg = statistics.mean(sizes)
    sparse = [0.0] * len(docs)
    for t in set(words(q)):
        df = sum(t in b for b in bags)
        idf = math.log(1 + (len(bags) - df + 0.5) / (df + 0.5))
        for i, b in enumerate(bags):
            sparse[i] += (
                idf * b[t] * 2.5 / (b[t] + 1.5 * (0.25 + 0.75 * sizes[i] / avg))
            )

    def scale(xs):
        lo, hi = min(xs), max(xs)
        return [(x - lo) / (hi - lo or 1) for x in xs]

    return [
        0.45 * a + 0.35 * b + 0.20 * r
        for a, b, r in zip(
            scale(dense),
            scale(sparse),
            scale(
                [
                    calendar_date.fromisoformat(d["date"]).toordinal()
                    if d["date"]
                    else 0
                    for d in docs
                ]
            ),
        )
    ]


def retrieve(c, embedder, arm, k):
    docs = chunks(c)
    q = c["question"]
    vectors = embedder.encode(
        ["Represent this sentence for searching relevant passages: " + q]
        + [d["text"] for d in docs],
        normalize_embeddings=True,
        batch_size=8,
        show_progress_bar=False,
    )
    scores = (vectors[1:] @ vectors[0]).tolist()
    if arm == "B":
        scores = hybrid(q, docs, scores)
        if c.get("as_of"):
            for i, d in enumerate(docs):
                if d["date"] > c["as_of"]:
                    scores[i] = -1
    ranked = sorted(range(len(docs)), key=scores.__getitem__, reverse=True)
    return [docs[i] for i in ranked if arm != "B" or scores[i] >= 0][:k]


def display(docs):
    return "\n".join(f"[{d['id']} {d['date'] or 'undated'}] {d['text']}" for d in docs)


def parse(raw):
    try:
        value = json.loads(raw.strip().removeprefix("```json").removesuffix("```"))
        return value if isinstance(value, dict) else {}
    except ValueError:
        return {}


def extraction(c):
    spec = (
        """Extract one finding per study relevant to the question. Entity = study topic,
relation = supports, refutes or uncertain relative to the question, target = outcome.
Use exact RESULTS text as evidence, up to 35 words. Date is null."""
        if c["group"] == "pubmed"
        else """Use these directed edges only, with exact identifiers and condition text:
lot maps_to model (stock register), lot has_condition condition (encounter),
model permits condition OR model contraindicates condition (each notice),
new notice ID supersedes old notice ID (each explicit replacement).
Use IDs like M12345, L12345 and N123 without prefixes like 'Model'.
Copy each full document as evidence_span, including for supersedes. Include all dates, even future."""
    )
    return (
        'Extract evidence as JSON only {"facts":[["entity","relation","target",'
        '"effective_date","evidence_span","D1"]]}. Use document dates (YYYY-MM-DD). '
        + spec
        + "\nQuestion: "
        + c["question"]
        + "\n"
        + display(c["documents"])
    )


def norm(s):
    return " ".join(s.lower().split())


def resolve(c, raw):
    """Return evidence visible to synthesis and a trace of validated edges."""
    docs = {d["id"]: d for d in c["documents"]}
    pub = c["group"] == "pubmed"
    relations = (
        {"supports", "refutes", "uncertain"}
        if pub
        else {"maps_to", "has_condition", "permits", "contraindicates", "supersedes"}
    )
    edges = []
    for row in raw if isinstance(raw, list) else []:
        if not isinstance(row, list) or len(row) != 6:
            continue
        a, r, b, date, s, i = row
        if not all(isinstance(x, str) and x.strip() for x in (a, r, b, s, i)):
            continue
        d = docs.get(i)
        if (
            not d
            or r not in relations
            or date != d["date"]
            or len(s) < 12
            or norm(s) not in norm(d["text"])
        ):
            continue
        if not pub and (
            not isinstance(date, str)
            or date > c["as_of"]
            or any(norm(x) not in norm(s) for x in (a, b))
        ):
            continue
        if not pub:
            # Reject inverted polarity, alternate-model mappings and reversed notice links.
            patterns = {
                "maps_to": rf"lot {re.escape(norm(a))} corresponds to model {re.escape(norm(b))}\b",
                "has_condition": rf"confirmed condition: {re.escape(norm(b))}\. selected lot: {re.escape(norm(a))}\b",
                "supersedes": rf"notice {re.escape(norm(a))}\..*supersedes {re.escape(norm(b))}\b",
                "permits": r"use (permitted|authorized|allowed)",
                "contraindicates": r"use (prohibited|contraindicated)|do not use",
            }
            if not re.search(patterns[r], norm(s)):
                continue
        edge = (a, r, b, date, s, i)
        if edge not in edges:
            edges.append(edge)

    def render(e, status):
        a, r, b, date, s, i = e
        return {"id": i, "date": date, "text": s, "fact": f"{status}: {a} {r} {b}"}

    if pub:
        return [render(e, "study") for e in edges], edges
    lot = re.search(r"\bL\d+\b", c["question"])[0]

    def unique(items):
        return items[0] if len(items) == 1 else None

    mapping, condition = [
        unique([e for e in edges if e[:2] == (lot, r)])
        for r in ("maps_to", "has_condition")
    ]
    if not mapping or not condition:
        return [], edges
    scoped = {}
    for e in edges:
        if (
            e[1] in ("permits", "contraindicates")
            and e[0] == mapping[2]
            and norm(e[2]) == norm(condition[2])
        ):
            code = re.match(r"Notice (N\d+)\.", docs[e[5]]["text"])
            if code:
                if code[1] in scoped:
                    return [], edges
                scoped[code[1]] = e
    links = [
        e
        for e in edges
        if e[1] == "supersedes"
        and e[0] in scoped
        and e[2] in scoped
        and scoped[e[0]][5] == e[5]
        and e[3] > scoped[e[2]][3]
    ]
    link = unique(links)
    if not link or len(scoped) != 2:
        return [], edges
    active, old = scoped[link[0]], scoped[link[2]]
    return [
        render(mapping, "scope"),
        render(condition, "scope"),
        render(active, "controlling"),
        render(link, "replacement"),
        render(old, "historical only"),
    ], edges


def synthesis(c, docs):
    spec = (
        "Infer the most relevant study’s conclusion. Answer yes, no or maybe. "
        "Set conflict to null. Cite a verbatim excerpt from its RESULTS."
        if c["group"] == "pubmed"
        else "Fictional safety exercise. Use the applicable notice at the question date. "
        "Answer yes or no. Set conflict to true only for a reversal, false for reaffirmation. "
        "Cite stock mapping, encounter condition, controlling and prior decisions. "
        "Include action text in both notice quotes."
    )
    evidence = "\n".join(d.get("fact", "") + " " + display([d]) for d in docs)
    return (
        spec + ' Return JSON only {"answer":"yes|no|maybe|unknown","conflict":true,'
        '"citations":[["D1","exact quote of at least 12 characters"]]}. '
        "Use unknown if evidence is insufficient.\n" + c["question"] + "\n" + evidence
    )


def grounded(c, p, visible):
    citations = p.get("citations")
    if not isinstance(citations, list) or not citations:
        return False
    required = set(c["support"])
    seen = set()
    for pair in citations:
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or not all(isinstance(x, str) for x in pair)
        ):
            return False
        i, s = pair
        s = norm(s)
        if (
            i not in required
            or len(s) < 12
            or not any(i == d["id"] and s in norm(d["text"]) for d in visible)
        ):
            return False
        doc = next(d for d in c["documents"] if d["id"] == i)
        if c["group"] == "pubmed":
            if not any(
                s in norm(line)
                for line in doc["text"].splitlines()
                if line.startswith("RESULTS:")
            ):
                return False
        elif doc["text"].startswith("Notice"):
            if not re.search(
                r"use (?:permitted|authorized|allowed|prohibited|contraindicated)|do not use",
                s,
            ):
                return False
        elif doc["text"].startswith("Stock"):
            if not re.search(r"l\d+ corresponds to model m\d+", s):
                return False
        elif norm(doc["text"].split("Confirmed condition: ")[1].split(".")[0]) not in s:
            return False
        seen.add(i)
    return seen == required


def evaluate(c, p, visible):
    temporal = c["group"] == "temporal"
    ans = p.get("answer")
    correct = ans == c["answer"]
    hit = p.get("conflict") is c["conflict"]
    cited = grounded(c, p, visible)
    return {
        "accuracy": int(correct),
        "grounding": int(cited),
        "grounded_correct": int(correct and cited),
        "unanswered": int(
            ans not in (("yes", "no") if temporal else ("yes", "no", "maybe"))
        ),
        "update_accuracy": int(correct) if temporal else None,
        "joint_temporal_accuracy": int(correct and hit) if temporal else None,
        "conflict_accuracy": int(hit) if temporal else None,
        "reversal_recall": int(hit) if c["conflict"] else None,
        "reaffirmation_specificity": int(hit) if c["conflict"] is False else None,
        "stale_advice": int(ans == c["stale"]) if c["stale"] else None,
    }


class Generator:
    def __init__(self, size):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        name, rev = MODELS[size]
        self.tok = AutoTokenizer.from_pretrained(name, revision=rev)
        kwargs = {}
        if size == "8B":
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16,
            )
        self.model = AutoModelForCausalLM.from_pretrained(
            name,
            revision=rev,
            dtype=torch.float16,
            device_map={"": 0},
            attn_implementation="sdpa",
            **kwargs,
        ).eval()

    def call(self, prompt, limit):
        import torch

        text = self.tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = self.tok(text, return_tensors="pt", add_special_tokens=False).to(
            "cuda"
        )
        n = inputs.input_ids.shape[1]
        with torch.inference_mode():
            output = self.model.generate(
                **inputs,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                max_new_tokens=limit,
                pad_token_id=self.tok.eos_token_id,
            )[0, n:]
        return {
            "raw": self.tok.decode(output, skip_special_tokens=True),
            "prompt_tokens": n,
            "generated_tokens": len(output),
            "at_limit": len(output) == limit,
        }


def trial(c, arm, gen, embedder, k, sync):
    sync()
    start = time.perf_counter()
    calls, edges = [], []
    if arm == "C":
        calls.append(gen.call(extraction(c), 1536))
        visible, edges = resolve(c, parse(calls[0]["raw"]).get("facts"))
    else:
        visible = retrieve(c, embedder, arm, k)
    calls.append(gen.call(synthesis(c, visible), 512))
    sync()
    elapsed = time.perf_counter() - start
    pred = parse(calls[-1]["raw"])
    metrics = evaluate(c, pred, visible)
    for key in ("prompt_tokens", "generated_tokens"):
        metrics[key] = sum(x[key] for x in calls)
    metrics.update(
        total_tokens=metrics["prompt_tokens"] + metrics["generated_tokens"],
        latency_s=elapsed,
        invalid_json=int(any(not parse(x["raw"]) for x in calls)),
    )
    return {
        "case_id": c["case_id"],
        "arm": arm,
        "metrics": metrics,
        "prediction": pred,
        "calls": calls,
        "visible": visible,
        "edges": edges,
    }


def summarize(cases, rows):
    """Resample paired case clusters within strata, preserving endpoint eligibility."""
    import numpy as np

    rng = np.random.default_rng(SEED)
    report = {}
    for group in ("all", "pubmed", "temporal"):
        subset = [c for c in cases if group in ("all", c["group"])]
        report[group] = results = {}
        for metric in next(iter(rows.values()))["metrics"]:
            eligible = [
                c
                for c in subset
                if rows[c["case_id"], "A"]["metrics"][metric] is not None
            ]
            if not eligible:
                continue
            samples = np.zeros((DRAWS, 3))
            counts = np.zeros(DRAWS)
            point = np.zeros(3)
            clusters = 0
            for stratum in ("pubmed", "temporal"):
                units = defaultdict(list)
                for c in eligible:
                    if c["group"] == stratum:
                        units[c["cluster"]].append(
                            [rows[c["case_id"], a]["metrics"][metric] for a in "ABC"]
                        )
                n = len(units)
                if not n:
                    continue
                clusters += n
                draws = rng.multinomial(n, [1 / n] * n, size=DRAWS)
                sums = np.array([np.sum(unit, axis=0) for unit in units.values()])
                point += sums.sum(axis=0)
                samples += draws @ sums
                counts += draws @ np.array(list(map(len, units.values())))
            samples /= counts[:, None]
            point /= len(eligible)
            entry = results[metric] = {"n": len(eligible), "clusters": clusters}
            for key, weights in {
                "A": [1, 0, 0],
                "B": [0, 1, 0],
                "C": [0, 0, 1],
                "B-A": [-1, 1, 0],
                "C-A": [-1, 0, 1],
                "C-B": [0, -1, 1],
            }.items():
                entry[key] = {
                    "mean": float(point @ weights),
                    "ci95": np.quantile(samples @ weights, [0.025, 0.975]).tolist(),
                }
    return report


def save(path, value):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def run(args, cases):
    import bitsandbytes
    import sentence_transformers as st
    import torch
    import transformers

    if not torch.cuda.is_available():
        raise SystemExit("Select a CUDA runtime or use --self-test.")
    torch.manual_seed(SEED)
    for size in args.models:
        folder = args.out / ("pilot" if args.pilot else "full") / size
        folder.mkdir(exist_ok=True, parents=True)
        manifest = {
            "model": list(MODELS[size]),
            "bge": BGE_REV,
            "k": args.k,
            "seed": SEED,
            "dataset": hashlib.sha256(DATA.read_bytes()).hexdigest(),
            "runner": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "gpu": torch.cuda.get_device_name(),
            "torch": str(torch.__version__),
            "transformers": transformers.__version__,
            "bnb": bitsandbytes.__version__,
            "sentence_transformers": st.__version__,
            "draws": DRAWS,
        }
        path = folder / "manifest.json"
        if path.exists() and json.loads(path.read_text()) != manifest:
            raise SystemExit(
                f"Incompatible checkpoints in {folder}. Choose a fresh --out."
            )
        save(path, manifest)
        rows = {}
        gen = embedder = None
        for j, c in enumerate(cases):
            for arm in ("ABC", "BCA", "CAB")[j % 3]:
                key = c["case_id"], arm
                path = folder / f"{key[0]}_{arm}.json"
                if path.exists():
                    row = json.loads(path.read_text())
                    if (row["case_id"], row["arm"]) != key:
                        raise ValueError(f"Mismatched checkpoint {path}")
                else:
                    if gen is None:
                        embedder = st.SentenceTransformer(
                            BGE, revision=BGE_REV, device="cuda"
                        ).half()
                        gen = Generator(size)
                    row = trial(c, arm, gen, embedder, args.k, torch.cuda.synchronize)
                    save(path, row)
                    print(size, *key, row["metrics"], flush=True)
                rows[key] = row
        save(folder / "summary.json", summarize(cases, rows))
        del gen, embedder
        gc.collect()
        torch.cuda.empty_cache()


def self_test(cases):
    assert len({c["case_id"] for c in cases}) == len(cases) == 120
    assert Counter(c["answer"] for c in cases if c["group"] == "pubmed") == {
        "yes": 20,
        "no": 20,
        "maybe": 20,
    }
    assert sum(c["stale"] == "yes" for c in cases) == 24
    assert sum(c["conflict"] is True for c in cases) == 48
    assert len(select(cases, True)) == 6
    for c in cases:
        docs = {d["id"]: d for d in c["documents"]}
        assert 4 <= len(docs) == len(c["documents"]) <= 6
        assert set(c["support"]) <= docs.keys()
        assert len(hybrid(c["question"], chunks(c), [0.5] * len(chunks(c)))) == len(
            chunks(c)
        )
        p = {"answer": c["answer"], "conflict": c["conflict"]}
        if c["group"] == "pubmed":
            assert len({d["pmid"] for d in docs.values()}) == 4
            (i,) = c["support"]
            s = next(
                x for x in docs[i]["text"].splitlines() if x.startswith("RESULTS:")
            )
            p["citations"] = [[i, s[:60]]]
            visible, _ = resolve(
                c, [["study", "uncertain", "outcome", None, s[:60], i]]
            )
        else:
            # Independent oracle reads all notices, including wrong models and future dates.
            facts = []
            for i, d in docs.items():
                s = d["text"]

                def add(a, r, b, facts=facts, d=d, s=s, i=i):
                    facts.append([a, r, b, d["date"], s, i])

                if s.startswith("Notice"):
                    m = re.search(r"M\d+", s)[0]
                    r = (
                        "contraindicates"
                        if re.search("Do not use|prohibited|contraindicated", s)
                        else "permits"
                    )
                    add(m, r, s.split("Condition: ")[1].split(".")[0])
                    ids = re.findall(r"N\d+", s)
                    if len(ids) == 2:
                        add(ids[0], "supersedes", ids[1])
                elif s.startswith("Stock"):
                    add(re.search(r"L\d+", s)[0], "maps_to", re.search(r"M\d+", s)[0])
                else:
                    add(
                        re.search(r"L\d+", s)[0],
                        "has_condition",
                        s.split("condition: ")[1].split(".")[0],
                    )
            visible, _ = resolve(c, facts[::-1])
            flipped = [
                [
                    a,
                    {"permits": "contraindicates", "contraindicates": "permits"}.get(
                        r, r
                    ),
                    *rest,
                ]
                for a, r, *rest in facts
            ]
            assert not resolve(c, flipped)[0]
            assert [d["id"] for d in visible] == [*c["support"][:3], *c["support"][2:]]
            assert (" permits " in visible[2]["fact"]) == (c["answer"] == "yes")
            assert (" permits " in visible[4]["fact"]) == (c["answer"] == "yes") ^ c[
                "conflict"
            ]
            assert not resolve(c, [e for e in facts if e[1] != "supersedes"])[0]
            assert not resolve(c, [e for e in facts if e[1] != "maps_to"])[0]
            p["citations"] = [[i, docs[i]["text"]] for i in c["support"]]
            if c["stale"]:
                assert evaluate(c, {"answer": "yes"}, [])["stale_advice"] == 1
        assert evaluate(c, p, visible)["grounded_correct"] == 1
        assert not grounded(c, p, [])
        assert not grounded(c, {"citations": [["D1", "fabricated evidence"]]}, visible)
    assert parse("bad") == {}
    print(
        "PASS: 120 packets, pilot, chunking, BM25 fusion, temporal oracle, citations and safety"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--out", type=Path, default=Path("/content/b2_out"))
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()
    if args.k < 1:
        parser.error("--k must be positive")
    cases = [json.loads(line) for line in DATA.read_text().splitlines()]
    if args.self_test:
        self_test(cases)
    else:
        run(args, select(cases, args.pilot))
