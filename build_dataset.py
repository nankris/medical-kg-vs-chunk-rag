"""Rebuild with uv run --python 3.13 --with pyarrow python build_dataset.py."""

import hashlib
import json
import math
import random
import re
import sys
import urllib.request
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

REV = "9001f2853fb87cab8d220904e0de81ac6973b318"
URL = f"https://huggingface.co/datasets/qiaojin/PubMedQA/resolve/{REV}/pqa_labeled/train-00000-of-00001.parquet"
SHA = "3d56bd1abc11884579ecc3aab9dd3cdfce8b7cf54715daeca93b8022b7be231c"
rng = random.Random(2846)


def package(docs, required, **case):
    rng.shuffle(docs)
    for i, d in enumerate(docs):
        d["id"] = f"D{i + 1}"
    return dict(**case, documents=docs, support=[d["id"] for d in required])


def biomedical(raw):
    assert hashlib.sha256(raw).hexdigest() == SHA
    rows = pq.read_table(pa.BufferReader(raw)).to_pylist()
    assert len(rows) == 1000
    pool = {}
    for r in rows:
        ctx = r["context"]
        body = " ".join(ctx["contexts"])
        if (
            "Humans" in ctx["meshes"]
            and "RESULTS" in ctx["labels"]
            and len(r["question"]) >= 42
            and len(ctx["labels"]) == len(ctx["contexts"])
            and 600 < len(body) < 2200
        ):
            pool[r["pubid"]] = r

    def terms(s):
        return Counter(re.findall(r"[a-z]{4,}", s.lower()))

    vectors = {k: terms(" ".join(v["context"]["contexts"])) for k, v in pool.items()}
    df = Counter(t for vec in vectors.values() for t in vec)

    def doc(k):
        c = pool[k]["context"]
        return {
            "pmid": k,
            "date": None,
            "text": "\n".join(
                f"{label}: {s}" for label, s in zip(c["labels"], c["contexts"])
            ),
        }

    selected = []
    for label in ("yes", "no", "maybe"):
        selected.extend(
            rng.sample([k for k, v in pool.items() if v["final_decision"] == label], 20)
        )
    rng.shuffle(selected)
    for k in selected:
        q = pool[k]["question"]
        weights = {t: math.log((1 + len(pool)) / (1 + df[t])) for t in terms(q)}

        def score(j, weights=weights):
            return sum(w * min(vectors[j][t], 2) for t, w in weights.items())

        negatives = sorted(pool.keys() - set(selected), key=lambda j: (-score(j), j))[
            :3
        ]
        source = doc(k)
        yield package(
            [source] + list(map(doc, negatives)),
            [source],
            case_id=f"P{k}",
            group="pubmed",
            question=q,
            answer=pool[k]["final_decision"],
            conflict=None,
            stale=None,
            cluster=str(k),
        )


# Fictional device families, intended use, susceptibility, failure mechanism.
SCENARIOS = """infusion pump|neonatal microinfusion|low flow|bolus after occlusion
cardiac monitor|arrhythmia surveillance|paced rhythm|missed ventricular events
insulin controller|overnight delivery|sensor dropout|excess basal delivery
dialysis console|home dialysis|low venous pressure|undetected line separation
ventilator|assisted ventilation|high circuit leak|loss of trigger sensitivity
oxygen concentrator|ambulatory oxygen|high altitude|reduced oxygen purity
implantable stimulator|MRI scanning|abandoned lead|lead tip heating
surgical stapler|bowel closure|thick tissue|incomplete staple formation
feeding pump|continuous enteral feeding|small bore tube|silent underdelivery
pulse oximeter|postoperative monitoring|poor perfusion|falsely high readings
defibrillator|external cardioversion|high impedance|truncated shock
contrast injector|CT angiography|central access|pressure overshoot
anesthesia workstation|inhaled anesthesia|low fresh gas flow|unstable vapor output
blood warmer|rapid transfusion|intermittent flow|thermal injury
suction unit|airway clearance|pediatric airway|excess negative pressure
glucose meter|bedside testing|elevated hematocrit|negative measurement bias
incubator|thermal support|high humidity|probe drift
ablation catheter|atrial ablation|thin atrial wall|perforation
compression sleeve|thrombosis prophylaxis|impaired sensation|pressure injury
wound therapy unit|negative pressure drainage|fragile skin|tissue trauma
transport ventilator|interfacility transfer|battery operation|unexpected shutdown
CPAP interface|nighttime support|magnetic implant|implant interference
syringe driver|ambulatory analgesia|vertical mounting|free flow
endoscope|bronchoscopy|narrow airway|distal cap detachment
retinal scanner|ocular imaging|photosensitivity|excess light exposure
radiotherapy planner|dose calculation|metal implant|dose underestimation
ECG recorder|remote monitoring|bundle branch block|false negative alerts
dialysate heater|peritoneal dialysis|small fill volume|overheating
centrifugal pump|extracorporeal support|low preload|cavitation
coagulation analyzer|clotting time testing|lipemic sample|optical interference"""


def temporal():
    for i, line in enumerate(SCENARIOS.splitlines()):
        device, use, risk, hazard = line.split("|")
        for side in range(2):
            n = i * 2 + side
            model, other, lot = [
                f"{prefix}{rng.randrange(10000, 99999)}" for prefix in "MML"
            ]
            old, now, extra = rng.sample([f"N{x}" for x in range(100, 999)], 3)
            cutoff = f"2025-{rng.randrange(5, 10):02d}-15"
            allowed = bool(side ^ (i % 2))
            changed = i % 5 != 4
            previous = allowed ^ changed

            def notice(
                code,
                m,
                date,
                ok,
                replaces=None,
                condition=risk,
                hazard=hazard,
                device=device,
                use=use,
            ):
                action = rng.choice(
                    ["Use permitted", "Use authorized", "Use allowed"]
                    if ok
                    else ["Use prohibited", "Use contraindicated", "Do not use"]
                )
                reason = (
                    f"Validation addressed {hazard}."
                    if ok
                    else f"Field reports identify a risk of {hazard}."
                )
                link = f" Supersedes {replaces}." if replaces else ""
                return {
                    "date": date,
                    "text": f"Notice {code}. Model {m}. {device.capitalize()} for {use}. "
                    f"Condition: {condition}. {action}.{link} {reason}",
                }

            inventory = {
                "date": "2025-02-10",
                "text": f"Stock register. Lot {lot} corresponds to model {model}. "
                f"Alternate model {other} was shipped separately.",
            }
            encounter = {
                "date": cutoff,
                "text": f"Encounter sheet. Planned procedure: {use}. "
                f"Confirmed condition: {risk}. Selected lot: {lot}.",
            }
            prior = notice(old, model, f"2022-{1 + i % 12:02d}-08", previous)
            active = notice(now, model, f"2025-0{1 + i % 4}-12", allowed, old)
            # Competing policy histories can be out of scope by model or by indication.
            wrong, scope = (other, risk) if i % 2 else (model, "routine conditions")
            secondary = "N" + str(1200 + n)
            decoy_action = rng.choice([True, False])
            docs = [inventory, encounter, prior, active]
            if i % 3 == 0:
                docs.extend(
                    [
                        notice(
                            secondary,
                            wrong,
                            "2022-07-02",
                            not decoy_action,
                            condition=scope,
                        ),
                        notice(
                            extra, wrong, "2025-05-01", decoy_action, secondary, scope
                        ),
                    ]
                )
            else:
                docs.append(
                    notice(extra, wrong, "2025-05-01", decoy_action, condition=scope)
                )
                if i % 3 == 1:
                    docs.append(
                        notice(
                            secondary,
                            model,
                            "2025-12-01",
                            rng.choice([True, False]),
                            now,
                        )
                    )
            yield package(
                docs,
                [inventory, encounter, active, prior],
                case_id=f"T{n:03}",
                group="temporal",
                question=f"As of {cutoff}, is lot {lot} of the {device} permitted for {use} "
                "under the recorded condition? Does the controlling notice reverse the previous decision?",
                as_of=cutoff,
                answer="yes" if allowed else "no",
                conflict=changed,
                stale="yes" if changed and previous else None,
                cluster=f"family{i}",
            )


if __name__ == "__main__":
    raw = (
        Path(sys.argv[1]).read_bytes()
        if len(sys.argv) > 1
        else urllib.request.urlopen(URL).read()
    )
    cases = list(biomedical(raw)) + list(temporal())
    Path("b2_medical_kg_120.jsonl").write_text(
        "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cases)
    )
