# Medical Knowledge Graphs vs. Standard Chunk RAG: Why On-the-Fly LLM Entity Graphs Collapsed Under Strict Clinical Provenance

> **TL;DR:** Across **720 controlled trials** (`120` closed-packet clinical queries × `3` retrieval/graph architectures × `2` open-weight scales: `Qwen3-4B` FP16 and `Qwen3-8B` NF4 on Colab T4, `10,000`-draw cluster-bootstrap 95% CIs), scaling from 4B to 8B unlocked **Chunk RAG** (`22.5% → 55.8%` overall; **`8.3% → 71.7%`** on temporal clinical guideline updates; **`85.0%`** strict verbatim PubMedQA grounding; **`0.0%`** stale clinical advice) — while **on-the-fly LLM Knowledge Graph extraction (Arm C)** collapsed to **`17.5%`** overall (`−38.3 pp` vs. Arm B, 95% CI `[−45.0, −30.8]`) and **`3.3%`** on temporal updates (`−68.3 pp`, `[−78.3, −56.7]`), burning **`2.4×` more tokens** and running **`7.6×` slower** (`38.3s` vs `5.0s`).

![Medical Knowledge Graph vs Chunk RAG Scaling](charts/fig1_medical_kg_vs_chunk_scaling.png)

---

## 1. The Clinical Engineering Question

Clinical and medical-device QA has two failure modes that naive vector search is notoriously accused of mishandling:

1. **Biomedical Study Synthesis (`60` real PubMedQA packets):** Each question comes with its gold labeled PubMed abstract plus `3` IDF-ranked distractor abstracts (shuffled), requiring the system to locate the right study and cite verbatim `RESULTS` evidence.
2. **Temporal Guideline Updates & Contraindications (`60` multi-document device safety packets, `30` independent device families):** Each packet contains `5–6` documents — a lot-to-model stock mapping, an encounter note, a `2022` legacy policy, a `2025` effective superseding notice, and out-of-scope or future-dated notices (`48` policy reversals, `12` reaffirmations, `24` newly prohibited uses). Answering from the obsolete `2022` rule produces dangerous **stale clinical advice**.

Conventional wisdom says: *"Build an LLM-extracted Knowledge Graph with strict date/provenance resolution so Python can traverse lot → model → policy → superseding notice deterministically."*

We tested that claim head-to-head against two fast Chunk RAG baselines on identical frozen packets, identical prompts, and identical open-weight models (`thinking=0`, greedy decoding).

---

## 2. Experimental Protocol (3 Arms × 2 Model Scales)

| Arm | Architecture | Retrieval / Extraction Mechanics | Extra LLM Call? |
| --- | --- | --- | --- |
| **Arm A** | **Dense Chunk RAG** | `BAAI/bge-base-en-v1.5` cosine search over 120-word chunks (24-word overlap), top-`k=5`. | No (1 call) |
| **Arm B** | **Hybrid + Temporal Recency RAG** | Same chunks & `k=5`; packet min-max blend: `45%` cosine + `35%` BM25 (`k1=1.5, b=0.75`) + `20%` calendar recency; **future-dated chunks excluded at selection**. | No (1 call) |
| **Arm C** | **LLM-Extracted Medical KG** | Same Qwen model extracts typed provenance edges `(subject, relation, object, date, literal_span, doc_id)` from the full packet; Python validates exact spans & dates, joins lot → model → condition, and resolves superseding chains before synthesis. | Yes (2 calls) |

- **Models:** `Qwen/Qwen3-4B` (FP16, rev `1cfa9a720891`) and `Qwen/Qwen3-8B` (4-bit NF4 double-quant, FP16 compute), greedy decoding, thinking disabled.
- **Hardware & Cost:** Google Colab Tesla T4 (`torch 2.14.1+cu130`, `transformers 5.24.1`, `bitsandbytes 0.51.0`). Total compute: `170.5 min` (`87.4m` 4B + `83.1m` 8B), **`3.65 CU`** (`1.80 CU` + `1.85 CU`).
- **Dataset SHA-256:** `3c2ce4241646a9faf6ec403a2bdd8e77d7d5886bc9c841f761f5909919911c38` (`120` cases, `90` independent resampling clusters: `60` PMIDs + `30` device families).
- **Statistics:** Every confidence interval uses `10,000` paired cluster-bootstrap draws resampled identically across all three arms.

---

## 3. Headline Results

### Pooled Performance (`n = 120`, `90` clusters)

| Model | Metric | Arm A (Dense) | Arm B (Hybrid+Recency) | Arm C (LLM-KG) | `C − B` (95% CI) |
| --- | --- | --- | --- | --- | --- |
| **Qwen3-4B (FP16)** | Exact Accuracy | `20.8%` | **`22.5%`** | `18.3%` | `−4.2 pp` `[−11.7, +3.3]` |
| **Qwen3-4B (FP16)** | Verbatim Grounding | `26.7%` | **`30.8%`** | `0.0%` | `−30.8 pp` `[−36.7, −25.0]` |
| **Qwen3-4B (FP16)** | Invalid JSON | `1.7%` | `1.7%` | **`25.0%`** | `+23.3 pp` `[+16.7, +30.0]` |
| **Qwen3-4B (FP16)** | Mean Latency | `5.0 s` | `5.0 s` | **`31.8 s`** | `+26.8 s` `[+23.4, +30.5]` |
| **Qwen3-8B (NF4)** | Exact Accuracy | `55.0%` | **`55.8%`** | **`17.5%`** | **`−38.3 pp`** `[−45.0, −30.8]` |
| **Qwen3-8B (NF4)** | Verbatim Grounding | `40.8%` | **`42.5%`** | `0.8%` | **`−41.7 pp`** `[−45.8, −36.7]` |
| **Qwen3-8B (NF4)** | Grounded + Correct | `18.3%` | **`18.3%`** | `0.0%` | `−18.3 pp` `[−25.0, −12.5]` |
| **Qwen3-8B (NF4)** | Unanswered | `0.8%` | **`0.0%`** | **`48.3%`** | `+48.3 pp` `[+44.2, +51.7]` |
| **Qwen3-8B (NF4)** | Invalid JSON | `0.8%` | **`0.0%`** | **`55.8%`** | `+55.8 pp` `[+48.3, +63.3]` |
| **Qwen3-8B (NF4)** | Total Tokens / Query | `788.9` | **`786.6`** | `1,473.3` | `+686.6` `[+643.4, +732.3]` |
| **Qwen3-8B (NF4)** | Mean Latency | `6.3 s` | **`6.1 s`** | **`25.9 s`** | `+19.8 s` `[+17.2, +22.8]` |

### Slice Breakdown on `Qwen3-8B` NF4 (`PubMedQA` vs. `Temporal Clinical Updates`)

| Slice (`n = 60` each) | Metric | Arm A (Dense) | Arm B (Hybrid+Recency) | Arm C (LLM-KG) | `C − B` (95% CI) |
| --- | --- | --- | --- | --- | --- |
| **PubMedQA** | Accuracy | `38.3%` | **`40.0%`** | `31.7%` | `−8.3 pp` `[−18.3, 0.0]` |
| **PubMedQA** | Verbatim Grounding | `81.7%` | **`85.0%`** | `1.7%` | **`−83.3 pp`** `[−91.7, −73.3]` |
| **PubMedQA** | Grounded + Correct | `36.7%` | **`36.7%`** | `0.0%` | `−36.7 pp` `[−48.3, −25.0]` |
| **PubMedQA** | Invalid JSON | `1.7%` | **`0.0%`** | **`86.7%`** | `+86.7 pp` `[+78.3, +95.0]` |
| **Temporal Updates** | Update Accuracy | `71.7%` | **`71.7%`** | **`3.3%`** | **`−68.3 pp`** `[−78.3, −58.3]` |
| **Temporal Updates** | Joint Temporal Acc. | `51.7%` | **`53.3%`** | `3.3%` | `−50.0 pp` `[−63.3, −36.7]` |
| **Temporal Updates** | Reversal Recall (`n=48`) | `89.6%` | **`95.8%`** | `6.2%` | `−89.6 pp` `[−97.9, −79.2]` |
| **Temporal Updates** | Stale Advice (`n=24`, ↓ better) | `4.2%` | **`0.0%`** | `0.0%` | `0.0 pp` `[0.0, 0.0]` |
| **Temporal Updates** | Unanswered / Abstain | `0.0%` | **`0.0%`** | **`95.0%`** | `+95.0 pp` `[+86.7, +100.0]` |
| **Temporal Updates** | Latency / Query | `5.3 s` | **`5.0 s`** | **`38.3 s`** | **`+33.3 s`** `[+28.1, +39.3]` |

---

## 4. Forensic Autopsy: Why Did the LLM Knowledge Graph Collapse?

![LLM Knowledge Graph Failure Forensics and Latency](charts/fig2_medical_kg_forensics_latency.png)

Inspecting all `720` raw JSON traces reveals **three concrete failure mechanisms** that any production medical KG team must solve before deploying on-the-fly extraction:

1. **Quantized Schema Fragility on Dense Prose (`86.7%` Invalid JSON on `8B` NF4 PubMedQA):**
   Extracting typed provenance tuples from multi-abstract clinical prose caused `Qwen3-8B` NF4 to wrap objects in extraneous lists (`[{"facts":[...`) or hit the token budget mid-quote (`47/60` extractions truncated without a closing `}`). As a result, **`58/60` (`96.7%`) PubMedQA queries** produced **zero accepted KG edges** (`mean = 0.08` edges/query).
2. **Silent Provenance-Slot Corruption on Structured Policies (`65%` Zero-Edge Rate on `8B` Temporal):**
   Even when `8B` emitted valid JSON on Temporal packets (`75%` valid), it repeatedly copied the document ID into the verbatim-span column:
   ```json
   ["L24631", "maps_to", "M32869", "2025-02-10", "D4", "D4"]
   ```
   Because `"D4"` is not a valid verbatim provenance quote, the strict Python validator rightly rejected the edge (`39/60` temporal packets yielded zero edges; `mean = 0.92` edges). With incomplete or empty resolved chains, the synthesis call abstained on **`57/60` (`95.0%`)** temporal queries (`3.3%` update accuracy).
3. **Parametric Hallucination Under Starved Evidence (PubMedQA) vs. Clean Abstention (Temporal):**
   When Arm C received empty resolved evidence on PubMedQA, the answer prompt did **not** stop the model from guessing (`1.7%` unanswered, `31.7%` accuracy) and fabricating paraphrased citations (`1.7%` grounding, `0.0%` `grounded_correct`). Meanwhile, Chunk RAG Arm B handed the model real raw chunks directly and achieved **`85.0%` verbatim PubMedQA grounding** and **`0.0%` invalid JSON**.
4. **Honest Scope Caveat — Multi-Doc Temporal Strict Grounding Remains `0.0%` Across ALL Arms:**
   While `Qwen3-8B` Arm B jumped to `71.7%` temporal update accuracy and `0.0%` stale clinical advice, **no arm (`0.0%`) passed the strict 4-document exact-span citation check on Temporal packets** (which demands citing all four gold documents with zero extras and exact mapping/condition/action quotes). Solving the current decision is much easier than enforcing exhaustive multi-document citation provenance.

---

## 5. Practical Takeaways for Production Clinical Pipelines

- **Do not use an unguided 4B–8B LLM to build an online, per-query Knowledge Graph.** Every schema glitch or missing provenance span destroys the entire downstream join chain, turning a deterministic graph resolver into an empty-context bottleneck at `4–8×` higher latency.
- **Start with Hybrid + Recency Chunk RAG (Arm B) with hard future-date filtering.** Adding BM25 + calendar recency + future-notice exclusion over standard 120-word chunks added zero latency (`5.0s` vs `5.3s`), lifted `8B` reversal recall from `89.6% → 95.8%`, eliminated stale clinical advice (`4.2% → 0.0%`), and hit `85.0%` strict PubMedQA grounding.
- **If you truly need a Knowledge Graph, build it offline with constrained decoding + deterministic ingestion parsers + human/rule QA** — never by asking a 4-bit 8B model to emit free-form JSON provenance triples on the hot query path.

---

## 6. Repository Structure & Reproduction

```text
.
├── b2_medical_kg_colab.py         # Full Colab T4/L4/A100 benchmark harness (Arms A, B, C)
├── build_dataset.py               # Rebuilds frozen 120-query JSONL from pinned PubMedQA Parquet
├── b2_medical_kg_120.jsonl        # Frozen 120-case benchmark (SHA-256 verified)
├── test_b2.py                     # Offline unit & resume integration tests
├── requirements.txt               # Pinned runtime dependencies
├── results/
│   ├── 4B_manifest.json           # Qwen3-4B FP16 runtime & commit manifest
│   ├── 4B_summary.json            # 10,000-draw paired cluster-bootstrap summary (4B)
│   ├── 8B_manifest.json           # Qwen3-8B NF4 runtime & commit manifest
│   ├── 8B_summary.json            # 10,000-draw paired cluster-bootstrap summary (8B)
│   ├── 4B_raw_trials.tar.gz       # All 360 raw per-case JSON traces (4B)
│   └── 8B_raw_trials.tar.gz       # All 360 raw per-case JSON traces (8B)
├── charts/
│   ├── fig1_medical_kg_vs_chunk_scaling.png
│   └── fig2_medical_kg_forensics_latency.png
└── editorial/
    └── substack_phaseB2_medical_kg.md
```

### Reproduce Locally / on Colab

```bash
pip install -r requirements.txt
python -m py_compile b2_medical_kg_colab.py
python b2_medical_kg_colab.py --self-test
python b2_medical_kg_colab.py --models 4B --out ./b2_4b_out
python b2_medical_kg_colab.py --models 8B --out ./b2_8b_out
```

*Disclaimer: The 60 temporal device safety packets are synthetic benchmark scenarios created purely to evaluate retrieval and provenance tracking; no real patient records or clinical recalls are represented, and no clinical decisions should be based on this benchmark.*
