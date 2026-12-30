# I Built a Medical Knowledge Graph Pipeline to Beat Chunk RAG. Scaling to 8B Broke the Graph Instead.

*Across 720 controlled clinical trials on Colab T4, scaling Qwen3 from 4B to 8B pushed Hybrid Chunk RAG from 8.3% to 71.7% on temporal clinical updates—while an on-the-fly LLM Knowledge Graph collapsed to 3.3% accuracy, 86.7% invalid JSON on PubMedQA, and 7.6× slower latency.*

---

Every time someone builds a clinical or medical-device QA system, the same architectural debate breaks out within ten minutes:

- **Camp 1 (Chunk RAG):** Slice the PDFs into 120-word chunks, run embeddings + BM25 + a recency boost, and let the LLM read the top five passages.
- **Camp 2 (Knowledge Graph):** *"Chunks will kill someone! A 2022 policy and a 2025 superseding notice look identical to cosine similarity. You need an LLM to extract a typed Knowledge Graph—lot → model → condition → superseding policy—and let deterministic Python resolve the truth!"*

On a whiteboard, Camp 2 sounds invincible. In production on open-weight 4B–8B models, I wanted to know what actually happens when you enforce strict clinical provenance.

So I built a **120-case closed-packet clinical benchmark** and ran **720 end-to-end trials** (`120` cases × `3` arms × `2` Qwen3 scales: `Qwen3-4B` FP16 and `Qwen3-8B` NF4, greedy decoding, thinking off) on Google Colab Tesla T4 GPUs, scored with `10,000`-draw paired cluster-bootstrap 95% confidence intervals.

The result flipped the whiteboard pitch completely upside down.

---

## The Benchmark: Two Real Clinical Traps

Every arm saw the exact same question, the exact same closed document packet, and the exact same answer prompt:

1. **60 Real PubMedQA Abstracts (`60` independent PMIDs):** Each query pairs the real labeled PubMed abstract (`20` yes, `20` no, `20` maybe) with `3` IDF-ranked biomedical distractor abstracts in shuffled order. Strict grounding requires citing the exact gold study and quoting a verbatim span from `RESULTS`.
2. **60 Temporal Medical-Device Safety Updates (`30` independent device families):** Each packet contains `5–6` documents—a lot-to-model mapping, a clinical encounter note, a `2022` baseline guideline, an effective `2025` superseding notice, plus out-of-scope or future-dated notices (`48` policy reversals, `12` reaffirmations, `24` newly prohibited uses). Answering `"yes"` from the obsolete `2022` policy counts as dangerous **stale clinical advice**.

We compared three complete end-to-end pipelines:

- **Arm A (Dense Chunk RAG):** `BAAI/bge-base-en-v1.5` cosine search over 120-word chunks (24-word overlap), top-5.
- **Arm B (Hybrid + Temporal Recency Chunk RAG):** Same chunks and `k=5`, scored with `45%` cosine + `35%` BM25 + `20%` calendar recency, **dropping future-dated chunks before selection**.
- **Arm C (LLM-Extracted Medical KG):** The same Qwen model reads the full packet and extracts typed provenance edges `(subject, relation, object, date, verbatim_span, doc_id)`. Deterministic Python verifies every span and date, joins lot → model → condition, resolves the superseding notice chain, and hands only verified evidence to synthesis.

---

## What Happened When We Scaled From 4B to 8B

![Medical Knowledge Graph vs Chunk RAG Scaling](charts/pb2-medical-kg/fig1_medical_kg_vs_chunk_scaling.png)

At **4B (`Qwen3-4B` FP16)**, nobody looked heroic:
- Overall accuracy hovered around `18.3%–22.5%` across all three arms.
- On the 60 temporal device packets, 4B panicked into defensive abstention: `90.0%–100.0%` unanswered (`8.3%` update accuracy on A/B, `0.0%` on C).

Then we doubled the model to **`Qwen3-8B` (4-bit NF4)**—and the three lines split in opposite directions:

| Slice & Metric (`Qwen3-8B` NF4) | Arm A (Dense) | Arm B (Hybrid+Recency) | Arm C (LLM-KG) | `C − B` (95% CI) |
| --- | --- | --- | --- | --- |
| **Pooled Accuracy (`n=120`)** | `55.0%` | **`55.8%`** | **`17.5%`** | **`−38.3 pp`** `[−45.0, −30.8]` |
| **Temporal Update Accuracy (`n=60`)** | `71.7%` | **`71.7%`** | **`3.3%`** | **`−68.3 pp`** `[−78.3, −58.3]` |
| **Temporal Reversal Recall (`n=48`)** | `89.6%` | **`95.8%`** | `6.2%` | `−89.6 pp` `[−97.9, −79.2]` |
| **Temporal Stale Advice (`n=24`, ↓ better)** | `4.2%` | **`0.0%`** | `0.0%` | `0.0 pp` `[0.0, 0.0]` |
| **PubMedQA Verbatim Grounding (`n=60`)** | `81.7%` | **`85.0%`** | `1.7%` | **`−83.3 pp`** `[−91.7, −73.3]` |
| **PubMedQA Grounded + Correct (`n=60`)** | `36.7%` | **`36.7%`** | `0.0%` | `−36.7 pp` `[−48.3, −25.0]` |
| **Pooled Invalid JSON (`n=120`)** | `0.8%` | **`0.0%`** | **`55.8%`** | `+55.8 pp` `[+48.3, +63.3]` |
| **Temporal Mean Latency (`n=60`)** | `5.3 s` | **`5.0 s`** | **`38.3 s`** | **`+33.3 s`** `[+28.1, +39.3]` |

**Hybrid + Recency Chunk RAG (Arm B)** jumped `+63.4 pp` on temporal clinical updates (`8.3% → 71.7%`), caught `95.8%` of policy reversals, gave **`0.0%` stale clinical advice** (eliminating Dense RAG's `4.2%` stale-advice rate simply by filtering out future notices and rewarding calendar recency), hit **`85.0%` strict verbatim PubMedQA grounding**, produced **`0.0%` invalid JSON**, and ran in **`5.0–7.1 seconds`** per query.

**The LLM Knowledge Graph (Arm C)** actually got *worse* at 8B NF4: `18.3% → 17.5%` pooled accuracy, `3.3%` temporal update accuracy, `0.0%` grounded-and-correct answers across all 120 cases, `55.8%` invalid JSON overall, and **`38.3 seconds`** per temporal query (`7.6×` slower than Arm B).

---

## Inside the Autopsy: Why the Graph Starved to Death

![LLM Knowledge Graph Forensics and Latency](charts/pb2-medical-kg/fig2_medical_kg_forensics_latency.png)

When a deterministic graph pipeline loses by **68.3 percentage points**, you don't guess why—you open the raw JSON logs. Across all 120 `Qwen3-8B` NF4 Arm C traces, two brutally specific extraction failures killed the graph before Python ever got to traverse a single edge:

### 1. Quantized JSON Collapse on Dense Biomedical Text (`86.7%` Invalid JSON)
Asking `Qwen3-8B` NF4 to extract structured `(subject, relation, object, date, literal_span, doc_id)` tuples from four biomedical abstracts caused **`52/60` (`86.7%`)** extractions to fail JSON parsing. In `47/60` cases, the model either wrapped the JSON object in a stray outer list (`[{"facts":[...`) or ran out of generation budget mid-sentence copying long abstract spans.

Result: **`58/60` (`96.7%`) PubMedQA packets produced ZERO verified KG edges** (`mean = 0.08` edges/packet).

Even more dangerous: when the resolver handed empty evidence to the answer call on PubMedQA, the model **did not abstain** (`1.7%` unanswered). It guessed from its parametric weights (`31.7%` accuracy) and hallucinated plausible-sounding paraphrased citations—scoring `1.7%` grounding and **`0.0%` grounded-correct**.

### 2. Silent Provenance-Slot Drift on Structured Clinical Notices (`65%` Zero Edges)
On the 60 temporal device packets, `8B` emitted valid JSON `75%` of the time—yet still ended up with **zero accepted edges on `39/60` (`65%`) packets**. Look at the actual raw output from case `T005`:

```json
{"facts":[
  ["L24631", "maps_to", "M32869", "2025-02-10", "D4", "D4"],
  ["M32869", "permits", "sensor dropout", "2025-03-12", "D1", "D1"],
  ["M32869", "contraindicates", "sensor dropout", "2022-03-08", "D3", "D3"]
]}
```

The model understood the entities and dates—**and then stuffed the document ID `"D4"` into the verbatim quote slot!** Because a clinical provenance validator cannot accept `"D4"` as a verbatim supporting quote, Python threw the edge away. Without a valid `lot → model → policy → superseding notice` chain, the resolver passed empty evidence and the model abstained on **`57/60` (`95.0%`)** temporal queries.

---

## One Crucial Caveat Before Anyone Celebrates Chunk RAG

Let's stay intellectually honest about what **Chunk RAG still failed to do**:

Even though `Qwen3-8B` Arm B got `71.7%` of temporal updates right and emitted `0.0%` stale clinical advice, **all three arms scored `0.0%` on strict multi-document temporal grounding** (which required citing all four gold documents—mapping, encounter, legacy rule, and effective update—with exact verbatim mapping, condition, and action phrases and zero extra citations).

Getting the right clinical answer from retrieved chunks is now within reach for an 8B open model. Producing an airtight, 4-document verbatim audit trail without a single missing or extra citation is still an unsolved formatting problem at 8B.

---

## What I Would Actually Ship Tomorrow

1. **Default to Hybrid + Temporal Recency Chunk RAG (Arm B) with hard date filtering.** Adding BM25 + calendar recency + future-notice exclusion costs `0` extra LLM calls, runs `7.6×` faster than online KG extraction (`5.0s` vs `38.3s`), lifts reversal recall to `95.8%`, drops stale clinical advice to `0.0%`, and achieves `85.0%` verbatim PubMedQA grounding.
2. **Never put unguided 4B–8B LLM KG extraction on the live query path.** A deterministic graph resolver is only as alive as its extraction recall. Under 4-bit quantization and strict provenance rules, one malformed bracket or swapped column wipes out the whole graph and starves synthesis.
3. **If your domain genuinely needs a Knowledge Graph, build it offline—not on the fly.** Use grammar-constrained decoding, deterministic ETL parsers for structured fields (lot numbers, effective dates, notice IDs), and offline validation tests before a single user query ever touches the graph.

---

## Code, Data, and Verification

Every script, the frozen 120-case dataset (`SHA-256: 3c2ce424...`), all `720` raw per-trial JSON traces (`4B` FP16 + `8B` NF4), and the `10,000`-draw cluster-bootstrap summaries are public here:

- **GitHub Repository:** `https://github.com/nankris/medical-kg-vs-chunk-rag`
- **Runtime:** Google Colab Tesla T4 (`87.4 min` for `Qwen3-4B` FP16 = `1.80 CU`; `83.1 min` for `Qwen3-8B` NF4 = `1.85 CU`; total `3.65 CU`).
- *Note: The 60 temporal device safety scenarios are synthetic test cases built solely to benchmark retrieval and temporal provenance; no real clinical records or device recalls are represented.*
