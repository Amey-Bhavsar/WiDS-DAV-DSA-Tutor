# Week 1 Report: Amey Bhavsar (Amey-Bhavsar)

## Setup
- **LLM provider and model:** Google Gemini OpenAI-compatible endpoint (`https://generativelanguage.googleapis.com/v1beta/openai/`). `.env` is configured with `gemini-4-hydrogen`, which timed out (>30s) on the OpenAI-compatible endpoint during testing (`content=None` at `max_tokens=10`). Live experiments were therefore run with `LLM_MODEL=gemini-3.5-flash-lite` (pong in ~0.4s) without altering `.env`.
- **Embedding model:** `sentence-transformers/all-MiniLM-L6-v2` (primary); compared with `BAAI/bge-small-en-v1.5` (with query prefix `"Represent this sentence for searching relevant passages: "`).
- **Levels completed per task:** T0: 1-2-3, T1: 1-2-3, T2: 1-2-3, T3: 1-2-3, T4: 1-2-3, T5: 1-2-3 (with `k=10` and no-refusal-rule ablations skipped after hitting Gemini free-tier `429` rate limit).
- **Automated tests:** `pytest tests/week1` -> **40/40 passed** in 0.31s.

---

## Task 0: First LLM call
- **Implementation:** Added `chat()` with exponential-backoff retries (`5 * 2**attempt`), token/latency logging into module-level `LOG`, and `summary()` in [llm.py](file:///C:/Users/ameyb_bwyqe/WiDS-DAV-DSA-Tutor/tutor/llm.py).
- **Best hallucination caught (`tricky3` — DSU with path compression only):**
  - **Question:** "Does DSU with only path compression (no union by rank or size) run in O(alpha(n)) amortized time per operation?"
  - **LLM answer:** Correctly answered "No, $O(\log n)$", **but** justified it by claiming *"In 1972, Hopcroft and Ullman proved that with path compression alone (no union by rank/size), a sequence of $m$ operations on $n$ elements takes $O(m \log n)$ time in the worst case."*
  - **Correct answer** (verified against `data/raw/cp-algorithms/src/data_structures/disjoint_set_union.md` L579): Hopcroft and Ullman (**1973**) proved the **$O(\log^* n)$** bound for **both** optimizations combined (path compression + union by rank), not $O(\log n)$ in 1972 for path compression alone. (Tarjan proved $O(\alpha(n))$ in 1975; Tarjan & van Leeuwen later analyzed path compression variants.)
  - **Why it went wrong:** Next-token prediction blended two real DSU complexity facts (real author names, real algorithm, adjacent year) into an authoritative-sounding misattribution.
  - Also spotted a minor questionable claim in `niche2` (Lyndon factorization): the model said factors *"are actually strictly decreasing in length at certain boundaries"* when uniqueness only requires non-increasing lexicographical order.
- **What changing the system prompt did:** The tutor prompt produced a crisp 4-sentence explanation of two pointers with a palindrome example; the pirate prompt kept the exact same concept but rewrote it in persona/slang with a treasure-chest analogy.
- *(Level 3)* **Logging & temperature experiment** (saved in [task0_experiments.json](file:///C:/Users/ameyb_bwyqe/WiDS-DAV-DSA-Tutor/outputs/task0_experiments.json)):
  - **Stats across 16 calls:** avg latency **1.38s**, total **4,560 tokens** (prompt=358, completion=4,202).
  - **Temperature 0.0 vs 1.0** (3 runs each, 2-sentence hash table analogy): At both temperatures, the model stayed anchored on the same core metaphor (coat check / mailboxes), though phrasing still varied slightly across runs on the API side (e.g., coat check vs. mailboxes at `temperature=0.0`). Keeping `temperature=0.0` minimizes unnecessary variance for reproducible experiments.

---

## Task 1: Corpus and chunking

| Metric | Fixed-size (`1000` chars, `100` overlap) | Heading-based (no size rules) | Heading-based + merge `300` / split `2500` |
|---|---|---|---|
| Articles | 164 | 164 | 164 |
| Chunks | 1,858 | 1,048 | **1,124** |
| Min / median / max size (chars) | 108 / 1,000 / 1,000 | 31 / 966 / 15,775 | **62 / 1,193 / 7,061** |

- **Two badly cut fixed-size chunks (from `data/corpus_fixed.jsonl`):**
  1. `graph/dijkstra.md#f2` — ends mid-word (`"...ending in at vertex $p[v]$, and t"`), splitting a sentence across two chunks.
  2. `graph/dijkstra.md#f5` — starts mid-sentence (`"d the rest of the path $P_2$..."`) and ends mid-equation (`"$$d[p] = l[p] \\le l[v] \\le"`), breaking both LaTeX and the proof step.
  - Both hurt search and generation because neither chunk is self-contained, and embeddings/BM25 lose context across the broken boundary.
- **Design decision:** Merging sections under `min_chars=300` reduced tiny fragments from 132 chunks down to 16, and splitting over `max_chars=2500` (only between paragraph blocks, never inside fenced code blocks) dropped the max chunk size from 15,775 to 7,061 chars (the remaining 16 chunks >2,500 chars are intact code blocks/single paragraphs).

---

## Task 2: BM25
- **Implementation:** Vectorized inverted-index `BM25` in [bm25.py](file:///C:/Users/ameyb_bwyqe/WiDS-DAV-DSA-Tutor/tutor/retrieval/bm25.py) with stable tie-breaking (`np.argsort(-scores, kind="stable")`).
- **Worked example (3-doc toy corpus, `["negative", "weights"]`):**
  - `N = 3`, `avgdl = 6.667`, `df("negative") = 2`, `df("weights") = 2`, `idf = 0.4700` each.
  - Final scores: **`[0.919, 1.062, 0.0]`** (matches the reference formula exactly).
- **Queries where BM25 worked vs. failed:**
  - *Worked:* `"fenwick tree prefix sum"` -> top 3 all `data_structures/fenwick.md` (16.96, 15.82, 15.51) — exact technical terms.
  - *Worked:* `"cheapest roads connect all cities"` -> `graph/mst_prim.md` at #2 (17.70) (though `bridge-searching.md` took #1 at 20.37).
  - *Failed:* `"how do I order tasks so each comes after the ones it depends on"` -> top 3 were `knapsack.md`, `suffix-array.md`, `intersecting_segments.md` (no lexical overlap with "topological sort" / "DAG").
  - *Failed:* `"can I paint a graph with two colours"` -> top 3 were `graph/tree_painting.md` (lexical match on "paint"), pushing `graph/bipartite-check.md` down to #4.
- *(Level 3)*
  - **Speed before/after (200-run avg on real corpus):** naive Python loop **0.862 ms/query** -> vectorized inverted index **0.022 ms/query** (**40.1x speed-up**), numerically identical (`np.allclose` passed).
  - **`rank_bm25.BM25Okapi` comparison:** Identical top-5 doc list on `"fenwick tree prefix sum"` and `"how do I order tasks..."`; differed slightly on `"can I paint a graph with two colours"` (our rank #4 `bipartite-check.md` vs. Okapi's #5) because `BM25Okapi` uses `ln((N - df + 0.5)/(df + 0.5))` (which goes negative for very common words and gets clamped by `epsilon * average_idf`), while our formula uses `ln(1 + (N - df + 0.5)/(df + 0.5))`, which stays strictly positive.
  - **Best `k1, b`:** Default `k1=1.5, b=0.75` gave Recall@5 **0.70** (MRR **0.60**); `k1=1.5, b=1.0` reached **0.75** (MRR **0.62**). With only 20 questions, a +0.05 difference is **1 single question** — likely within noise.

---

## Task 3: Embeddings
- **Level 1 cosine sanity check (`all-MiniLM-L6-v2`, 384-d):**
  - `sim("Dijkstra's algorithm", "shortest route when roads have costs") = 0.5142` > `sim("Dijkstra's algorithm", "segment tree") = 0.3421`.
  - `sim("paint graph two colours", "bipartite graph check") = 0.3232` vs. `sim("paint graph two colours", "topological sort DAG") = 0.0713`.
  - `sim("order tasks after dependencies", "topological sort DAG") = 0.1801` (explains why even dense embeddings missed `mentors-06`!).

| Query | BM25 good? | Embeddings good? | Hybrid (RRF) |
|---|---|---|---|
| `"fenwick tree prefix sum"` | Yes (`fenwick.md` #1–3) | Yes (`fenwick.md` #1–3) | Yes (`fenwick.md` #1–3) |
| `"how do I order tasks so each comes after the ones it depends on"` | No (`knapsack.md`) | Partial (`schedules/*`, missed `topological-sort.md`) | No (`knapsack.md`) |
| `"can I paint a graph with two colours"` | Partial (`bipartite-check.md` #4) | No (`tree_painting.md` / `finding-cycle.md`) | Better (`bipartite-check.md` #2–3) |
| `"dividing modulo prime fermat"` | No (`binary-exp.md`, `primality_tests.md`) | **Yes (`module-inverse.md` #1)** | Partial (`module-inverse.md` #3) |
| `"cheapest roads connect all cities"` | **Partial (`mst_prim.md` #2)** | No (`convex_hull_trick.md` #1) | No (`bridge-searching.md` #1) |

- **When does each win?** BM25 wins when the student uses exact rare terms or domain vocabulary matching the article (`fenwick`, `mst`, `prefix function`). Dense embeddings win when the student paraphrases or describes the concept without naming the algorithm (`module-inverse.md`, `bridge-searching.md`, `strongly-connected-components.md`).
- *(Level 3)*
  - **Cache speed-up (`all-MiniLM-L6-v2`, 1,124 chunks):** cold build **19.76s** -> warm cache load **12.77 ms** (**1,547x speed-up**).
  - **Model comparison (`all-MiniLM-L6-v2` vs. `BAAI/bge-small-en-v1.5` with query prefix):** MiniLM was both **4x faster to embed** (19.76s vs. 78.34s) and **stronger on our 20 questions** (dense R@5 **0.86** / MRR **0.75** vs. `bge-small` R@5 **0.76** / MRR **0.68**). Hybrid RRF boosted `bge-small` up to R@5 **0.81** / MRR **0.74**.

---

## Task 4: Benchmark and evaluation
- **Contributed benchmark:** [Amey-Bhavsar.jsonl](file:///C:/Users/ameyb_bwyqe/WiDS-DAV-DSA-Tutor/benchmark/concept_set/Amey-Bhavsar.jsonl) — 10 student-style questions across 5 topics (`graphs`, `data structures`, `strings`, `math`, plus multiple "no-keyword" paraphrases; 3 easy, 4 medium, 3 hard). Passed `benchmark/validate.py` with **0 errors, 0 warnings**.
- Full per-question output saved in [retrieval_eval.json](file:///C:/Users/ameyb_bwyqe/WiDS-DAV-DSA-Tutor/outputs/retrieval_eval.json) and [bge_eval.json](file:///C:/Users/ameyb_bwyqe/WiDS-DAV-DSA-Tutor/outputs/bge_eval.json).

**All 20 questions (heading-based corpus, 1,124 chunks):**

| retriever | recall@1 | recall@3 | recall@5 | recall@10 | mrr |
|---|---|---|---|---|---|
| bm25 | 0.39 | 0.66 | 0.70 | 0.77 | 0.60 |
| dense (`all-MiniLM-L6-v2`) | 0.53 | **0.82** | **0.86** | **0.88** | **0.75** |
| hybrid (BM25 + MiniLM RRF) | **0.60** | 0.66 | 0.70 | 0.82 | 0.74 |

**My 10 questions (`Amey-Bhavsar.jsonl`, heading-based corpus):**

| retriever | recall@1 | recall@3 | recall@5 | recall@10 | mrr |
|---|---|---|---|---|---|
| bm25 | 0.40 | 0.70 | 0.75 | 0.75 | 0.56 |
| dense (`all-MiniLM-L6-v2`) | 0.55 | **1.00** | **1.00** | **1.00** | **0.78** |
| hybrid (BM25 + MiniLM RRF) | **0.70** | 0.75 | 0.75 | 0.80 | 0.75 |

**5 failures analyzed:**
1. `Amey-Bhavsar-02` (BM25 & Hybrid miss; Dense hit): *"wire whose failure would split the network into more pieces"* never says "bridge", so BM25 retrieved flow algorithms (`dinic.md`, `edmonds_karp.md`). Dense understood the semantics.
2. `Amey-Bhavsar-06` (BM25 & Hybrid miss; Dense hit): *"collapse a directed graph into a DAG... mutually reachable"* has no exact match for "strongly connected components", so BM25 retrieved `search-for-connected-components.md` and `topological-sort.md`.
3. `mentors-06` (all 3 retrievers miss at top-5): *"order a list of tasks so that every task comes after the ones it depends on"* — Dense drifted to `schedules/*` (literal "tasks"/"order" semantics) while BM25 hit `knapsack.md`. Classic **domain mismatch between paraphrase and textbook heading**.
4. `mentors-07` (BM25 R@5=0.67, Dense R@5=0.33): Multi-doc string-matching question (`prefix-function.md`, `z-function.md`, `rabin-karp.md`). Dense retrieved `suffix-automaton.md` and `main_lorentz.md` instead of exact KMP/Rabin-Karp articles; BM25 beat Dense here (+0.34 R@5).
5. `mentors-01` (all 3 R@5=0.50, MRR=1.00): Gold docs are `bellman_ford.md` AND `dijkstra.md`. Both BM25 and Dense found `bellman_ford.md` at rank #1, filling top-5 with multiple chunks from `bellman_ford.md` / `floyd-warshall.md` / `min_cost_flow.md` instead of surfacing `dijkstra.md`. A **per-article diversity / deduplication** gap (or MRR vs Recall@5 tradeoff: MRR is 1.00 even though Recall@5 is only 0.50!).

*(Level 3)* **Experiment tables:**

**Chunking comparison (all 20 questions):**

| Corpus | BM25 R@1 / R@5 / MRR | Dense R@1 / R@5 / MRR | Hybrid R@1 / R@5 / MRR |
|---|---|---|---|
| Fixed-size (1,858 chunks) | 0.49 / 0.68 / 0.64 | 0.59 / 0.86 / 0.78 | 0.59 / 0.72 / 0.74 |
| Headings, no size rules (1,048 chunks) | 0.39 / 0.70 / 0.58 | — | — |
| Headings + merge/split (1,124 chunks) | 0.39 / **0.70** / 0.60 | 0.53 / **0.86** / 0.75 | **0.60** / 0.70 / 0.74 |

*(Fixed-size had slightly higher Recall@1 because 1,000-char chunks are denser with keywords, while heading-based matched/beat Recall@5 with 40% fewer chunks and intact code blocks.)*

**Embedding model comparison (all 20 questions, heading-based):**

| retriever | recall@1 | recall@3 | recall@5 | recall@10 | mrr |
|---|---|---|---|---|---|
| `all-MiniLM-L6-v2` (dense) | 0.53 | **0.82** | **0.86** | **0.88** | **0.75** |
| `all-MiniLM-L6-v2` (hybrid) | **0.60** | 0.66 | 0.70 | 0.82 | 0.74 |
| `BAAI/bge-small-en-v1.5` (dense) | 0.53 | 0.64 | 0.76 | 0.86 | 0.68 |
| `BAAI/bge-small-en-v1.5` (hybrid) | 0.54 | 0.81 | 0.81 | 0.85 | 0.74 |

**Failure categories (4 misses of best retriever `dense` MiniLM, Recall@5 < 1.0):**
- Paraphrase / domain-neighbor confusion (`schedules/*`, `main_lorentz.md`, `convex_hull_trick.md`): **3** (`mentors-06`, `mentors-07`, `mentors-08`)
- Multi-gold doc crowded out by chunks from the first gold/similar doc: **1** (`mentors-01`)

**Head-to-head Recall@5 (20 questions):**
- `bm25` vs `dense`: BM25 wins **1** (`mentors-07`), Dense wins **4** (`Amey-Bhavsar-02`, `-06`, `-10`, `mentors-10`).
- `hybrid` vs `dense`: Hybrid wins **1** (`mentors-07`), Dense wins **4** (`Amey-Bhavsar-02`, `-06`, `-10`, `mentors-02`).

**Recommendation:** Use **`dense` (`all-MiniLM-L6-v2`)** as the default Week 1 retriever (highest Recall@5 at 0.86 and MRR at 0.75, 4x faster to embed than `bge-small`), while noting **why** naive `hybrid` hurt Recall@5 (0.70 vs 0.86): RRF boosted BM25's false-positive top hits on paraphrased questions! In Week 3, adding a **reranker** or tuning RRF weights/per-doc deduplication should let us capture Hybrid's Recall@1 gain (0.60) without losing Dense's Recall@5.

---

## Task 5: RAG with citations
Full side-by-side comparison and all 10 verdicts are in [baseline_vs_rag.md](file:///C:/Users/ameyb_bwyqe/WiDS-DAV-DSA-Tutor/outputs/baseline_vs_rag.md).
- **Summary line from `compare_baseline.py` (dense, `Amey-Bhavsar.jsonl`):**
  > `10 questions. RAG answers with at least one citation: 9/10. Answers citing a source that doesn't exist: 0/10. Answers saying 'not in my notes': 1/10.`
- **RAG clearly better:** `Amey-Bhavsar-05` (Min Stack) and `Amey-Bhavsar-09` (Sieve). On Min Stack, RAG directly gave the single-stack `(value, min)` pair approach with exact `stack<pair<int, int>> st;` citing `[S1]`. On Sieve, RAG gave the exact $n \ln \ln n + o(n)$ asymptotic from `[S4]`, whereas the plain LLM silently switched from $\sum_{p \le \sqrt{n}} 1/p$ to $\sum_{p \le n} 1/p$ and truncated mid-example.
- **Plain LLM better or equal:** `Amey-Bhavsar-01` (Sparse Table), `Amey-Bhavsar-02` (Bridges), `Amey-Bhavsar-07` (Manacher) — RAG was accurate and cited real chunks, but the system prompt's "be short" instruction made its answers overly terse compared to the plain LLM's step-by-step explanations.
- **RAG failed:** `Amey-Bhavsar-06` (Condensation DAG / SCCs) — **false refusal**. Dense retrieval found `graph/strongly-connected-components.md` at `[S2][S3][S4]`, yet the LLM replied `"I couldn't find this in my notes."` because of the strict refusal prompt interacting with a paraphrased question.
- *(Level 3)*
  - **Refusal rate on 5 unanswerable questions** (CSS div centering, Raft consensus, React Server Components, PostgreSQL MVCC vacuuming, transformer self-attention): **5/5** (`"I couldn't find this in my notes."`).
  - **Citation faithfulness audit (10 claims across 9 answered questions):** **9/10 directly supported** by the cited chunk (including `O(1)`, `depth first search` + `O(N+M)`, `q0`/`q1`, `recursive` Euclidean division, `Fermat`, `stack<pair<int, int>> st`, `1975`, `O(m k)`, `ln \ln n`, `up[i][j]`, `O(N \log N)`). **1/10 partially extrapolated:** in `Amey-Bhavsar-09`, the $p^2$ starting-multiple claim cited `[S2]` (`sieve-of-eratosthenes.md#0`), which only explains the general primality idea rather than explicitly stating $p^2$ (that optimization lives in the `Implementation` chunk).
  - **Retriever choice on Amey's 10 questions:**
    - `bm25`: cited **7/10**, invalid **0/10**, not_found **3/10**
    - `hybrid`: cited **9/10**, invalid **0/10**, not_found **1/10**
    - `dense`: cited **9/10**, invalid **0/10**, not_found **1/10**
    Higher retrieval recall directly reduced refusals (3/10 -> 1/10).
  - **Prompt experiment (`k=2` vs. `k=5`):** With `k=2` (dense, 5 questions): cited **4/5**, invalid **0/5**, not_found **1/5**. The `k=10` and no-refusal-rule runs hit Gemini's free-tier `429` rate limit after ~30 rapid calls (left documented rather than fabricated).

---

## Reflection
- **The most surprising thing this week:** How often **valid citations** can still mask subtle issues (a false refusal on `Amey-Bhavsar-06` when the right article *was* retrieved, and a slightly extrapolated citation on `Amey-Bhavsar-09`), and how naive **RRF hybrid search actually hurt Recall@5** (0.70 vs. Dense's 0.86) even though it boosted Recall@1 (0.60 vs. 0.53). Also surprising: `all-MiniLM-L6-v2` beat `BAAI/bge-small-en-v1.5` here despite BGE's higher MTEB score.
- **What still feels fuzzy:** How best to tune RRF (`k`, weights, or per-doc deduplication) without overfitting on a 20-question benchmark, and how to separate retrieval failures from generator over-cautiousness when evaluating refusal rate.
- **3 questions for my mentor:**
  1. Why did `gemini-4-hydrogen` return `content=None` at `max_tokens=10` and time out at 30s on the OpenAI-compatible endpoint — should we keep `gemini-3.5-flash-lite` or switch providers for Weeks 2–4?
  2. When a question has multiple `gold_docs` (like `mentors-01` or `mentors-07`), should our retriever diversify results to at most 1–2 chunks per article before feeding the LLM?
  3. On `Amey-Bhavsar-06`, the right article was at `[S2][S3][S4]` yet the LLM refused — is relaxing the refusal wording or adding a reranker/query-rewriter the better fix?
