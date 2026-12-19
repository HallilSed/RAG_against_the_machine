*This project has been created as part of the 42 curriculum by sehallil.*

# RAG Against the Machine

## Description
This project implements a Retrieval-Augmented Generation (RAG) command-line pipeline in Python tailored to answering questions about a local codebase (`data/raw/vllm-0.10.1` by default).<br>
It indexes source files into character-bounded chunks with searchable text representations, retrieves relevant source spans for user queries or benchmark datasets, augments prompts with grounded source context, generates responses using a causal language model (`Qwen/Qwen3-0.6B` by default), and evaluates retrieval performance using `recall@k` metrics.

## System Architecture
The pipeline is organized into modular stages orchestrated through a Python Fire CLI (`RagCLI`) and validated with Pydantic schemas:

* **Chunking & Indexing :** Scans the target repository directory, segments files into chunks serialized to chunks.json (data/processed/chunks.json by default), and prepares the index over code or docs corpora.
* **Retrieval :** Scores and ranks candidate chunks against a query or dataset, returning lightweight source span descriptors (file_path, first_character_index, last_character_index).
* **Context Augmentation :** Builds bounded context blocks from retrieved sources within per-source (max_source_chars) and total (max_context_chars) character budgets, formats system/context/question messages, and applies the tokenizer's chat template when available (with a plain-text fallback).
* **Answer Generation :** Runs `Qwen/Qwen3-0.6B` (via Hugging Face transformers pipeline) to generate grounded answers for single queries or batch search-result datasets.
* **Evaluation :** Compares top-k retrieved spans against ground-truth dataset spans using file equality and character-span overlap to compute recall@k.

## Chunking Strategy

A massive codebase like `vLLM` cannot be searched or fed into a language model all at once. **Chunking** breaks large files into smaller, self-contained pieces while keeping exact character coordinates so any matched chunk can be traced back to its exact spot in the original file.

### How It Works in Plain Terms
Think of chunking like slicing a textbook into study cards with page-and-line bookmarks—using different splitting rules depending on whether you are reading code or prose:
1. **Format-Aware Splitting — Code (`.py`) vs. Documentation (`.md`, `.txt`):**
   * **Python source files (.py):** Split recursively along code-oriented separators (such as class/function definitions, blank lines, and line/character boundaries) so logical blocks stay intact rather than getting cut mid-statement.
   * **Documentation files (.md, .txt):** Split using fixed-size / paragraph-oriented chunking suited to prose and section text rather than code syntax blocks.
2. **Size Caps (max_chunk_size) — "Keep cards small enough to stay focused."**  
   If a block or section exceeds the budget, it is split further so each chunk stays within max_chunk_size (configurable within `600..2000` characters, defaulting to `1500`). Focused chunks improve BM25 precision and keep context prompts compact.
3. **Exact Character Spans — "Never lose the bookmark."**  
   Every chunk records file_path, first_character_index, and last_character_index relative to the source file so retrieval results (MinimalSource) and evaluation (recall@k) can verify exact file and span overlap.
4. **Dual Text Fields (content vs. indexed_text) — "Keep raw code clean, make search text rich."**  
   Each ChunkRecord stores the raw content slice alongside indexed_text (enriched with file path and symbol/structural metadata) so lexical search can match filenames and identifiers while generation sees clean source text.


### How It Connects to Indexing & Retrieval
- **During chunking & indexing:** Files under `data/raw/vllm-0.10.1` are segmented into ChunkRecord items (file_path, first_character_index, last_character_index, content, indexed_text), saved to chunks.json, and indexed across code and docs corpora.
- **During retrieval & evaluation:** BM25 ranks chunks via indexed_text and returns lightweight span coordinates (MinimalSource), which are checked against ground-truth spans using file match and character-range overlap.

## Retrieval Method
To locate the most relevant code and documentation chunks without relying on heavy neural embeddings, this pipeline uses **BM25 (Best Matching 25)**—a classic lexical ranking algorithm that scores each chunk against a user query using term rarity, term frequency saturation, and length normalization.

### How It Works in Plain Terms
Think of BM25 as a smart keyword search engine that balances three signals:
1. **IDF (Inverse Document Frequency) — "How rare is this word?"**  
   Common words like `def`, `return`, or `the` appear in thousands of files and tell you very little.
2. **Term Frequency Saturation — "Don't reward repetition forever."**  
   A chunk that mentions a keyword 5 times is more relevant than one that mentions it once, but mentioning it 50 times isn't 10× better. BM25 applies diminishing returns (controlled by parameter k1).
3. **Document Length Normalization — "Keep it fair for short and long chunks."**  
   A long chunk naturally has more chances to contain a query word. BM25 normalizes the score against the average chunk length (controlled by parameter `b`) so concise, focused chunks aren't drowned out.

### The Core Formulas
For a query $Q$ containing terms $q_1, \dots, q_n$ and a chunk $D$:

$$\text{BM25}(D, Q) = \sum_{i=1}^{n} \text{IDF}(q_i) \cdot \frac{f(q_i, D) \cdot (k_1 + 1)}{f(q_i, D) + k_1 \cdot \left(1 - b + b \cdot \frac{|D|}{\text{avgdl}}\right)}$$

Where:
- $f(q_i, D)$ is the frequency of term $q_i$ in chunk $D$.
- $|D|$ is the length of chunk $D$, and $\text{avgdl}$ is the average chunk length across the corpus.
- $k_1$ controls term-frequency saturation; $b$ controls length normalization.

$$\text{IDF}(q_i) = \ln\left(\frac{N - n(q_i) + 0.5}{n(q_i) + 0.5} + 1\right)$$

Where:
- $N$ is the total number of indexed chunks.
- $n(q_i)$ is the number of chunks containing term $q_i$.

### Indexing vs. Retrieval
- **During indexing:** Chunks are stored with enriched `indexed_text` (file paths, symbols, and content), and the BM25 statistics (term frequencies, document lengths, and IDF weights) are computed over the code and `docs corpora.
- **During retrieval:** The query is tokenized and scored against the indexed chunks using BM25. The top-k chunks are returned as lightweight MinimalSource spans (file_path, first_character_index, last_character_index).

## Performance Analysis

Retrieval quality is evaluated using **Recall@k**, which measures the fraction of ground-truth source spans for a question that overlap with at least one retrieved chunk in the top-k results (matching `file_path` with character-span IoU >= 0.05). In `RagCLI.evaluate`, per-question recall is averaged across all evaluated questions, and `evaluate_student_search_results` reports cutoffs across single-query and dataset runs against `data/processed/chunks.json`.

### Recall@k Summary (Docs Public Dataset)

| Metric | Score | Percentage | Threshold / Notes |
| :--- | :---: | :---: | :--- |
| Recall@1 | 0.650 | 65.0% | Top-1 retrieval hit rate |
| Recall@3 | 0.860 | 86.0% | Top-3 retrieval hit rate |
| Recall@5 | 0.900 | 90.0% | Meets docs threshold (>= 80%) |
| Recall@10 | 0.930 | 93.0% | Top-10 retrieval hit rate |

### Latency & Overhead Breakdown

* **BM25 indexing & retrieval:** Precomputing corpus statistics, IDF weights, and postings in `Index` keeps lexical lookup fast relative to generation, while `chunker` separates `.py` structural chunking from `.md`/`.txt` windowing.
* **Model loading & generation:** On CPU, end-to-end latency in `AnswerGeneration` is dominated by initializing the `Qwen/Qwen3-0.6B` text-generation pipeline and running autoregressive decoding (`max_new_tokens`).
* **Context bounding:** `ContextAugmenter` caps per-query prompt size and serialization cost using `max_source_chars` (default `2000`) and `max_context_chars` (default `6000`), preventing oversized chunks from inflating attention and decoding time.

## Design Decisions
* **Schema separation via inheritance (MinimalSource vs. ChunkRecord):** <u>MinimalSource</u> holds lightweight span coordinates (file_path, first_character_index, last_character_index) used across retrieval results and evaluation outputs, while <u>ChunkRecord</u> subclasses MinimalSource to add content and indexed_text during chunking.
* **Bounded prompt budgets:** ContextAugmenter enforces max_source_chars per snippet and max_context_chars across the assembled context so long code chunks do not overflow model context windows.
* **Pipeline-backed generation & chat templates:** Using <u>transformers.pipeline</u> with chat-template formatting and deterministic greedy decoding (`do_sample=False`) keeps generation straightforward and reproducible.
* **Shared CLI helpers:** Factoring common path/index setup and query normalization into helper methods in RagCLI reduces code duplication across search, search_dataset, and answer.

## Challenges Faced
* **Pydantic validation mismatches between retrieval and chunk records:** Validating span-only retrieval dicts directly as ChunkRecord raised missing-field errors for content and indexed_text because retrieval outputs span metadata rather than full chunk records.
Aligning validation around MinimalSource for retrieved spans resolved the mismatch.
* **Dataset vs. search-result schema confusion:** Passing raw dataset files (rag_questions) directly into answer_dataset instead of StudentSearchResults  triggered validation errors; running search_dataset first produces the expected StudentSearchResults input schema.
* **Slice boundary & fallback bugs in context building:** Early drafts had slice-index and fallback-return bugs 


## Instructions
### Prerequisites & Installation
* Linux environment with Python 3.10+ and `uv` installed.
* Clone the repository and sync dependencies with `uv`:

#### Install dependencies:
```bash
make install (or uv sync)
```

#### Execution
* Index the codebase:
```bash
make run (or uv run python -m src index)
```

#### Example Usage
* Run a single-question search:
```bash
uv run python -m src search "What activation formats does the fused batched MoE layer return in vLLM?"
```

* Run for retrieving segment each corpus at its own file:
```bash
uv run python -m src search_dataset data/datasets/AnsweredQuestions/dataset_docs_public.json
```

* Answer generation for each question in dataset:
```bash
uv run python -m src answer_dataset data/output/search_results/dataset_docs_public.json
```

* Answer generation for a a single-question:
```bash
uv run python -m src answer "What activation formats does the fused batched MoE layer return in vLLM?" --k 2
```

* Run my evaluation on dataset:
```bash
uv run python -m src evaluate  data/output/search_results/search_result_dataset_docs_public.json data/datasets/AnsweredQuestions/dataset_docs_public.json --k 5
```

## Resources:

https://en.wikipedia.org/wiki/Okapi_BM25

https://huggingface.co/docs/transformers/main_classes/pipelines

https://www.learnrag.online/learn/7-evaluation/

https://docs.langchain.com/langsmith/evaluate-rag-tutorial

https://huggingface.co/learn/cookbook/en/rag_evaluation

https://www.elastic.co/blog/practical-bm25-part-2-the-bm25-algorithm-and-its-variables

https://towardsdatascience.com/retrieval-augmented-generation-intuitively-and-exhaustively-explain-6a39d6fe6fc9/

https://www.geeksforgeeks.org/nlp/what-is-bm25-best-matching-25-algorithm/

https://community.databricks.com/t5/technical-blog/the-ultimate-guide-to-chunking-strategies-for-rag-applications/ba-p/113089

https://docs.langchain.com/oss/python/deepagents/retrieval

https://endjin.com/blog/how-to-implement-augmentation-in-rag

https://arpitbhayani.me/blogs/bm25/