# Augmentation and Generation in RAG Against the Machine

This document explains the two final stages of the project pipeline:

```text
Retrieved source spans
  -> Context augmentation
  -> Prompt formatting
  -> Token-budget enforcement
  -> Language-model generation
  -> Answer
```

The implementation is in [augmenter.py](./augmenter.py) and [generator.py](./generator.py). The CLI orchestration is in [__main__.py](./__main__.py).

## 1. Project context

RAG Against the Machine answers questions about a local codebase. The default repository is `data/raw/vllm-0.10.1`.

The pipeline is:

1. **Chunking:** Split source files into bounded chunks and record exact character spans.
2. **Indexing:** Separate code and documentation and build separate BM25 indexes.
3. **Retrieval:** Rank chunks against a question using BM25.
4. **Augmentation:** Read the original source files, place selected text into a prompt, and enforce both character and model token budgets.
5. **Generation:** Use Qwen to generate an answer from the prompt.
6. **Evaluation:** Compare retrieved spans with dataset source spans using overlap-based recall.

The augmenter and generator do not perform retrieval themselves. They receive retrieval results as `MinimalSource` objects.

---

## 2. Foundations

### Retrieval-Augmented Generation

RAG combines:

- **Retrieval:** Find relevant source chunks.
- **Augmentation:** Put those sources into the model prompt.
- **Generation:** Ask a language model to answer using the supplied context.

The model does not receive the whole repository. It receives only the sources that retrieval selected and augmentation budgeted.

### Context window

The context window is the maximum amount of text a model can process in one call. It includes the system instructions, context, question, and generated answer.

This project applies two layers of budgeting:

1. **Character budgets (fast pre-filter):**
   - `max_source_chars`: 2000 characters per source, by default.
   - `max_context_chars`: 6000 characters across all sources, by default.
2. **Token budget (exact model check):**
   - When `tokenizer` and `model_config.max_position_embeddings` are available, `augment()` encodes the rendered prompt and reserves `max_new_tokens` for the answer:
     $$\text{limit} = \max(1,\ \text{max\_position\_embeddings} - \max(1,\ \text{max\_new\_tokens}))$$

### Causal language modeling

The project uses Qwen, a causal or autoregressive language model. It predicts:

```text
P(next token | previous tokens)
```

Generation proceeds token by token until it reaches an end-of-sequence condition or `max_new_tokens`.

### Grounded generation

The system prompt asks the model to:

- Rely strictly on the provided context.
- Avoid inventing facts or paths.
- Be clear and concise.

This is a prompt-level instruction, not a guarantee. The project has no independent fact checker or citation verifier.

---

## 3. Stage: Context augmentation

Context augmentation is implemented by `ContextAugmenter` in [augmenter.py](./augmenter.py).

Its responsibilities are:

1. Receive a question and `max_new_tokens`.
2. Receive lightweight retrieved source coordinates.
3. Read the original source files.
4. Extract relevant character slices.
5. Truncate oversized snippets.
6. Respect the total character budget.
7. Format the system, context, and question messages with a chat template when supported.
8. Enforce the model's token limit (`max_position_embeddings - max_new_tokens`) by dropping trailing blocks or halving a single oversized block.

### Retrieved source data contract

Sources are `MinimalSource` objects defined in [data_validation.py](./data_validation.py):

```python
file_path
first_character_index
last_character_index
```

A source contains location data, not chunk text:

```json
{
  "file_path": "data/raw/vllm-0.10.1/example.py",
  "first_character_index": 100,
  "last_character_index": 800
}
```

This separation keeps retrieval results lightweight. Chunk content is reconstructed from the original file during augmentation.

### Augmentation flow

`ContextAugmenter.augment()` performs this sequence:

```text
ranked sources
  -> open original file (UTF-8)
  -> calculate character slice
  -> truncate source to 2000 characters
  -> build a numbered source header
  -> add it to context if the 6000-char budget permits
  -> format the complete prompt
  -> if tokenizer & model_config.max_position_embeddings exist:
       compute limit = max(1, max_tokens - max(1, max_new_tokens))
       while prompt tokens > limit:
         if > 1 block: pop lowest-ranked block
         else: halve blocks[0] and strip (return "", "" if empty)
  -> return (context, prompt)
```

### Reading the original text

For every source:

```python
content = Path(src.file_path).read_text(encoding="utf-8")
start = max(0, src.first_character_index)
end = min(len(content), src.last_character_index)
snippet = content[start:end][: self.max_source_chars].strip()
```

The boundaries are:

- `start = max(0, start)`: prevents a negative slice index.
- `end = min(file_length, end)`: prevents slicing past the file.
- `[:max_source_chars]`: limits this source to the configured size.

These indices are exact character offsets from chunk creation.

### Per-source budget

Every source is limited independently:

```text
2000 characters maximum per source
```

This prevents one large chunk from consuming the entire context.

If a source is longer than 2000 characters, only the first 2000 characters are retained.

### Total context budget

The augmenter tracks `used_chars` while constructing the context:

```python
if used_chars + len(entry) > self.max_context_chars:
    break
```

When the 6000-character budget would be exceeded, the loop stops completely.

For example:

```text
Source 1 fits
Source 2 does not fit
-> Stop; do not consider Source 3
```

This is rank-priority budgeting:

- Sources remain in retrieval rank order.
- Later sources are not considered after the first source that does not fit.

### Model token-budget enforcement

After character-budgeting, `augment()` checks the exact prompt token count when both `tokenizer` (with `encode`) and `model_config.max_position_embeddings` are present:

```python
limit = max(1, max_tokens - max(1, max_new_tokens))
while blocks:
    context = "\n\n".join(blocks)
    prompt = self.format_prompt(
        question=question,
        context=context,
        tokenizer=tokenizer,
    )
    enc = len(tokenizer.encode(prompt, add_special_tokens=False))
    if enc <= limit:
        return context, prompt
    if len(blocks) > 1:
        blocks.pop()
    else:
        blocks[0] = blocks[0][: len(blocks[0]) // 2].strip()
        if not blocks[0]:
            return "", ""
return "", ""
```

This ensures:

- Output headroom (`max_new_tokens`) is reserved so generation is not squeezed at the context ceiling.
- Lowest-ranked sources are dropped first to preserve higher-ranked evidence.
- A single oversized block is progressively halved rather than discarded immediately, keeping as much of the top source as fits.
- If nothing remains (or `system_prompt` + `question` alone overflow), it returns `("", "")` to trigger abstention.

### Constructed source blocks

Each accepted source is formatted approximately as:

```text
[Source 1] data/raw/vllm-0.10.1/example.py (100:800)
source text

[Source 2] data/raw/vllm-0.10.1/example.py (900:1500)
source text
```

The header identifies:

- Retrieval rank.
- File path.
- Original character span.

This gives the model source boundaries and can make it easier to connect statements with locations.

### Context versus prompt

The augmenter produces two values:

```python
context
prompt
```

`context` contains only the assembled source blocks that survived both character and token budgeting:

```text
[Source 1] ...
[Source 2] ...
```

`prompt` contains the complete model input:

```text
system instructions
+ context
+ question
+ answer request
```

### Chat-template formatting

`format_prompt()` first creates two structured chat messages:

```python
[
    {"role": "system", "content": system_prompt},
    {
        "role": "user",
        "content": "Context:\n...\n\nQuestion:\n..."
    },
]
```

It then calls:

```python
tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=False,
)
```

The arguments mean:

- `tokenize=False`: Return formatted text instead of token IDs.
- `add_generation_prompt=True`: Add the model-specific prefix that tells the model to begin an assistant response.
- `enable_thinking=False`: Disable Qwen's optional thinking behavior when supported.

If chat-template formatting fails or the tokenizer lacks `apply_chat_template`, the fallback is:

```text
System prompt

Context:
<context>

Question:
<question>

Answer:
```

### Insufficient context

If no file can be read, every snippet is empty, or token-budget trimming empties the remaining block:

```python
return "", ""
```

The generator then returns:

```text
Insufficient context to answer the question.
```

This prevents generation without evidence.

### Augmentation trade-offs

#### Precision versus coverage

A small context:

- Uses less memory.
- Contains less irrelevant text.
- May omit useful evidence.

A large context:

- Covers more source text.
- Costs more computation.
- May distract the model.
- May overflow the context window.

#### Character versus token limits

Character limits (`max_source_chars`, `max_context_chars`) are fast approximations, while the token check against `model_config.max_position_embeddings - max_new_tokens` is the exact guardrail against context-window overflow.

#### Top-k versus actual context

Retrieval and augmentation use separate limits:

- `k` controls how many retrieval results are returned.
- `max_source_chars` controls how much of each source is accepted.
- `max_context_chars` controls the total assembled context before token checks.
- `max_position_embeddings - max_new_tokens` caps the final rendered prompt tokens.

Retrieving 10 sources does not mean the model receives all 10 sources.

---

## 4. Stage: Answer generation

Answer generation is implemented by `AnswerGeneration` in [generator.py](./generator.py).

It:

1. Validates the question.
2. Calls `ContextAugmenter` with `tokenizer`, `model_config`, and `max_new_tokens`.
3. Sends the rendered prompt to Qwen.
4. Controls decoding.
5. Extracts generated text.
6. Supports single-result and dataset answer generation.

### Model loading

The default model is:

```text
Qwen/Qwen3-0.6B
```

It is loaded through a Transformers text-generation pipeline:

```python
pipeline(
    "text-generation",
    model=model_name,
    trust_remote_code=True,
    device="cpu",
)
```

The pipeline combines:

- A tokenizer.
- The model.
- Input tokenization.
- Decoding.
- Output conversion.

`trust_remote_code=True` permits model-specific implementation code downloaded from Hugging Face.

`device="cpu"` means CPU inference. The project does not explicitly configure GPU inference.

### Single-answer flow

`generate_answer()` performs:

```text
validate question
  -> augment question, sources, tokenizer, model_config, max_new_tokens
  -> verify non-empty context
  -> run Qwen
  -> extract and clean answer
```

```python
context, prompt = self.augmenter.augment(
    question=question.strip(),
    sources=sources,
    tokenizer=self.pipe.tokenizer,
    model_config=getattr(getattr(self.pipe, "model", None), "config", None),
    max_new_tokens=max_new_tokens,
)
```

Passing `model_config` via nested `getattr` keeps the call safe even if a mock or custom pipeline omits `model` or `config`.

### Generation parameters

```python
outputs = self.pipe(
    prompt,
    max_new_tokens=max(1, max_new_tokens),
    do_sample=False,
    return_full_text=False,
)
```

#### `max_new_tokens`

This limits newly generated tokens, not the input prompt length. It is also passed to `augment()` so the token budget reserves headroom for the generated answer.

The project raises the value to at least 1:

```python
max(1, max_new_tokens)
```

Therefore, a requested zero or negative value is converted to one.

#### `do_sample=False`

Sampling is disabled. The model uses a non-random deterministic decoding path instead of probabilistically choosing among alternatives.

Other possible strategies include:

- Temperature sampling.
- Top-k sampling.
- Top-p or nucleus sampling.
- Beam search.
- Contrastive decoding.

These are not configured here.

#### `return_full_text=False`

The pipeline should return only the generated answer rather than the prompt plus generated answer.

This matters because the prompt can contain thousands of source characters.

### Extracting generated text

The normal pipeline result is:

```python
generated = outputs[0]["generated_text"]
```

The project also handles a list-valued chat result:

```python
if isinstance(generated, list):
    generated = generated[-1].get("content", "")
```

The result is converted to a string and stripped.

Different Transformers implementations can represent generated chat content differently, so this compatibility handling matters.

### Empty-question behavior

If the question is empty or whitespace-only:

```text
No question provided.
```

The augmenter and model are not called.

### Answering one search-result object

`answer_search_result()` converts one [MinimalSearchResults](./data_validation.py) object into a [MinimalAnswer](./data_validation.py):

```text
question_id
+ question
+ retrieved_sources
+ answer
```

### Batch answers

`answer_dataset_payload()` processes a list of search results sequentially:

```text
Question 1 -> answer 1
Question 2 -> answer 2
Question 3 -> answer 3
```

It uses `tqdm` only for a progress bar.

Important consequences:

- The model is loaded once.
- Every question performs a separate model call.
- There is no batch prompt tensor.
- Memory is comparatively predictable.
- Large datasets are slow because every answer requires autoregressive decoding.

### Dataset input and output

`answer_dataset()` reads a `StudentSearchResults` JSON:

```json
{
  "search_results": [
    {
      "question_id": "...",
      "question": "...",
      "retrieved_sources": []
    }
  ],
  "k": 10
}
```

It writes a `StudentSearchResultsAndAnswer` JSON:

```json
{
  "search_results": [
    {
      "question_id": "...",
      "question": "...",
      "retrieved_sources": [],
      "answer": "..."
    }
  ],
  "k": 10
}
```

The normal workflow is:

```text
search_dataset
  -> retrieval JSON
  -> answer_dataset
  -> answer JSON
```

---

## 5. Complete single-question flow

The CLI implementation is in [__main__.py](./__main__.py).

```text
RagCLI.answer(query)
  -> validate query
  -> build Retriever
  -> BM25 retrieval
  -> convert results to MinimalSource objects
  -> construct AnswerGeneration
  -> augment question and sources
  -> read original source files
  -> extract and truncate snippets
  -> render chat prompt
  -> enforce model token budget (max_position_embeddings - max_new_tokens)
  -> Qwen pipeline generation
  -> return answer
```

The complete augmented flow is:

```text
Question
  -> BM25 retrieves ranked source spans
  -> Augmenter reads original files
  -> Source text is truncated and char-bounded
  -> System instruction, context, and question become a prompt
  -> Tokenizer renders chat format and verifies token budget
  -> Qwen predicts answer tokens
  -> Generated text is cleaned and returned
```

---

## 6. Complete dataset flow

```text
RagCLI.search_dataset
  -> Retriever.search_dataset
  -> each question is retrieved
  -> MinimalSearchResults objects are serialized
  -> StudentSearchResults JSON is written

RagCLI.answer_dataset
  -> AnswerGeneration.answer_dataset
  -> StudentSearchResults JSON is validated
  -> each result receives an answer
  -> StudentSearchResultsAndAnswer JSON is written
```

The retrieval file is therefore an interface between the search stage and generation stage.

---

## 7. Data and information boundaries

### Retrieval output

Retrieval returns only:

```text
file path
first character index
last character index
```

### Augmentation output

Augmentation returns:

- Plain bounded `context` (verified against both character and token budgets).
- Complete rendered `prompt` text.

### Generation output

Generation returns free-form natural language.

The project does not provide:

- Guaranteed citations.
- A confidence score.
- Structured evidence labels.
- Independent fact verification.

The answer may include a source path or quote based on the prompt, but it is not guaranteed to be correct or fully grounded.

---

## 8. Technical failure modes

### Relevant chunk, wrong span

BM25 may locate the correct file but return a chunk that omits the exact answer.

### Correct span, excessive truncation

The answer may be outside the first 2000 characters of the selected source, or halved out during single-block token trimming.

### Context budget reached before useful evidence

A highly ranked but low-value source can consume enough of the 6000-character budget to exclude later evidence.

### Repeated re-encoding during single-block trimming

If a single block greatly exceeds `max_position_embeddings - max_new_tokens`, halving `blocks[0]` inside the `while` loop re-runs `format_prompt()` and `tokenizer.encode()` on each iteration.

### Non-context token bloat

If `system_prompt` and `question` alone exceed the token limit, halving `blocks[0]` shrinks the context to empty and abstains without explicitly logging that the prompt overhead itself overflowed.

### The model ignores or misuses context

The system prompt asks for grounding, but there is no runtime mechanism that verifies every answer statement against retrieved text.

### Missing or unreadable file

A source is skipped when:

- The path is missing.
- Reading the file fails.
- The character range produces no text.
- The extracted text is empty.

### Chat-template failure

If model-specific chat formatting raises an exception, the augmenter prints the exception and falls back to plain text.

### Generation latency

Generation is CPU-heavy because:

- The model must load in memory.
- Prompt preprocessing requires tokenization.
- Every new token requires autoregressive decoding.
- Larger contexts generally increase memory and processing costs.
- Batch dataset answers perform many separate model calls.

### No validation of answer quality

The project validates input and output JSON using Pydantic, but Pydantic does not verify whether the answer is factually correct.

---

## 9. Important theoretical concepts

### Transformer models

Understand:

- Embedding vectors.
- Multi-head attention.
- Positional information.
- Feed-forward layers.
- Residual connections.
- Layer normalization.
- Decoder-only architecture.

### Tokenization

Understand:

- Subword tokenization.
- Why character counts differ from token counts.
- Special tokens.
- Chat-template tokens.
- Context length measured in tokens (`max_position_embeddings`).

### Decoding

Understand:

- Greedy decoding.
- Beam search.
- Temperature.
- Top-k.
- Top-p or nucleus sampling.
- Repetition penalty.
- End-of-sequence handling.

This project uses greedy-style deterministic decoding with `do_sample=False`.

### Chat prompting

Understand:

- System instructions.
- User messages.
- Assistant messages.
- Instruction hierarchy.
- Generation prompts.
- Prompt injection in retrieved text.

### RAG quality

Understand:

- Retriever recall.
- Retriever precision.
- Answer correctness.
- Groundedness.
- Hallucination.
- Citation quality.
- Context relevance.
- Chunk overlap.
- Re-ranking.
- Hybrid BM25 and embedding retrieval.

### RAG evaluation

Understand:

- Recall@k.
- Character-span overlap.
- File equality.
- LLM-as-a-judge.
- Human evaluation.
- Semantic answer similarity.
- Exact-answer matching.
- Per-question versus aggregate metrics.

---

## 10. Key mental model

Augmentation is **data selection, budgeting, and prompt construction**.

Generation is **probabilistic text prediction conditioned on that prompt**.

```text
Retrieval decides what evidence might be relevant.
Augmentation decides what evidence fits inside the character and token budgets.
The prompt template decides how evidence and instructions are presented.
Generation decides which words the model predicts next.
```