# Architecture & How It Works

## Overview

This PDF summarizer uses **hierarchical summarization** with **token-accurate chunking** to process documents of any size. The system handles documents larger than an LLM's context window by breaking them into manageable pieces and summarizing recursively.

## The Four Stages

```
PDF File → [1. Extract] → [2. Tokenize & Chunk] → [3. Summarize Chunks] → [4. Final Summary]
```

### Stage 1: PDF Text Extraction

Extracts raw text from PDF pages using PyPDF2.

**Input:** PDF file (100 pages)
**Output:** Text string (150,000 characters)

### Stage 2: Tokenization & Chunking

**Why tokenize instead of counting characters?**

LLMs have **token limits**, not character limits. Token count varies wildly by content:
- Simple text: `"the cat sat"` = ~4.9 chars/token
- Technical text: `async def fetch()` = ~3.4 chars/token
- **30-40% variation!**

Character-based chunking **fails unpredictably**:
```python
chunk = text[0:12000]  # 12K characters
# Could be 2,500 tokens ✓ (wastes context)
# Could be 4,500 tokens ✗ (exceeds limit → error!)
```

Token-based chunking is **reliable**:
```python
tokens = tokenizer.encode(text)     # Count accurately
chunk = tokens[0:3000]               # Exactly 3000 tokens
text = tokenizer.decode(chunk)       # Convert back
```

**Process:**
1. Load tokenizer matching LLM family (Llama, GPT, etc.)
2. Tokenize entire text: `[42, 1523, 9845, ...49999]`
3. Split into 3000-token chunks with 100-token overlap
4. Decode back to text

**Why overlap?** Prevents losing context at chunk boundaries.

**Input:** 150,000 characters
**Output:** 17 text chunks, each exactly 3000 tokens

### Stage 3: Chunk Summarization

Each chunk is sent to the LLM for summarization.

**Process:**
1. Clean text (remove citations, years)
2. Create prompt: `"Summarize in 10 sentences..."`
3. Call LLM API with **adaptive max_tokens**:
   - 10 sentences → reserve ~300 tokens (not 3000!)
   - Leaves more room for input
4. Get summary (typically 200 tokens)

**Adaptive sizing is critical** because LM Studio calculates:
```
Total context = input_tokens + max_tokens
```

Old approach: 2,000 input + 3,000 reserved = 5,000 total (fails on 4K models)
New approach: 2,000 input + 300 reserved = 2,300 total (fits comfortably)

**Input:** 17 chunks × 3000 tokens each
**Output:** 17 summaries × 200 tokens each = 3,400 tokens

### Stage 4: Recursive Hierarchical Summarization

Combines chunk summaries into one final summary. Uses recursion for large documents.

**Token count check:**
```python
combined = " ".join(summaries)
token_count = tokenizer.encode(combined)

if token_count <= max_input_tokens:
    return summarize(combined)  # Direct summarization
else:
    # Recursive approach
    batches = group_into_batches(summaries)
    intermediate = [summarize(batch) for batch in batches]
    return recursive_summarize(intermediate)  # Recurse!
```

**Example (77 chunks):**
```
Level 0: 77 summaries (25,902 tokens) → Too large!
  ↓ Batch into 11 groups
Level 1: 11 intermediate summaries (2,200 tokens) → Still too large
  ↓ Batch into 2 groups
Level 2: 2 summaries (400 tokens) → Fits!
  ↓ Final summarization
Final: 1 summary (400 tokens)
```

**Batching logic:**
- Use 50% of `max_input_tokens` for safety margin
- Accounts for prompt overhead and tokenizer variance
- Automatically adapts to document size

## Configuration

Key settings in `CONFIG` (main.py):

```python
CONFIG = {
    "chunk_size": 3000,          # Tokens per chunk
    "max_input_tokens": 5000,    # Batching threshold (set based on your model)
    "numsentences": 10,          # Per-chunk summary length
    "numfinalsent": 20,          # Final summary length
}
```

**Setting max_input_tokens:**

LM Studio allocates context dynamically: `input + max_tokens <= model_context`

| Model Context | Set max_input_tokens | Batches ~N Summaries |
|---------------|----------------------|----------------------|
| 4K            | 2000                 | 5-6 per batch        |
| 8K            | 5000                 | 14-15 per batch      |
| 16K           | 10000                | 30 per batch         |
| 32K           | 20000                | 60 per batch         |

If you get 400 errors, reduce `max_input_tokens` by 50%.

## Why This Design?

### Token-Accurate Chunking
- **Prevents errors:** Guaranteed to fit in LLM context
- **Maximizes efficiency:** No wasted context space
- **Predictable:** Same token count regardless of content type

### Adaptive max_tokens
- **Efficient:** Only reserves space needed (300 vs 3000 tokens)
- **Compatible:** Works with LM Studio's dynamic allocation
- **Flexible:** Adjusts based on expected output

### Recursive Summarization
- **Scalable:** Handles any document size (tested 77+ chunks)
- **Automatic:** No manual configuration
- **Fault-tolerant:** Conservative batching prevents failures

### Why Approximate Tokenizer Works

You might wonder: "Why not use the exact LLM tokenizer?"

**Reason:** The exact tokenizer may not be available (proprietary models).

**Solution:** Use a similar tokenizer (same family: Llama, GPT, etc.)
- Token counts within 5-10% of actual
- We use 50% safety margin
- Even with 10% error, still fits comfortably

Example: Using Llama tokenizer for Qwen model
- Llama: 2,500 tokens
- Qwen: 2,400 tokens (4% difference)
- With 50% margin: 2,500 input + 300 response = 2,800 total
- Fits in 4K context with room to spare

## Performance

**Time complexity:** O(chunks × LLM_time)
- 77 chunks × ~60 sec = ~77 minutes (sequential)
- Could parallelize chunk processing (future enhancement)

**Space:** Checkpoint files store full state:
- Original text: ~150KB
- All chunks: ~150KB
- All summaries: ~20KB
- **Total: ~320KB per document**

Small price for true resumability.
