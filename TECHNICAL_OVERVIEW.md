# Technical Overview: How the PDF Summarizer Works

## High-Level Architecture

This PDF summarizer uses a **hierarchical summarization approach** to handle documents of arbitrary length. The process involves four main stages:

1. **PDF Text Extraction** - Convert PDF to raw text
2. **Tokenization & Chunking** - Break text into manageable, token-counted pieces
3. **Chunk Summarization** - Summarize each piece individually using an LLM
4. **Final Summarization** - Combine chunk summaries into a cohesive final summary

### Visual Pipeline

```
┌─────────────────────────────────────────────────────────────────────┐
│                         INPUT: PDF FILE                             │
│                    (e.g., 100 pages, 50,000 tokens)                 │
└────────────────────────────┬────────────────────────────────────────┘
                             │
                             ▼
        ╔════════════════════════════════════════════╗
        ║  STAGE 1: PDF TEXT EXTRACTION              ║
        ║  • PyPDF2 reads PDF structure              ║
        ║  • Extracts text page by page              ║
        ║  • Output: 150,000 character string        ║
        ╚════════════════════════════════════════════╝
                             │
                             ▼
        ╔════════════════════════════════════════════╗
        ║  STAGE 2: TOKENIZATION & CHUNKING          ║
        ║  • Load model tokenizer (Llama-3.1)        ║
        ║  • Encode text → [0, 1, 2, ..., 49999]     ║
        ║  • Split into 3000-token chunks            ║
        ║  • Add 100-token overlap between chunks    ║
        ║  • Decode back to text                     ║
        ║  • Output: 17 text chunks                  ║
        ╚════════════════════════════════════════════╝
                             │
                ┌────────────┴────────────┐
                │                         │
                ▼                         ▼
     ┌──────────────────┐      ┌──────────────────┐
     │   Chunk 1        │      │   Chunk 2        │     ...  Chunk 17
     │  (3000 tokens)   │      │  (3000 tokens)   │
     └────────┬─────────┘      └────────┬─────────┘
              │                         │
              ▼                         ▼
   ╔═══════════════════════╗  ╔═══════════════════════╗
   ║ STAGE 3: LLM CALL #1  ║  ║ STAGE 3: LLM CALL #2  ║  ... (17 calls)
   ║ • Clean text          ║  ║ • Clean text          ║
   ║ • Build prompt        ║  ║ • Build prompt        ║
   ║ • Send to local LLM   ║  ║ • Send to local LLM   ║
   ║ • Generate summary    ║  ║ • Generate summary    ║
   ╚═══════════════════════╝  ╚═══════════════════════╝
              │                         │
              ▼                         ▼
      ┌──────────────┐          ┌──────────────┐
      │  Summary 1   │          │  Summary 2   │        ... Summary 17
      │ (200 tokens) │          │ (200 tokens) │
      └──────┬───────┘          └──────┬───────┘
             │                         │
             └────────────┬────────────┘
                          │
                          ▼
          ╔═══════════════════════════════════════╗
          ║  COMBINE ALL SUMMARIES                ║
          ║  Summary1 + Summary2 + ... + Summary17║
          ║  Total: ~3,400 tokens                 ║
          ╚═══════════════════════════════════════╝
                          │
                          ▼
          ╔═══════════════════════════════════════╗
          ║  STAGE 4: FINAL LLM CALL              ║
          ║  • Send combined summaries to LLM     ║
          ║  • Request 20-sentence summary        ║
          ║  • LLM synthesizes overall themes     ║
          ╚═══════════════════════════════════════╝
                          │
                          ▼
        ┌─────────────────────────────────────────┐
        │      FINAL SUMMARY (20 sentences)       │
        │         ~400 tokens, ~2000 chars        │
        │                                         │
        │  Compression: 50,000 → 400 tokens       │
        │  Ratio: 125x compression                │
        └─────────────────────────────────────────┘
```

## Why Tokenization Matters

### The Token Limit Problem

Large Language Models (LLMs) have a **context window** - a maximum number of tokens they can process in a single request. For example:
- GPT-3.5: ~4,096 tokens
- GPT-4: ~8,192 tokens
- Local models (like Llama-3.1): typically 4,096-8,192 tokens

A typical research paper might be **50,000+ tokens**, far exceeding these limits.

### What is a Token?

A **token** is a unit of text that an LLM processes. Tokens are NOT the same as characters or words:
- 1 token ≈ 4 characters (English)
- 1 token ≈ 0.75 words (English)
- Common words: "the" = 1 token
- Uncommon words: "tokenization" = 3-4 tokens
- Special characters, code, non-English text have different ratios

**Example:**
```
Text: "The quick brown fox jumps over the lazy dog"
Tokens: ["The", " quick", " brown", " fox", " jumps", " over", " the", " lazy", " dog"]
Count: 9 tokens (10 words, 44 characters)
```

### Why Count Tokens Instead of Characters?

Because LLMs **think in tokens**, not characters. Sending a 4,000-character text might actually be:
- 1,000 tokens (mostly English) ✓ Fits in context
- 2,000 tokens (technical jargon, code) ✗ Might exceed limit

By counting tokens accurately, we ensure we never exceed the model's limits.

## Stage 1: PDF Text Extraction

**Code:** `extract_text_from_pdf()` (main.py:42-56)

```python
pdf_reader = PyPDF2.PdfReader(pdf_file)
for page in pdf_reader.pages:
    text += page.extract_text()
```

**What happens:**
- PyPDF2 reads the PDF file structure
- Extracts text from each page sequentially
- Concatenates all text into a single string

**Output:** Raw text string (e.g., 200,000 characters for a 100-page document)

**Note:** This text may contain:
- Formatting artifacts
- Citation markers like [1], [2]
- Page numbers, headers, footers
- These are cleaned in later stages

## Stage 2: Tokenization & Chunking

**Code:** `split_text_into_chunks()` (main.py:62-82)

This is where the **magic** happens to handle documents larger than the LLM's context window.

### Step 2.1: Load the Tokenizer

```python
tokenizer = AutoTokenizer.from_pretrained("allenai/Llama-3.1-Tulu-3-8B")
```

**What this does:**
- Loads the same tokenizer that the target LLM uses
- Ensures our token counting matches exactly what the LLM sees
- Critical for accuracy: different models tokenize text differently

**Why use the model's tokenizer?**
- Model A might tokenize "artificial" as ["art", "ificial"] = 2 tokens
- Model B might tokenize "artificial" as ["artificial"] = 1 token
- Using the wrong tokenizer would cause mismatched chunk sizes

### Step 2.2: Tokenize the Entire Text

```python
tokens = tokenizer.encode(text)
```

**What this does:**
- Converts the entire text into a list of token IDs
- Example: "Hello world" → [15339, 1917]
- Token IDs are integers that the LLM understands

**Input:** String (200,000 characters)
**Output:** List of integers (50,000 tokens)

### Step 2.3: Split into Chunks with Overlap

```python
chunk_size = 3000  # tokens
overlap = 100      # tokens

while start_index < len(tokens):
    end_index = start_index + chunk_size
    current_chunk = tokens[start_index:end_index]
    chunks.append(tokenizer.decode(current_chunk))
    start_index += chunk_size - overlap  # Move forward with overlap
```

**What this does:**

Creates overlapping "windows" of text, each exactly `chunk_size` tokens:

```
Document: [0, 1, 2, 3, 4, 5, 6, ..., 50000 tokens]

Chunk 1: [0    ........ 2999]              (tokens 0-2999)
Chunk 2:      [2900 .... 5899]             (tokens 2900-5899)
Chunk 3:           [5800 .... 8799]        (tokens 5800-8799)
         ...
         [overlap of 100 tokens between chunks]
```

**Why overlap?**

Overlapping ensures context continuity:
- Without overlap: "...the study concluded. [CHUNK BREAK] The implications are..."
- With overlap: Both chunks see "The study concluded" context
- Prevents losing meaning at chunk boundaries
- 100-token overlap ≈ 75 words of context

### Step 2.4: Decode Chunks Back to Text

```python
chunks.append(tokenizer.decode(current_chunk))
```

**What this does:**
- Converts token IDs back to human-readable text
- Each chunk is now a string again
- But each chunk is guaranteed to be ≤ 3000 tokens

**Output:** List of text chunks, each safe to send to the LLM

**Example output:**
```python
chunks = [
    "Introduction. Modern machine learning... [~12,000 characters]",
    "...approaches to training... [~12,000 characters]",
    "...experimental results show... [~12,000 characters]",
    # ... more chunks
]
```

## Stage 3: Chunk Summarization (LLM Processing)

**Code:** `summarize_text()` (main.py:110-115) and `generate_summary_with_lmstudio()` (main.py:85-107)

For each chunk, we send it to the LLM for summarization.

### Step 3.1: Clean the Text

```python
text = re.sub(r"\[[0-9]+\]", "", text)  # Remove citation markers like [1], [2]
text = re.sub(r"\d{4}", "", text)       # Remove years like 2023, 2024
```

**Why clean?**
- Citation markers are noise for summarization
- Years without context add no value
- Focuses the LLM on actual content

### Step 3.2: Construct the Prompt

```python
prompt = f"Provide a concise summary of the following text in {num_sentences} sentences.
Focus on the main points and avoid repetition:\n\n{text}"
```

**Prompt engineering:**
- Clear instruction: "concise summary"
- Specific constraint: "in N sentences"
- Guidance: "focus on main points, avoid repetition"
- The chunk text follows

**Why this matters:**
- LLMs are highly sensitive to prompt wording
- "Concise" prevents verbose output
- Sentence limit ensures consistent output size
- "Avoid repetition" addresses LLM tendency to be redundant

### Step 3.3: Call the LLM API

```python
data = {
    "model": "qwen/qwen3-30b-a3b-2507",
    "messages": [{"role": "user", "content": prompt}],
    "max_tokens": 3000,
    "temperature": 0.0
}

response = requests.post("http://localhost:1234/v1/chat/completions",
                        json=data, timeout=1200)
summary = response.json()["choices"][0]["message"]["content"]
```

**What happens here:**

1. **API Call Setup:**
   - Uses OpenAI-compatible API format (works with LM Studio, Ollama, etc.)
   - `messages` array: Simulates a chat conversation
   - `role: "user"`: We're asking a question

2. **LLM Parameters:**
   - `max_tokens: 3000`: LLM can respond with up to 3000 tokens
   - `temperature: 0.0`: Deterministic output (no randomness)
     - 0.0 = Always pick most likely token (consistent summaries)
     - 1.0 = Sample creatively (might vary between runs)

3. **Timeout:**
   - 1200 seconds (20 minutes) per chunk
   - Large models on consumer hardware can be slow
   - Prevents infinite hangs

4. **Retry Logic:**
   - Up to 3 attempts on failure
   - Exponential backoff: 5s, 10s, 20s delays
   - Handles temporary API issues

### Step 3.4: What the LLM Does

**Inside the LLM (simplified):**

1. **Tokenization:** LLM tokenizes the prompt + chunk text
2. **Embedding:** Converts tokens to high-dimensional vectors
3. **Attention Mechanism:**
   - Identifies important concepts, entities, relationships
   - Weights different parts of text by relevance
   - "Understands" context and meaning
4. **Generation:**
   - Generates summary token-by-token
   - Each token is predicted based on all previous tokens
   - Stops after N sentences or max_tokens
5. **Output:** Summary text (e.g., "This section discusses...")

**Example:**

**Input chunk (3000 tokens):**
```
The neural network architecture consists of multiple layers including
convolutional layers for feature extraction, pooling layers for
dimensionality reduction, and fully connected layers for classification.
The model was trained using stochastic gradient descent with a learning
rate of 0.001 and batch size of 32. We employed data augmentation
techniques including random rotations, flips, and color jittering to
improve generalization. The training process took 50 epochs and achieved
95% accuracy on the validation set...
[2700 more tokens of technical details]
```

**Output summary (10 sentences, ~200 tokens):**
```
This section describes a neural network architecture for image classification.
The model uses convolutional layers for feature extraction and pooling for
dimensionality reduction. Training was performed using stochastic gradient
descent with standard hyperparameters. Data augmentation techniques improved
model generalization. The model achieved 95% validation accuracy after 50
epochs. [5 more summary sentences]
```

**Reduction ratio:** 3000 tokens → 200 tokens = **15x compression**

### Step 3.5: Repeat for All Chunks

This process repeats for every chunk:
- Chunk 1 (tokens 0-2999) → Summary 1
- Chunk 2 (tokens 2900-5899) → Summary 2
- Chunk 3 (tokens 5800-8799) → Summary 3
- ...
- Chunk N → Summary N

**Checkpoint:** After each chunk summary completes, progress is saved.

## Stage 4: Final Summarization (Recursive Hierarchical Aggregation)

**Code:** `create_recursive_summary()` (main.py:118-183)

Now we have N chunk summaries, but we need ONE final summary. The challenge: N might be large (77+ chunks), making combined summaries exceed the context window.

### Step 4.1: Check Combined Token Count

```python
combined_text = " ".join(chunk_summaries)
combined_tokens = tokenizer.encode(combined_text)
token_count = len(combined_tokens)
```

**What this does:**
- Combines all chunk summaries into single text
- Counts exact tokens using the model's tokenizer
- Determines if this fits in the context window

**Example calculation:**
- 77 chunks × 200 tokens per summary = **15,400 tokens**
- Model context limit: ~8,192 tokens
- Available for input text: ~2,500 tokens (leaving room for prompt + response)
- **Result:** Too large! Need recursive approach.

### Step 4.2: Recursive Summarization Decision

```python
max_input_tokens = 2500

if token_count <= max_input_tokens:
    # Fits! Summarize directly
    return summarize_text(combined_text, num_sentences=20)
else:
    # Too large! Use recursive approach
    # ... group into batches and recurse
```

**Two paths:**

**Path A (Small documents):** Combined summaries ≤ 2,500 tokens
- Direct summarization (simple two-level hierarchy)
- One final LLM call

**Path B (Large documents):** Combined summaries > 2,500 tokens
- Recursive multi-level hierarchy
- Multiple rounds of summarization

### Step 4.3: Batch Processing (Recursive Case)

```python
avg_summary_tokens = token_count / len(summaries)
summaries_per_batch = max(1, int(max_input_tokens / avg_summary_tokens))

# Example: 15,400 tokens / 77 summaries = 200 tokens/summary
# 2,500 max / 200 avg = 12 summaries per batch
```

**What this calculates:**
- Average size of each summary
- How many summaries can fit in one batch
- Creates batches that won't exceed context window

### Step 4.4: Summarize Each Batch

```python
for i in range(0, len(summaries), summaries_per_batch):
    batch = summaries[i:i + summaries_per_batch]
    batch_text = " ".join(batch)
    batch_summary = summarize_text(batch_text, num_sentences=10)
    intermediate_summaries.append(batch_summary)
```

**Example with 77 summaries:**
- Batch 1: Summaries 0-11 → Intermediate summary 1
- Batch 2: Summaries 12-23 → Intermediate summary 2
- Batch 3: Summaries 24-35 → Intermediate summary 3
- ...
- Batch 7: Summaries 72-76 → Intermediate summary 7

**Result:** 77 summaries → 7 intermediate summaries

### Step 4.5: Recursive Call

```python
return create_recursive_summary(intermediate_summaries, tokenizer)
```

**What happens:**
- Function calls itself with the intermediate summaries
- Checks if 7 summaries fit in context window
- If yes: Final summarization
- If no: Another round of batching (unlikely with reasonable documents)

**Recursive tree for 77-chunk document:**
```
Level 0: 77 chunk summaries (15,400 tokens) - Too large!
         ↓
      [Batch into groups of 12]
         ↓
Level 1: 7 intermediate summaries (~1,400 tokens) - Still manageable
         ↓
      [Check: fits in context? Yes!]
         ↓
Level 2: 1 final summary (400 tokens)
```

**For extremely large documents (e.g., 500 chunks):**
```
Level 0: 500 chunk summaries (~100,000 tokens)
         ↓
      [Batch into groups of 12]
         ↓
Level 1: 42 intermediate summaries (~8,400 tokens) - Still too large!
         ↓
      [Batch into groups of 12 again]
         ↓
Level 2: 4 second-level summaries (~800 tokens) - Fits!
         ↓
      [Final summarization]
         ↓
Level 3: 1 final summary (400 tokens)
```

### Complete Hierarchical Structure

**This is recursive hierarchical summarization:**
```
Original Document (230,000 tokens - very large PDF)
         ↓
    [Chunking: 3000 tokens each]
         ↓
77 Chunks × 3000 tokens each
         ↓
    [Stage 3: Individual summarization]
         ↓
77 Chunk Summaries (200 tokens each = 15,400 tokens total)
         ↓
    [Stage 4.1: Token count check]
         ↓
    Token count: 15,400 > 2,500 (Too large!)
         ↓
    [Stage 4.2: Batch into groups of 12]
         ↓
Batch 1-7: Each ~2,400 tokens
         ↓
    [Stage 4.3: Summarize each batch]
         ↓
7 Intermediate Summaries (200 tokens each = 1,400 tokens total)
         ↓
    [Stage 4.4: Recursive call - token count check]
         ↓
    Token count: 1,400 ≤ 2,500 (Fits!)
         ↓
    [Stage 4.5: Final summarization]
         ↓
1 Final Summary (20 sentences, ~400 tokens)
```

**Benefits of this approach:**
1. **Handles arbitrary length:** Can summarize 1000-page documents
2. **Adaptive:** Automatically determines how many levels needed
3. **Preserves detail:** Each chunk gets full LLM attention
4. **Maintains coherence:** Multiple passes ensure consistency
5. **Efficient:** Only adds intermediate layers when necessary
6. **Safe:** Token counting prevents API errors

## Complete Example Walkthrough

Let's trace a 50-page research paper through the system:

### Input
- **File:** `research_paper.pdf` (50 pages)
- **Extracted text:** 150,000 characters
- **Tokenized length:** 37,500 tokens (using Llama tokenizer)

### Chunking
- **Chunk size:** 3,000 tokens
- **Overlap:** 100 tokens
- **Number of chunks:** 13 chunks
  - Chunk 1: tokens 0-2999
  - Chunk 2: tokens 2900-5899
  - Chunk 3: tokens 5800-8799
  - ...
  - Chunk 13: tokens 35700-37499

### Processing Each Chunk

**Chunk 1 (Introduction section):**
- Input: 3,000 tokens about paper motivation, background
- LLM prompt: "Provide a concise summary in 10 sentences..."
- Output: "This paper addresses the challenge of X in domain Y. Prior work has limitations including A, B, and C. The authors propose a novel approach using method Z..." (180 tokens)

**Chunk 2 (Related Work section):**
- Input: 3,000 tokens about existing research
- Output: "Previous approaches include techniques such as Q and R. Method Q achieves good results but has drawback S. The authors' approach differs by incorporating T..." (170 tokens)

**...continues for all 13 chunks...**

**Chunk 13 (Conclusion section):**
- Input: 1,799 tokens about conclusions and future work
- Output: "The paper demonstrates that method Z outperforms baselines by 15%. Limitations include scenarios U and V. Future work will explore extensions W and X..." (160 tokens)

### Final Summarization

**Combined summaries:**
- 13 summaries × ~170 tokens each = 2,210 tokens
- Still well under the 3,000 token limit!

**Final LLM call:**
- Input: Combined 2,210 tokens of all chunk summaries
- Prompt: "Provide a concise summary in 20 sentences..."
- Output: 20-sentence final summary (~400 tokens)

**Final summary example:**
```
This research paper presents a novel approach to problem X in the domain
of machine learning. The authors identify key limitations in existing methods,
particularly issues with scalability and generalization. Their proposed method
combines techniques from deep learning and classical optimization. The
approach introduces a new architecture that efficiently processes large-scale
data. Extensive experiments demonstrate improvements over state-of-the-art
baselines. The method achieves 95% accuracy on benchmark datasets, representing
a 15% improvement. Key innovations include the use of adaptive learning rates
and novel attention mechanisms. The paper includes thorough ablation studies
validating each component. Limitations are honestly discussed, including
computational requirements and specific failure cases. The authors provide
comprehensive implementation details and release code for reproducibility.
Results show strong performance across multiple domains and datasets. The
approach generalizes well to unseen data distributions. Theoretical analysis
provides insights into why the method works. The paper discusses connections
to related work in optimization and neural architectures. Future work directions
include exploring semi-supervised variants and reducing computational costs.
The authors suggest applications in robotics and natural language processing.
Overall, this work makes significant contributions to both theoretical
understanding and practical applications. The experimental validation is
rigorous and comprehensive. This research opens new avenues for future
investigation in the field.
```

**Compression ratio:** 150,000 characters → 2,400 characters = **62.5x compression**

## Key Technical Decisions

### 1. Why 3,000 Token Chunks?

- Most LLMs support 4,096-8,192 token context windows
- 3,000 tokens leaves room for:
  - Prompt overhead (~200 tokens)
  - LLM response (~800 tokens)
  - Safety margin
- Larger chunks = fewer API calls but risk truncation
- Smaller chunks = more API calls but better granularity

### 2. Why 100 Token Overlap?

- 100 tokens ≈ 75 words ≈ 2-3 sentences
- Provides enough context to maintain coherence
- Prevents loss of meaning at chunk boundaries
- Not so large as to create excessive redundancy

### 3. Why Temperature 0.0?

- **Deterministic output:** Same input → same output
- **Reproducibility:** Critical for scientific/business use
- **Consistency:** All chunks summarized with same "style"
- Higher temperatures would vary summaries between runs

### 4. Why Two-Stage Summarization?

- **Single-stage alternatives:**
  - Extractive summarization: Select key sentences (loses coherence)
  - Truncation: Only summarize first N tokens (loses content)
  - Recursive summarization: Multiple rounds of condensing (loses detail)

- **Two-stage benefits:**
  - First stage: Preserve detail from each section
  - Second stage: Ensure global coherence
  - Balance between information retention and compression

### 5. Why Local LLM (LM Studio)?

- **Privacy:** Documents never leave your machine
- **Cost:** No API fees for large documents
- **Control:** Use any open-source model
- **Customization:** Fine-tune models for your domain
- **Reliability:** No rate limits or service outages

## Performance Characteristics

### Time Complexity

For a document with N tokens:
- Extraction: O(pages) - linear in PDF pages
- Tokenization: O(N) - linear in text length
- Chunking: O(N) - linear in tokens
- Chunk summarization: O(chunks × LLM_time)
  - chunks = N / chunk_size
  - LLM_time ≈ 30-120 seconds per chunk (hardware dependent)
- Final summarization: O(1) - always one summary

**Example:** 50,000 token document
- 17 chunks × 60 seconds = ~17 minutes total

### Space Complexity

- Original text: ~150 KB (for 50-page PDF)
- Tokenized chunks: ~150 KB (same text, different representation)
- Chunk summaries: ~20 KB (compressed)
- Final summary: ~2 KB
- **Checkpoint file:** ~170 KB (includes all intermediate states)

### API Call Optimization

- **Current:** N chunks + 1 final = sequential processing
- **Future optimization:** Parallel chunk processing
  - Could reduce time from 17 minutes → ~2 minutes
  - Limited by LLM server throughput
  - Requires batch API support

## Limitations & Considerations

### 1. Information Loss

- Each summarization pass loses detail
- Two-stage approach loses more than single-stage
- **Mitigation:** Adjustable sentence counts, keep chunk summaries

### 2. Context Window Boundaries

- Chunks might split mid-paragraph or mid-sentence
- Overlap helps but doesn't eliminate the issue
- **Mitigation:** Could use semantic chunking (split at section boundaries)

### 3. LLM Quality Dependency

- Output quality depends entirely on the LLM
- Weaker models produce worse summaries
- **Mitigation:** Use state-of-the-art open-source models (30B+ parameters)

### 4. Domain Specificity

- Generic prompts might miss domain-specific nuances
- Technical jargon might be summarized incorrectly
- **Mitigation:** Fine-tune models on domain-specific data

### 5. Coherence Across Chunks

- Chunk summaries might be redundant or contradictory
- Final summarization tries to reconcile but imperfect
- **Mitigation:** Increase overlap, use chain-of-thought prompting

## Conclusion

This PDF summarizer demonstrates a practical application of:
- **Tokenization:** Accurate token counting for LLM input sizing
- **Chunking:** Breaking large documents into processable pieces
- **Hierarchical summarization:** Multi-stage compression strategy
- **Checkpoint systems:** Production-grade resilience
- **Local LLM deployment:** Privacy-preserving inference

The combination creates a robust, scalable solution for summarizing documents of arbitrary length while maintaining reasonable accuracy and full resumability.
