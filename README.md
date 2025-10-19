# news-summarizer

PDF Summarizer with LLM - A resilient, production-ready tool for summarizing PDF documents using local LLMs.

## Origin

This project is based on:
<https://2020machinelearning.medium.com/building-a-local-pdf-summarizer-with-llms-from-theory-to-implementation-b2222cdb402e>

## Documentation

- **[docs/architecture.md](docs/architecture.md)** - How it works: tokenization, chunking, recursive summarization
- **[docs/checkpoints.md](docs/checkpoints.md)** - Checkpoint system and resumption details
- **This README** - User guide, quick start, configuration

## Features

- **Single PDF Mode**: Process individual PDFs with console or file output
- **Batch Mode**: Process multiple PDFs in a folder
- **Checkpoint System**: Saves progress after each chunk to prevent data loss
- **Resumable Processing**: Resume interrupted batch jobs from where they stopped
- **Progress Tracking**: Track overall batch progress with state files
- **Recursive Summarization**: Handles documents of ANY size through adaptive multi-level hierarchy
- **CLI Interface**: Flexible command-line interface for different use cases
- **Error Handling**: Robust retry logic and error recovery

## Installation

### Using pipx (Recommended)

```bash
git clone https://github.com/nuttingd/news-summarizer.git
cd news-summarizer
pipx install .
```

### Using pip

```bash
git clone https://github.com/nuttingd/news-summarizer.git
cd news-summarizer
pip install .
```

Both methods install the `pdf-summarizer` command globally.

## Usage

### Single PDF to Console (Default)

Process a single PDF and display the summary in the console:

```bash
pdf-summarizer document.pdf
```

### Single PDF to File

Process a single PDF and save the summary to a JSON file:

```bash
pdf-summarizer document.pdf --output summary.json
```

### Batch Mode

Process all PDFs in a folder:

```bash
pdf-summarizer --batch ./pdfs --output-dir ./summaries
```

### Resume Interrupted Batch

If batch processing is interrupted, resume from the last checkpoint:

```bash
pdf-summarizer --batch ./pdfs --output-dir ./summaries --resume
```

### Adjust Logging Level

```bash
pdf-summarizer document.pdf --log-level DEBUG
```

## Resilience Features

### 1. Multi-Level Checkpoint System

The system uses a **progressive state-saving approach** that checkpoints work at multiple stages:

#### Stage 1: PDF Text Extraction
- Extracted text is saved to checkpoint immediately after extraction
- On resume: Skips re-extracting from PDF (saves time and avoids re-reading file)

#### Stage 2: Tokenization and Chunking
- After text is tokenized and split into chunks, all chunks are saved
- On resume: Skips re-tokenization (saves computation)

#### Stage 3: Per-Chunk Summarization
- **After each individual chunk is summarized**, progress is saved
- Checkpoint contains:
  - All chunk summaries completed so far
  - Current chunk index
  - Full extracted text (for reference)
  - All tokenized chunks (to avoid re-processing)
- On resume: Continues from the next unsummarized chunk

#### Stage 4: Final Summary
- Once all chunks are summarized, the final summary is generated and saved
- Marked as completed

**This means:** If processing stops at ANY point (power failure, API timeout, Ctrl+C), you can resume with `--resume` and pick up exactly where you left off without re-doing any completed work.

### 2. Progress State Tracking (Batch Mode)

In batch mode, a `.progress_state.json` file tracks which PDFs have been:
- Completed successfully
- Failed to process
- Currently in progress

This allows the `--resume` flag to intelligently skip already-processed files.

### 3. Recursive Summarization for Large Documents

The system automatically handles documents that produce too many chunk summaries to fit in the LLM's context window:

**Problem:** A 300-page PDF might create 77+ chunks, resulting in 15,400+ tokens of summaries - far exceeding typical 8K token context limits.

**Solution:** Adaptive recursive hierarchical summarization
1. **Token counting:** Accurately counts tokens in combined summaries
2. **Batching:** Groups summaries into batches that fit in context window
3. **Intermediate summarization:** Summarizes each batch
4. **Recursion:** Repeats until final summary fits
5. **Automatic:** No configuration needed - adapts to document size

**Example for 77-chunk document:**
```
77 chunk summaries (15,400 tokens) → Too large!
  ↓ Batch into 7 groups of ~11 summaries each
7 intermediate summaries (1,400 tokens) → Fits!
  ↓ Final summarization
1 final summary (400 tokens)
```

See [docs/architecture.md](docs/architecture.md) for detailed explanation.

### 4. Error Recovery

- API calls have retry logic with exponential backoff
- Failed chunks are logged but don't stop the entire process
- Individual PDF failures don't stop batch processing
- Token counting prevents 400 Bad Request errors from oversized inputs

## Output Structure

### Single PDF Mode (Console)

```
================================================================================
SUMMARY OF: document.pdf
================================================================================
[Summary text here...]
================================================================================

Metadata:
  - Chunks processed: 5
  - Timestamp: 2025-10-19 14:30:00
================================================================================
```

### Single PDF Mode (File)

JSON file with structure:
```json
{
  "summary": "Final summary text...",
  "chunk_summaries": [
    "Summary of chunk 1...",
    "Summary of chunk 2...",
    "Summary of chunk 3..."
  ],
  "metadata": {
    "chunks": 3,
    "timestamp": "2025-10-19 14:30:00",
    "pdf_path": "/path/to/document.pdf"
  },
  "completed": true
}
```

### Checkpoint Files

Checkpoint files (stored in `.checkpoints/`) contain the full state:
```json
{
  "pdf_path": "/path/to/document.pdf",
  "extracted_text": "Full extracted text...",
  "chunks": ["chunk 1 text...", "chunk 2 text...", "..."],
  "chunk_summaries": ["summary 1...", "summary 2..."],
  "last_chunk_index": 1,
  "total_chunks": 5,
  "completed": false,
  "last_update": "2025-10-19 14:25:30"
}
```

### Batch Mode

Each PDF gets a summary file: `{filename}_{model_name}_summary.json`

Progress tracking in `.progress_state.json`:
```json
{
  "document1.pdf": "completed",
  "document2.pdf": "in_progress",
  "document3.pdf": "failed"
}
```

## Configuration

Edit the `CONFIG` dictionary in `main.py` to customize:

```python
CONFIG = {
    "api_url": "http://localhost:1234/v1/chat/completions",
    "model_name": "qwen/qwen3-30b-a3b-2507",
    "base_model_name": "allenai/Llama-3.1-Tulu-3-8B",  # For tokenization
    "max_tokens": 3000,          # Max tokens in LLM response
    "max_input_tokens": 6000,    # Max input tokens for final summarization
    "numsentences": 10,          # Sentences per chunk summary
    "numfinalsent": 20,          # Sentences in final summary
    "temperature": 0.0,
    "chunk_size": 3000,          # Tokens per chunk
    "max_retries": 3,
    "retry_delay": 5.0,
    "timeout": 1200,
    "api_call_delay": 10,
}
```

### Configuring for Different Context Windows

**IMPORTANT:** LM Studio **dynamically allocates context** based on your request:
```
Total context needed = input_tokens + max_tokens (response reservation)
```

This tool now uses **adaptive max_tokens** sizing based on expected summary length, which is much more efficient than always reserving 3000 tokens.

**Setting max_input_tokens:**

The `max_input_tokens` setting controls batching for large documents. Set based on your model's context window:

| Model Context Window | Recommended max_input_tokens | Explanation |
|----------------------|------------------------------|-------------|
| 4K tokens (4096)     | 2000                         | Leaves ~2K for response + overhead |
| 8K tokens (8192)     | 5000                         | **Good default for most models** |
| 16K tokens (16384)   | 10000                        | Can batch ~30 summaries at once |
| 32K tokens (32768)   | 20000                        | Can batch ~60 summaries at once |
| 128K tokens (131072) | 80000                        | Can batch 240+ summaries at once |

**How adaptive max_tokens works:**
- 10-sentence summary: reserves ~300 tokens (not 3000!)
- 20-sentence summary: reserves ~600 tokens
- Leaves much more room for input text

**Example calculations:**

**8K context model with max_input_tokens=5000:**
- Can fit ~14 chunk summaries per batch (14 × 336 tokens = ~4,700)
- Plus ~300 tokens for response
- Total: ~5,000 tokens ✓ Fits in 8K context

**If you still get 400 Bad Request errors:**
1. Check what model is loaded in LM Studio and its actual context
2. Reduce `max_input_tokens` by 25-50%
3. Run with `--log-level DEBUG` to see exact token counts

## File Structure

```
.
├── main.py                          # Main application
├── pdfs/                            # Input PDFs (for batch mode)
├── summaries/                       # Output directory
│   ├── .checkpoints/                # Checkpoint files for resumability
│   │   └── document_checkpoint.json
│   ├── .progress_state.json         # Batch progress tracking
│   └── document_model_summary.json  # Final summaries
└── pdf_summarizer.log               # Application logs
```

## Examples

### Example 1: Quick Summary to Console

```bash
pdf-summarizer research_paper.pdf
```

### Example 2: Process and Save

```bash
pdf-summarizer research_paper.pdf -o paper_summary.json
```

### Example 3: Batch Process Research Papers

```bash
# Initial run
pdf-summarizer --batch ./research_papers --output-dir ./paper_summaries

# If interrupted, resume
pdf-summarizer --batch ./research_papers --output-dir ./paper_summaries --resume
```

### Example 4: Debug Mode

```bash
pdf-summarizer document.pdf --log-level DEBUG
```

## How Resumability Works

The system implements a **progressive checkpoint state machine** with the following stages:

### Single PDF Processing States

```
┌─────────────────────┐
│   Start / Resume    │
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│ Check for existing  │────► If completed: Return result
│    checkpoint       │
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│ Extract text from   │────► Save checkpoint with extracted_text
│      PDF file       │      (Skip if already in checkpoint)
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│ Tokenize & chunk    │────► Save checkpoint with chunks[]
│       text          │      (Skip if already in checkpoint)
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│ Process chunk N     │────► Save checkpoint after EACH chunk
│  (N = last_index+1) │      Updates: chunk_summaries[], last_chunk_index
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│ Generate final      │────► Mark completed: true
│     summary         │      Save final result
└─────────────────────┘
```

### Resume Logic

When `--resume` is used:

1. **Load checkpoint file** (`.checkpoints/{filename}_checkpoint.json`)
2. **Determine current state**:
   - If `completed: true` → Return existing result (no work needed)
   - If `extracted_text` exists → Skip PDF extraction
   - If `chunks` array exists → Skip tokenization
   - If `chunk_summaries` exists → Resume from `last_chunk_index + 1`
3. **Continue from next stage** without repeating completed work

### Batch Mode Additional Tracking

- `.progress_state.json` tracks file-level status (completed/in_progress/failed)
- Each file still uses individual checkpoints for within-file resumption
- `--resume` skips "completed" files entirely

## Error Handling

- **API Failures**: Automatic retry with exponential backoff (3 attempts)
- **PDF Extraction Errors**: Logged and skipped, other PDFs continue
- **Timeout Handling**: 20-minute timeout per API call
- **Missing Files**: Validated before processing
- **Checkpoint Corruption**: Gracefully handled, restarts from beginning if needed

## Exit Codes

- `0`: Success
- `1`: Failure (single file mode) or some files failed (batch mode)
