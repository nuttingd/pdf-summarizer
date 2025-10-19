# Checkpoint Flow and Resumption Strategy

## Overview

This document details how the PDF summarizer implements resilient, resumable processing through a multi-stage checkpoint system.

## State Machine Architecture

The system uses a **progressive state-saving approach** where work is saved incrementally at each stage. This ensures that if processing is interrupted at ANY point, it can resume without redoing completed work.

## Checkpoint Stages

### Stage 1: PDF Text Extraction
**What happens:**
- PDF is read and text is extracted from all pages
- This is the most time-consuming I/O operation

**Checkpoint saved:**
```json
{
  "pdf_path": "/path/to/doc.pdf",
  "extracted_text": "Full text content...",
  "extraction_timestamp": "2025-10-19 14:00:00",
  "completed": false
}
```

**On resume:** If `extracted_text` exists in checkpoint, skip PDF reading entirely.

---

### Stage 2: Tokenization and Chunking
**What happens:**
- Text is tokenized using the specified tokenizer
- Tokenized text is split into overlapping chunks (default: 3000 tokens)
- Chunks are decoded back to text

**Checkpoint updated:**
```json
{
  "pdf_path": "/path/to/doc.pdf",
  "extracted_text": "Full text content...",
  "chunks": [
    "chunk 1 text...",
    "chunk 2 text...",
    "chunk 3 text...",
    "..."
  ],
  "total_chunks": 5,
  "chunking_timestamp": "2025-10-19 14:01:00",
  "completed": false
}
```

**On resume:** If `chunks` array exists, skip tokenization entirely.

---

### Stage 3: Per-Chunk Summarization
**What happens:**
- Each chunk is sent to the LLM for summarization
- **After EACH chunk completes**, checkpoint is updated
- Progress bar shows current position

**Checkpoint updated (after each chunk):**
```json
{
  "pdf_path": "/path/to/doc.pdf",
  "extracted_text": "Full text content...",
  "chunks": ["chunk 1...", "chunk 2...", "chunk 3...", "chunk 4...", "chunk 5..."],
  "chunk_summaries": [
    "Summary of chunk 1...",
    "Summary of chunk 2..."
  ],
  "last_chunk_index": 1,
  "total_chunks": 5,
  "completed": false,
  "last_update": "2025-10-19 14:05:30"
}
```

**On resume:**
- Restore `chunk_summaries` array
- Resume from `last_chunk_index + 1`
- Only process remaining chunks (3, 4, 5 in this example)

---

### Stage 4: Final Summary Generation
**What happens:**
- All chunk summaries are combined
- A final summary is generated from the combined text
- Result is marked as completed

**Final checkpoint:**
```json
{
  "pdf_path": "/path/to/doc.pdf",
  "summary": "Final summary of entire document...",
  "chunk_summaries": [
    "Summary of chunk 1...",
    "Summary of chunk 2...",
    "Summary of chunk 3...",
    "Summary of chunk 4...",
    "Summary of chunk 5..."
  ],
  "chunks": ["chunk 1...", "chunk 2...", "chunk 3...", "chunk 4...", "chunk 5..."],
  "extracted_text": "Full text content...",
  "metadata": {
    "chunks": 5,
    "timestamp": "2025-10-19 14:10:00",
    "pdf_path": "/path/to/doc.pdf"
  },
  "last_chunk_index": 4,
  "total_chunks": 5,
  "completed": true
}
```

**On resume:** If `completed: true`, immediately return existing result without any processing.

---

## Resume Flow Diagram

```
Start Program with --resume flag
         │
         ▼
┌────────────────────────────┐
│ Load checkpoint file       │
│ .checkpoints/doc_checkpoint│
└────────┬───────────────────┘
         │
         ▼
    ┌────────┐
    │completed│───Yes──► Return existing result ──► Exit
    │= true? │
    └────┬───┘
         │No
         ▼
    ┌────────────┐
    │extracted_  │───Yes──► Skip to Stage 2
    │text exists?│
    └────┬───────┘
         │No
         ▼
    [Stage 1: Extract PDF text]
         │
         ▼
    ┌────────────┐
    │chunks array│───Yes──► Skip to Stage 3
    │  exists?   │
    └────┬───────┘
         │No
         ▼
    [Stage 2: Tokenize & chunk]
         │
         ▼
    ┌────────────┐
    │chunk_      │───Yes──► Resume from last_chunk_index + 1
    │summaries   │
    │exist?      │
    └────┬───────┘
         │No (start from chunk 0)
         ▼
    [Stage 3: Process chunks]
         │
         ▼
    [Stage 4: Final summary]
         │
         ▼
    Mark completed & save
```

## Implementation in Code

### Key Functions

**`save_checkpoint(checkpoint_file, data)`** (main.py:138-146)
- Saves checkpoint data to JSON file
- Called after each stage completes
- Atomic write to prevent corruption

**`load_checkpoint(checkpoint_file)`** (main.py:149-157)
- Loads checkpoint data from JSON file
- Returns None if file doesn't exist or is corrupted
- Called at start of `process_pdf_file()` when `resume=True`

**`process_pdf_file(pdf_path, checkpoint_dir, resume)`** (main.py:160-331)
- Main processing function with checkpoint logic
- Implements the state machine described above
- Conditionally skips stages based on checkpoint contents

## Benefits of This Approach

1. **No Work Lost**: If interrupted after completing chunk 50 of 100, resume continues from chunk 51
2. **Fast Resume**: Skips expensive operations (PDF extraction, tokenization) if already done
3. **Transparent**: Checkpoint files are human-readable JSON for debugging
4. **Flexible**: Works for both single-file and batch processing
5. **Disk Efficient**: Only one checkpoint file per PDF (not per-chunk files)

## Example Scenarios

### Scenario 1: Interruption During Chunk Processing
```
1. Start processing large-document.pdf (100 chunks)
2. Complete chunks 0-45 (checkpoint saved after each)
3. [INTERRUPTION: Power failure, API timeout, Ctrl+C]
4. Restart with: python main.py large-document.pdf --resume
5. System loads checkpoint, finds last_chunk_index=44
6. Skips PDF extraction (text in checkpoint)
7. Skips tokenization (chunks in checkpoint)
8. Resumes from chunk 45
9. Completes remaining 55 chunks
```

### Scenario 2: Completed File in Batch
```
1. Batch process 10 PDFs
2. Complete PDFs 0-5 fully
3. [INTERRUPTION]
4. Restart with: python main.py --batch ./pdfs --resume
5. .progress_state.json shows PDFs 0-5 as "completed"
6. Skips PDFs 0-5 entirely
7. Continues with PDF 6
8. If PDF 6 has checkpoint, resumes from last chunk
```

## Storage Considerations

Checkpoint files can be large because they store:
- Full extracted text
- All chunks (tokenized text)
- All chunk summaries

For a 100-page PDF:
- Extracted text: ~500KB
- Chunks (5-10): ~500KB
- Chunk summaries (5-10): ~50KB
- **Total checkpoint size: ~1MB**

This is acceptable because:
- Checkpoints are temporary (can be deleted after completion)
- Storage cost is minimal compared to re-computation cost
- Enables true resumability

## Cleaning Up Checkpoints

After successful completion, you can optionally delete checkpoint files:

```bash
# Keep only final summaries, remove checkpoints
rm -rf .checkpoints/

# Or remove checkpoints for completed files only
find .checkpoints -name "*_checkpoint.json" -exec bash -c 'jq -e ".completed == true" "$0" && rm "$0"' {} \;
```

The program does not auto-delete checkpoints to allow for:
- Manual inspection/debugging
- Re-running with different final summary parameters
- Archival of intermediate results
