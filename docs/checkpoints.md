# Checkpoint System & Resumption

## How Checkpoints Work

The system saves progress at **four stages** during processing. If interrupted, it resumes from the last completed stage without redoing work.

## Checkpoint Stages

### Stage 1: PDF Extraction
```json
{
  "pdf_path": "/path/to/doc.pdf",
  "extracted_text": "Full text...",
  "extraction_timestamp": "2025-10-19 14:00:00",
  "completed": false
}
```
**On resume:** Skip PDF extraction if text exists.

### Stage 2: Tokenization
```json
{
  "extracted_text": "...",
  "chunks": ["chunk 1...", "chunk 2...", "..."],
  "total_chunks": 77,
  "chunking_timestamp": "2025-10-19 14:01:00"
}
```
**On resume:** Skip tokenization if chunks exist.

### Stage 3: Chunk Summaries (saved after EACH chunk)
```json
{
  "chunks": ["chunk 1...", "..."],
  "chunk_summaries": ["summary 1...", "summary 2..."],
  "last_chunk_index": 45,
  "total_chunks": 77,
  "completed": false,
  "last_update": "2025-10-19 14:15:30"
}
```
**On resume:** Continue from `last_chunk_index + 1`.

### Stage 4: Final Summary
```json
{
  "summary": "Final summary...",
  "chunk_summaries": ["summary 1...", "..."],
  "metadata": {...},
  "completed": true
}
```
**On resume:** Return immediately if `completed: true`.

## Resume Flow

```
Start with --resume
  ↓
Load .checkpoints/document_checkpoint.json
  ↓
Check completed? → Yes → Return result (0 work)
  ↓ No
Check extracted_text? → Yes → Skip to Stage 2
  ↓ No
[Extract PDF text] → Save checkpoint
  ↓
Check chunks? → Yes → Skip to Stage 3
  ↓ No
[Tokenize & chunk] → Save checkpoint
  ↓
Check chunk_summaries? → Yes → Resume from last_chunk_index + 1
  ↓ No (start from chunk 0)
[Process each chunk, save after each] → Save checkpoint repeatedly
  ↓
[Generate final summary] → Mark completed, save final checkpoint
```

## Example Scenarios

### Interrupted at Chunk 45/77

**What happens:**
1. Process chunks 0-45 ✓ (saved)
2. **Interruption** (power loss, Ctrl+C, API timeout)
3. Restart with `--resume`
4. Load checkpoint: `last_chunk_index: 44`
5. Skip PDF extraction (text in checkpoint)
6. Skip tokenization (chunks in checkpoint)
7. Resume from chunk 45
8. Complete remaining 32 chunks

**Time saved:** ~45 minutes (avoided re-processing 45 chunks)

### Batch Mode with 10 PDFs

**Progress state** (`.progress_state.json`):
```json
{
  "doc1.pdf": "completed",
  "doc2.pdf": "completed",
  "doc3.pdf": "in_progress",
  "doc4.pdf": "pending",
  ...
}
```

**On `--resume`:**
- Skip doc1.pdf, doc2.pdf (already completed)
- Check doc3.pdf checkpoint, resume from last chunk
- Process doc4-10 normally

## Checkpoint Storage

**Location:** `.checkpoints/` directory (auto-created)

**File naming:** `{filename}_checkpoint.json`

**Size:** ~1MB per 100-page PDF
- Includes full extracted text
- All tokenized chunks
- All summaries

**Why store everything?**
- Enables resumption at ANY stage
- Allows re-processing with different final summary settings
- Useful for debugging
- Storage is cheap, recomputation is expensive

## Cleaning Up

After successful processing, you can delete checkpoints:

```bash
# Remove all checkpoints
rm -rf .checkpoints/

# Remove only completed checkpoints
find .checkpoints -name "*.json" -exec bash -c \
  'jq -e ".completed == true" "$0" && rm "$0"' {} \;
```

The tool doesn't auto-delete to allow:
- Manual inspection
- Re-running with different parameters
- Archival of intermediate results

## Implementation

**Key functions** (main.py):
- `save_checkpoint(file, data)` - line 138
- `load_checkpoint(file)` - line 149
- `process_pdf_file(..., resume=True)` - line 160

Each stage checks for existing checkpoint data before proceeding.
