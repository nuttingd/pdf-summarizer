# news-summarizer

PDF Summarizer with LLM - A resilient, production-ready tool for summarizing PDF documents using local LLMs.

## Origin

This project is based on:
<https://2020machinelearning.medium.com/building-a-local-pdf-summarizer-with-llms-from-theory-to-implementation-b2222cdb402e>

## Features

- **Single PDF Mode**: Process individual PDFs with console or file output
- **Batch Mode**: Process multiple PDFs in a folder
- **Checkpoint System**: Saves progress after each chunk to prevent data loss
- **Resumable Processing**: Resume interrupted batch jobs from where they stopped
- **Progress Tracking**: Track overall batch progress with state files
- **CLI Interface**: Flexible command-line interface for different use cases
- **Error Handling**: Robust retry logic and error recovery

## Installation

```bash
pip install PyPDF2 requests tqdm torch transformers
```

## Usage

### Single PDF to Console (Default)

Process a single PDF and display the summary in the console:

```bash
python main.py document.pdf
```

### Single PDF to File

Process a single PDF and save the summary to a JSON file:

```bash
python main.py document.pdf --output summary.json
```

### Batch Mode

Process all PDFs in a folder:

```bash
python main.py --batch ./pdfs --output-dir ./summaries
```

### Resume Interrupted Batch

If batch processing is interrupted, resume from the last checkpoint:

```bash
python main.py --batch ./pdfs --output-dir ./summaries --resume
```

### Adjust Logging Level

```bash
python main.py document.pdf --log-level DEBUG
```

## Resilience Features

### 1. Checkpoint System

For each PDF being processed, the system saves checkpoints after every chunk is summarized. This means:
- If processing is interrupted, you don't lose all progress
- Checkpoints are saved in `.checkpoints/` directory
- Each checkpoint contains:
  - All chunk summaries processed so far
  - Current position in processing
  - Metadata about the PDF

### 2. Progress State Tracking

In batch mode, a `.progress_state.json` file tracks which PDFs have been:
- Completed successfully
- Failed to process
- Currently in progress

This allows the `--resume` flag to intelligently skip already-processed files.

### 3. Error Recovery

- API calls have retry logic with exponential backoff
- Failed chunks are logged but don't stop the entire process
- Individual PDF failures don't stop batch processing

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
  "summary": "...",
  "metadata": {
    "chunks": 5,
    "timestamp": "2025-10-19 14:30:00",
    "pdf_path": "/path/to/document.pdf"
  },
  "completed": true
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
    "base_model_name": "allenai/Llama-3.1-Tulu-3-8B",
    "max_tokens": 3000,
    "numsentences": 10,      # Sentences per chunk summary
    "numfinalsent": 20,      # Sentences in final summary
    "temperature": 0.0,
    "chunk_size": 3000,      # Tokens per chunk
    "max_retries": 3,
    "retry_delay": 5.0,
    "timeout": 1200,
    "api_call_delay": 10,
}
```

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
python main.py research_paper.pdf
```

### Example 2: Process and Save

```bash
python main.py research_paper.pdf -o paper_summary.json
```

### Example 3: Batch Process Research Papers

```bash
# Initial run
python main.py --batch ./research_papers --output-dir ./paper_summaries

# If interrupted, resume
python main.py --batch ./research_papers --output-dir ./paper_summaries --resume
```

### Example 4: Debug Mode

```bash
python main.py document.pdf --log-level DEBUG
```

## How Resumability Works

1. **Chunk-Level Checkpoints**: As each chunk is processed, progress is saved
2. **File-Level State**: In batch mode, completed files are tracked
3. **Resume Logic**:
   - With `--resume` flag, checks `.progress_state.json`
   - Skips files marked as "completed"
   - For "in_progress" files, checks checkpoint files
   - Resumes from last successfully processed chunk

## Error Handling

- **API Failures**: Automatic retry with exponential backoff (3 attempts)
- **PDF Extraction Errors**: Logged and skipped, other PDFs continue
- **Timeout Handling**: 20-minute timeout per API call
- **Missing Files**: Validated before processing
- **Checkpoint Corruption**: Gracefully handled, restarts from beginning if needed

## Exit Codes

- `0`: Success
- `1`: Failure (single file mode) or some files failed (batch mode)
