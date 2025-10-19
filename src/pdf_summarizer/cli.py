import os
import json
import time
import logging
import argparse
import sys
from typing import Optional, List, Dict
import PyPDF2
import requests
from tqdm import tqdm
import re

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.FileHandler("pdf_summarizer.log"), logging.StreamHandler()],
)

# Configuration dictionary with environment variable support
CONFIG = {
    "api_url": os.getenv("PDF_SUMMARIZER_API_URL", "http://localhost:1234/v1/chat/completions"),
    "model_name": os.getenv("PDF_SUMMARIZER_MODEL_NAME", "qwen/qwen3-30b-a3b-2507"),
    "base_model_name": os.getenv("PDF_SUMMARIZER_BASE_MODEL", "allenai/Llama-3.1-Tulu-3-8B"),
    "max_tokens": int(os.getenv("PDF_SUMMARIZER_MAX_TOKENS", "3000")),
    "max_input_tokens": int(os.getenv("PDF_SUMMARIZER_MAX_INPUT_TOKENS", "5000")),
    "numsentences": int(os.getenv("PDF_SUMMARIZER_CHUNK_SENTENCES", "10")),
    "numfinalsent": int(os.getenv("PDF_SUMMARIZER_FINAL_SENTENCES", "20")),
    "temperature": float(os.getenv("PDF_SUMMARIZER_TEMPERATURE", "0.0")),
    "chunk_size": int(os.getenv("PDF_SUMMARIZER_CHUNK_SIZE", "3000")),
    "max_retries": int(os.getenv("PDF_SUMMARIZER_MAX_RETRIES", "3")),
    "retry_delay": float(os.getenv("PDF_SUMMARIZER_RETRY_DELAY", "5.0")),
    "timeout": int(os.getenv("PDF_SUMMARIZER_TIMEOUT", "1200")),
    "api_call_delay": int(os.getenv("PDF_SUMMARIZER_API_DELAY", "10")),
}


def get_safe_model_name(model_name: str) -> str:
    """Extracts the last part of the model name after the last '/' or '@'."""
    return model_name.split("/")[-1]


def extract_text_from_pdf(pdf_path: str) -> Optional[str]:
    """Extract text from a PDF file with error handling."""
    try:
        with open(pdf_path, "rb") as pdf_file:
            pdf_reader = PyPDF2.PdfReader(pdf_file)
            text = ""
            for page in tqdm(
                range(len(pdf_reader.pages)),
                desc="Extracting PDF text",
                file=sys.stderr,
            ):
                text += pdf_reader.pages[page].extract_text()
            return text
    except FileNotFoundError:
        logging.error(f"PDF file not found: {pdf_path}")
        return None
    except Exception as e:
        logging.error(f"Error extracting text from PDF {pdf_path}: {str(e)}")
        return None


def split_text_into_chunks(
    text: str,
    tokenizer,  # AutoTokenizer - type hint removed to avoid early import
    chunk_size: int = CONFIG["chunk_size"],
    overlap: int = 100,
) -> List[str]:
    """Split text into overlapping chunks."""
    tokens = tokenizer.encode(text)
    chunks = []
    start_index = 0

    while start_index < len(tokens):
        end_index = start_index + chunk_size
        current_chunk = tokens[start_index:end_index]
        chunks.append(tokenizer.decode(current_chunk))
        start_index += chunk_size - overlap  # Move forward with overlap

    logging.info(
        f"Split text into {len(chunks)} chunks, average chunk size: {sum(len(chunk) for chunk in chunks) / len(chunks) if chunks else 0:.2f} characters"
    )
    return chunks


def generate_summary_with_lmstudio(
    prompt: str, max_tokens: Optional[int] = None
) -> Optional[str]:
    """Generate summary with retry logic and improved error reporting."""
    headers = {"Content-Type": "application/json"}

    # Use provided max_tokens or default from config
    if max_tokens is None:
        max_tokens = CONFIG["max_tokens"]

    # Log the request details for debugging context issues
    logging.debug(
        f"API request: max_tokens={max_tokens}, prompt_length={len(prompt)} chars"
    )

    for attempt in range(CONFIG["max_retries"]):
        try:
            data = {
                "model": CONFIG["model_name"],
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "temperature": CONFIG["temperature"],
            }

            response = requests.post(
                CONFIG["api_url"], headers=headers, json=data, timeout=CONFIG["timeout"]
            )
            response.raise_for_status()
            return response.json()["choices"][0]["message"]["content"]
        except requests.exceptions.HTTPError as e:
            if e.response.status_code == 400:
                # 400 errors are likely context length issues - don't retry
                logging.error(
                    "API returned 400 Bad Request - likely context length exceeded"
                )
                logging.error(
                    f"Check that max_input_tokens ({CONFIG['max_input_tokens']}) matches your model's context window"
                )
                logging.error(
                    "Current model in LM Studio may have a smaller context than expected"
                )
                return None
            else:
                logging.error(f"API call failed on attempt {attempt + 1}: {e}")
                delay = CONFIG["retry_delay"] * (2**attempt)
                time.sleep(delay)
        except requests.exceptions.RequestException as e:
            logging.error(f"API call failed on attempt {attempt + 1}: {e}")
            delay = CONFIG["retry_delay"] * (2**attempt)  # Exponential backoff
            time.sleep(delay)

    return None


def summarize_text(
    text: str, num_sentences: int = 10, max_tokens: Optional[int] = None
) -> Optional[str]:
    """Generate a summary of the text."""
    text = re.sub(r"\[[0-9]+\]", "", text)  # Remove citation markers
    text = re.sub(r"\d{4}", "", text)  # Remove years
    prompt = f"Provide a concise summary of the following text in {num_sentences} sentences. Focus on the main points and avoid repetition:\n\n{text}"

    # Use provided max_tokens or calculate based on expected summary length
    # Rule of thumb: num_sentences * ~20 tokens per sentence = expected length
    # Add 50% buffer for safety
    if max_tokens is None:
        max_tokens = int(num_sentences * 20 * 1.5)

    return generate_summary_with_lmstudio(prompt, max_tokens=max_tokens)


def create_recursive_summary(
    summaries: List[str], tokenizer  # AutoTokenizer - type hint removed to avoid early import
) -> Optional[str]:
    """
    Create a final summary from chunk summaries using recursive hierarchical approach.

    If all summaries fit in the context window, summarize directly.
    Otherwise, group summaries into batches, summarize each batch, then recursively
    summarize those summaries.
    """
    # Combine all summaries
    combined_text = " ".join(summaries)

    # Check token count
    try:
        combined_tokens = tokenizer.encode(combined_text)
        token_count = len(combined_tokens)
        logging.info(f"Combined summaries token count: {token_count}")
    except Exception as e:
        logging.warning(
            f"Could not count tokens, proceeding with direct summarization: {e}"
        )
        # Fallback to direct summarization
        return summarize_text(combined_text, num_sentences=CONFIG["numfinalsent"])

    # Maximum safe token count for input
    # IMPORTANT: LM Studio dynamically allocates context based on:
    #   - Input tokens (your text)
    #   - max_tokens parameter (reserved for response)
    # Total needed: input_tokens + max_tokens <= model's context window
    #
    # For final summarization, we use adaptive max_tokens based on expected output size
    # This is more efficient than reserving the full CONFIG["max_tokens"]
    max_input_tokens = CONFIG.get("max_input_tokens", 3000)

    # If combined summaries fit in context window, summarize directly
    if token_count <= max_input_tokens:
        logging.info(
            f"All summaries fit in context window ({token_count} <= {max_input_tokens}), creating final summary directly"
        )
        return summarize_text(combined_text, num_sentences=CONFIG["numfinalsent"])

    # Otherwise, use recursive hierarchical summarization
    logging.info(
        f"Combined summaries too large ({token_count} > {max_input_tokens}), using recursive summarization"
    )

    # Calculate how many summaries we can process at once
    # Estimate: each summary is roughly token_count / len(summaries) tokens
    avg_summary_tokens = token_count / len(summaries)

    # Use a more conservative limit to account for:
    # - Prompt template overhead (~200 tokens: "Provide a concise summary...")
    # - Variation in summary sizes (some may be longer than average)
    # - Safety margin for model overhead
    # Use 50% of max_input_tokens for actual summary text (very conservative)
    safe_batch_tokens = int(max_input_tokens * 0.5)
    summaries_per_batch = max(1, int(safe_batch_tokens / avg_summary_tokens))

    logging.info(f"Average summary size: {avg_summary_tokens:.0f} tokens")
    logging.info(
        f"Safe batch limit: {safe_batch_tokens} tokens ({summaries_per_batch} summaries per batch)"
    )
    logging.info(
        f"Processing {len(summaries)} summaries in batches of {summaries_per_batch}"
    )

    # Group summaries into batches
    intermediate_summaries = []
    for i in range(0, len(summaries), summaries_per_batch):
        batch = summaries[i : i + summaries_per_batch]
        batch_text = " ".join(batch)

        # Log batch details for debugging
        batch_num = i // summaries_per_batch + 1
        total_batches = (
            len(summaries) + summaries_per_batch - 1
        ) // summaries_per_batch
        try:
            batch_tokens = len(tokenizer.encode(batch_text))
            logging.info(
                f"Summarizing batch {batch_num}/{total_batches} ({len(batch)} summaries, {batch_tokens} tokens)"
            )
        except Exception:
            logging.info(
                f"Summarizing batch {batch_num}/{total_batches} ({len(batch)} summaries)"
            )

        # Summarize this batch
        batch_summary = summarize_text(batch_text, num_sentences=CONFIG["numsentences"])

        if batch_summary:
            intermediate_summaries.append(batch_summary)
        else:
            logging.warning(f"Failed to summarize batch {batch_num}")

    if not intermediate_summaries:
        logging.error("Failed to create any intermediate summaries")
        return None

    # Recursively summarize the intermediate summaries
    logging.info(
        f"Created {len(intermediate_summaries)} intermediate summaries, recursing..."
    )
    return create_recursive_summary(intermediate_summaries, tokenizer)


def load_progress_state(state_file: str) -> Dict:
    """Load progress state from file."""
    if os.path.exists(state_file):
        try:
            with open(state_file, "r") as f:
                return json.load(f)
        except Exception as e:
            logging.error(f"Failed to load progress state: {e}")
    return {}


def save_progress_state(state_file: str, state: Dict):
    """Save progress state to file."""
    try:
        with open(state_file, "w") as f:
            json.dump(state, f, indent=4)
    except Exception as e:
        logging.error(f"Failed to save progress state: {e}")


def save_checkpoint(checkpoint_file: str, data: Dict):
    """Save checkpoint data for a file being processed."""
    try:
        os.makedirs(os.path.dirname(checkpoint_file), exist_ok=True)
        with open(checkpoint_file, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4, ensure_ascii=False)
        logging.info(f"Checkpoint saved: {checkpoint_file}")
    except Exception as e:
        logging.error(f"Failed to save checkpoint: {e}")


def load_checkpoint(checkpoint_file: str) -> Optional[Dict]:
    """Load checkpoint data if it exists."""
    if os.path.exists(checkpoint_file):
        try:
            with open(checkpoint_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logging.error(f"Failed to load checkpoint: {e}")
    return None


def process_pdf_file(
    pdf_path: str, checkpoint_dir: Optional[str] = None, resume: bool = False
) -> Optional[Dict[str, any]]:
    """Process a single PDF file and return summary data with checkpoint support.

    This function supports fine-grained resumption:
    1. Saves extracted text to avoid re-extraction
    2. Saves tokenized chunks to avoid re-tokenization
    3. Saves each chunk summary as it completes
    4. Can resume from any point if interrupted
    """

    # Setup checkpoint file if directory provided
    checkpoint_file = None
    if checkpoint_dir:
        os.makedirs(checkpoint_dir, exist_ok=True)
        filename = os.path.basename(pdf_path)
        checkpoint_file = os.path.join(
            checkpoint_dir, f"{os.path.splitext(filename)[0]}_checkpoint.json"
        )

    # Initialize variables
    text = None
    chunks = None
    chunk_summaries = []
    last_chunk_index = -1
    tokenizer = None

    # Try to resume from checkpoint
    if resume and checkpoint_file:
        checkpoint_data = load_checkpoint(checkpoint_file)
        if checkpoint_data and checkpoint_data.get("completed"):
            logging.info(f"Skipping {pdf_path} - already completed")
            return checkpoint_data
        elif checkpoint_data:
            logging.info(f"Resuming from checkpoint: {checkpoint_file}")

            # Restore previously extracted text
            text = checkpoint_data.get("extracted_text")
            if text:
                logging.info(
                    "Restored extracted text from checkpoint (skipping PDF extraction)"
                )

            # Restore tokenized chunks
            chunks = checkpoint_data.get("chunks")
            if chunks:
                logging.info(
                    f"Restored {len(chunks)} chunks from checkpoint (skipping tokenization)"
                )

            # Restore chunk summaries
            chunk_summaries = checkpoint_data.get("chunk_summaries", [])
            last_chunk_index = checkpoint_data.get("last_chunk_index", -1)
            logging.info(
                f"Resuming from chunk {last_chunk_index + 1}/{checkpoint_data.get('total_chunks', '?')}"
            )

    # Extract text from PDF (skip if already extracted)
    if text is None:
        logging.info("Extracting text from PDF...")
        text = extract_text_from_pdf(pdf_path)
        if not text:
            return None

        # Save checkpoint with extracted text
        if checkpoint_file:
            checkpoint_data = {
                "pdf_path": pdf_path,
                "extracted_text": text,
                "extraction_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "completed": False,
            }
            save_checkpoint(checkpoint_file, checkpoint_data)
            logging.info("Saved extracted text to checkpoint")

    # Load tokenizer (lazy import to speed up --help)
    try:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(CONFIG["base_model_name"])
        tokenizer_class_name = type(tokenizer).__name__
        logging.info(f"Using tokenizer: {tokenizer_class_name}")
        logging.info(f"Tokenizer vocabulary size: {len(tokenizer)}")
    except Exception as e:
        logging.error(f"Failed to load tokenizer: {str(e)}")
        return None

    # Split into chunks (skip if already chunked)
    if chunks is None:
        logging.info("Tokenizing and chunking text...")
        chunks = split_text_into_chunks(text, tokenizer, CONFIG["chunk_size"])
        if not chunks:
            return None

        # Save checkpoint with chunks
        if checkpoint_file:
            checkpoint_data = load_checkpoint(checkpoint_file) or {}
            checkpoint_data.update(
                {
                    "chunks": chunks,
                    "total_chunks": len(chunks),
                    "chunking_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                }
            )
            save_checkpoint(checkpoint_file, checkpoint_data)
            logging.info(f"Saved {len(chunks)} chunks to checkpoint")

    # Process each chunk sequentially with checkpointing
    logging.info(f"Processing chunks {last_chunk_index + 1} to {len(chunks)}...")
    for i, chunk in enumerate(
        tqdm(
            chunks[last_chunk_index + 1 :],
            desc="Processing chunks",
            initial=last_chunk_index + 1,
            total=len(chunks),
            file=sys.stderr,
        )
    ):
        actual_index = last_chunk_index + 1 + i

        logging.info(f"Summarizing chunk {actual_index + 1}/{len(chunks)}")
        summary = summarize_text(chunk)

        if summary:
            chunk_summaries.append(summary)
            logging.info(f"Chunk {actual_index + 1} summary: {len(summary)} characters")

            # Save checkpoint after each chunk with full state
            if checkpoint_file:
                checkpoint_data = {
                    "pdf_path": pdf_path,
                    "extracted_text": text,  # Keep text for potential restart
                    "chunks": chunks,  # Keep chunks to avoid re-tokenization
                    "chunk_summaries": chunk_summaries,
                    "last_chunk_index": actual_index,
                    "total_chunks": len(chunks),
                    "completed": False,
                    "last_update": time.strftime("%Y-%m-%d %H:%M:%S"),
                }
                save_checkpoint(checkpoint_file, checkpoint_data)
        else:
            logging.warning(f"Failed to summarize chunk {actual_index + 1}")
            # Continue processing other chunks even if one fails

    if not chunk_summaries:
        logging.error("No chunk summaries were generated")
        return None

    # Create final summary from all chunk summaries using recursive approach
    logging.info("Creating final summary from all chunk summaries...")
    final_summary = create_recursive_summary(chunk_summaries, tokenizer)

    if not final_summary:
        logging.error("Failed to generate final summary")
        return None

    result = {
        "summary": final_summary,
        "chunk_summaries": chunk_summaries,  # Include individual summaries
        "metadata": {
            "chunks": len(chunks),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "pdf_path": pdf_path,
        },
        "completed": True,
    }

    # Save final checkpoint
    if checkpoint_file:
        final_checkpoint = {
            **result,
            "chunks": chunks,  # Keep for reference
            "extracted_text": text,  # Keep for reference
            "last_chunk_index": len(chunks) - 1,
            "total_chunks": len(chunks),
        }
        save_checkpoint(checkpoint_file, final_checkpoint)
        logging.info("Saved final checkpoint")

    return result


def process_single_pdf(
    pdf_path: str, output_mode: str = "console", resume: bool = False
) -> Optional[Dict]:
    """Process a single PDF and output to console or file."""
    if not os.path.exists(pdf_path):
        logging.error(f"PDF file not found: {pdf_path}")
        return None

    logging.info(f"Processing PDF: {pdf_path}")

    # Always use checkpoints for single file mode to enable resumption
    checkpoint_dir = "./.checkpoints"
    result = process_pdf_file(pdf_path, checkpoint_dir=checkpoint_dir, resume=resume)

    if result:
        if output_mode == "console":
            # Output metadata to stderr
            print("\n" + "=" * 80, file=sys.stderr)
            print(f"SUMMARY OF: {pdf_path}", file=sys.stderr)
            print("=" * 80, file=sys.stderr)
            print("Metadata:", file=sys.stderr)
            print(
                f"  - Chunks processed: {result['metadata'].get('chunks', 'N/A')}",
                file=sys.stderr,
            )
            print(
                f"  - Timestamp: {result['metadata'].get('timestamp', 'N/A')}",
                file=sys.stderr,
            )

            # Show chunk summaries if available
            chunk_summaries = result.get("chunk_summaries", [])
            if chunk_summaries:
                print(
                    f"  - Chunk summaries: {len(chunk_summaries)}", file=sys.stderr
                )
            print("=" * 80, file=sys.stderr)
            print("", file=sys.stderr)  # Empty line

            # Output ONLY the summary to stdout
            print(result.get("summary", "No summary generated"))
        return result
    else:
        logging.error(f"Failed to process {pdf_path}")
        return None


def process_batch_pdfs(
    pdf_folder: str, output_folder: str, resume: bool = False
) -> Dict[str, str]:
    """Process multiple PDFs with progress tracking and resumability."""

    # Create output and checkpoint directories
    os.makedirs(output_folder, exist_ok=True)
    checkpoint_dir = os.path.join(output_folder, ".checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)

    # Load or create progress state
    state_file = os.path.join(output_folder, ".progress_state.json")
    progress_state = load_progress_state(state_file) if resume else {}

    # Get list of PDF files
    if not os.path.exists(pdf_folder):
        logging.error(f"PDF folder not found: {pdf_folder}")
        return {}

    pdf_files = [f for f in os.listdir(pdf_folder) if f.lower().endswith(".pdf")]
    logging.info(f"Found {len(pdf_files)} PDF files in {pdf_folder}")

    results = {}
    for filename in tqdm(pdf_files, desc="Processing PDF files", file=sys.stderr):
        pdf_path = os.path.join(pdf_folder, filename)

        # Skip if already completed
        if resume and progress_state.get(filename) == "completed":
            logging.info(f"Skipping {filename} - already completed")
            results[filename] = "skipped"
            continue

        # Mark as in progress
        progress_state[filename] = "in_progress"
        save_progress_state(state_file, progress_state)

        # Process the PDF
        result = process_pdf_file(
            pdf_path, checkpoint_dir=checkpoint_dir, resume=resume
        )

        if result:
            # Save summary
            safe_model_name = get_safe_model_name(CONFIG["model_name"])
            summary_filename = (
                f"{os.path.splitext(filename)[0]}_{safe_model_name}_summary.json"
            )
            summary_path = os.path.join(output_folder, summary_filename)

            try:
                with open(summary_path, "w", encoding="utf-8") as summary_file:
                    json.dump(result, summary_file, indent=4, ensure_ascii=False)
                logging.info(f"Summary saved: {summary_path}")

                # Mark as completed
                progress_state[filename] = "completed"
                save_progress_state(state_file, progress_state)
                results[filename] = "success"
            except Exception as e:
                logging.error(f"Failed to save summary for {filename}: {e}")
                progress_state[filename] = "failed"
                save_progress_state(state_file, progress_state)
                results[filename] = "failed"
        else:
            logging.error(f"Failed to process {filename}")
            progress_state[filename] = "failed"
            save_progress_state(state_file, progress_state)
            results[filename] = "failed"

    return results


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="PDF Summarizer with LLM - Process single or multiple PDF files",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process single PDF and output to console
  pdf-summarizer document.pdf

  # Resume interrupted single PDF processing
  pdf-summarizer document.pdf --resume

  # Process single PDF with custom output
  pdf-summarizer document.pdf --output summary.json

  # Process all PDFs in a folder (batch mode)
  pdf-summarizer --batch ./pdfs --output-dir ./summaries

  # Resume interrupted batch processing
  pdf-summarizer --batch ./pdfs --output-dir ./summaries --resume
        """,
    )

    parser.add_argument(
        "pdf_file",
        nargs="?",
        help="Path to single PDF file to process (outputs to console by default)",
    )

    parser.add_argument(
        "--batch",
        metavar="FOLDER",
        help="Process all PDFs in the specified folder (batch mode)",
    )

    parser.add_argument(
        "--output",
        "-o",
        metavar="FILE",
        help="Output file for single PDF summary (JSON format)",
    )

    parser.add_argument(
        "--output-dir",
        metavar="DIR",
        default="./summaries",
        help="Output directory for batch mode summaries (default: ./summaries)",
    )

    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume processing from last checkpoint (works for both single and batch mode)",
    )

    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Set logging level (default: INFO)",
    )

    return parser.parse_args()


def main():
    """Main execution function with CLI argument support."""
    args = parse_arguments()

    # Configure logging level
    logging.getLogger().setLevel(getattr(logging, args.log_level))

    # Validate arguments
    if not args.pdf_file and not args.batch:
        print(
            "Error: Either provide a PDF file or use --batch with a folder",
            file=sys.stderr,
        )
        print("Run with --help for usage information", file=sys.stderr)
        sys.exit(1)

    if args.pdf_file and args.batch:
        print("Error: Cannot use both single file and batch mode", file=sys.stderr)
        sys.exit(1)

    # Single file mode
    if args.pdf_file:
        output_mode = "file" if args.output else "console"
        result = process_single_pdf(
            args.pdf_file, output_mode=output_mode, resume=args.resume
        )

        if result and args.output:
            try:
                with open(args.output, "w", encoding="utf-8") as f:
                    json.dump(result, f, indent=4, ensure_ascii=False)
                logging.info(f"Summary saved to: {args.output}")
            except Exception as e:
                logging.error(f"Failed to save output: {e}")
                sys.exit(1)

        sys.exit(0 if result else 1)

    # Batch mode
    if args.batch:
        results = process_batch_pdfs(
            pdf_folder=args.batch, output_folder=args.output_dir, resume=args.resume
        )

        # Print summary to stderr
        total = len(results)
        success = sum(1 for status in results.values() if status == "success")
        skipped = sum(1 for status in results.values() if status == "skipped")
        failed = sum(1 for status in results.values() if status == "failed")

        print("\n" + "=" * 80, file=sys.stderr)
        print("BATCH PROCESSING SUMMARY", file=sys.stderr)
        print("=" * 80, file=sys.stderr)
        print(f"Total files: {total}", file=sys.stderr)
        print(f"Successful: {success}", file=sys.stderr)
        print(f"Skipped: {skipped}", file=sys.stderr)
        print(f"Failed: {failed}", file=sys.stderr)
        print("=" * 80 + "\n", file=sys.stderr)

        sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
