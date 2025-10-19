import os
import json
import time
import logging
import argparse
import sys
from typing import Optional, List, Dict
from pathlib import Path
import PyPDF2
import requests
from tqdm import tqdm
import re
import torch
from transformers import AutoTokenizer

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.FileHandler("pdf_summarizer.log"), logging.StreamHandler()],
)

# Configuration dictionary
CONFIG = {
    "api_url": "http://localhost:1234/v1/chat/completions",
    "model_name": "qwen/qwen3-30b-a3b-2507",  # Example model name
    "base_model_name": "allenai/Llama-3.1-Tulu-3-8B",  # Base model for tokenization
    "max_tokens": 3000,  # Maximum tokens allowed by the API
    "numsentences": 10,
    "numfinalsent": 20,
    "temperature": 0.0,
    "chunk_size": 3000,  # Chunk size in tokens (1 token ≈ 4 characters)
    "max_retries": 3,  # Maximum retries for API calls
    "retry_delay": 5.0,  # Delay between retries (seconds)
    "timeout": 1200,  # Increased timeout to 1200 seconds (20 minutes)
    "api_call_delay": 10,  # Delay between API calls to avoid overloading the API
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
            for page in tqdm(range(len(pdf_reader.pages)), desc="Extracting PDF text"):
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
    tokenizer: AutoTokenizer,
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


def generate_summary_with_lmstudio(prompt: str) -> Optional[str]:
    """Generate summary with retry logic and improved error reporting."""
    headers = {"Content-Type": "application/json"}
    for attempt in range(CONFIG["max_retries"]):
        try:
            data = {
                "model": CONFIG["model_name"],
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": CONFIG["max_tokens"],
                "temperature": CONFIG["temperature"],
            }

            response = requests.post(
                CONFIG["api_url"], headers=headers, json=data, timeout=CONFIG["timeout"]
            )
            response.raise_for_status()
            return response.json()["choices"][0]["message"]["content"]
        except requests.exceptions.RequestException as e:
            logging.error(f"API call failed on attempt {attempt + 1}: {e}")
            delay = CONFIG["retry_delay"] * (2**attempt)  # Exponential backoff
            time.sleep(delay)

    return None


def summarize_text(text: str, num_sentences: int = 10) -> Optional[str]:
    """Generate a summary of the text."""
    text = re.sub(r"\[[0-9]+\]", "", text)  # Remove citation markers
    text = re.sub(r"\d{4}", "", text)  # Remove years
    prompt = f"Provide a concise summary of the following text in {num_sentences} sentences. Focus on the main points and avoid repetition:\n\n{text}"
    return generate_summary_with_lmstudio(prompt)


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
    pdf_path: str,
    checkpoint_dir: Optional[str] = None,
    resume: bool = False
) -> Optional[Dict[str, any]]:
    """Process a single PDF file and return summary data with checkpoint support."""

    # Setup checkpoint file if directory provided
    checkpoint_file = None
    if checkpoint_dir:
        os.makedirs(checkpoint_dir, exist_ok=True)
        filename = os.path.basename(pdf_path)
        checkpoint_file = os.path.join(
            checkpoint_dir,
            f"{os.path.splitext(filename)[0]}_checkpoint.json"
        )

    # Try to resume from checkpoint
    if resume and checkpoint_file:
        checkpoint_data = load_checkpoint(checkpoint_file)
        if checkpoint_data and checkpoint_data.get("completed"):
            logging.info(f"Skipping {pdf_path} - already completed")
            return checkpoint_data
        elif checkpoint_data:
            logging.info(f"Resuming from checkpoint: {checkpoint_file}")
            chunk_summaries = checkpoint_data.get("chunk_summaries", [])
            last_chunk_index = checkpoint_data.get("last_chunk_index", -1)
        else:
            chunk_summaries = []
            last_chunk_index = -1
    else:
        chunk_summaries = []
        last_chunk_index = -1

    # Extract text from PDF (skip if resuming and text already extracted)
    text = extract_text_from_pdf(pdf_path)
    if not text:
        return None

    # Load tokenizer
    try:
        tokenizer = AutoTokenizer.from_pretrained(CONFIG["base_model_name"])
        tokenizer_class_name = type(tokenizer).__name__
        logging.info(f"Using tokenizer: {tokenizer_class_name}")
        logging.info(f"Tokenizer vocabulary size: {len(tokenizer)}")
    except Exception as e:
        logging.error(f"Failed to load tokenizer: {str(e)}")
        return None

    # Split into chunks
    chunks = split_text_into_chunks(text, tokenizer, CONFIG["chunk_size"])
    if not chunks:
        return None

    # Process each chunk sequentially with checkpointing
    for i, chunk in enumerate(
        tqdm(chunks[last_chunk_index + 1:],
             desc="Processing chunks",
             initial=last_chunk_index + 1,
             total=len(chunks))
    ):
        actual_index = last_chunk_index + 1 + i
        summary = summarize_text(chunk)
        if summary:
            chunk_summaries.append(summary)

            # Save checkpoint after each chunk
            if checkpoint_file:
                checkpoint_data = {
                    "pdf_path": pdf_path,
                    "chunk_summaries": chunk_summaries,
                    "last_chunk_index": actual_index,
                    "total_chunks": len(chunks),
                    "completed": False,
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                }
                save_checkpoint(checkpoint_file, checkpoint_data)
        else:
            logging.warning(f"Failed to summarize chunk {actual_index}")

    if not chunk_summaries:
        return None

    # Create final summary from all chunk summaries
    combined_summaries = " ".join(chunk_summaries)
    final_summary = summarize_text(combined_summaries, num_sentences=CONFIG["numfinalsent"])

    result = {
        "summary": final_summary,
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
            "chunk_summaries": chunk_summaries,
            "last_chunk_index": len(chunks) - 1,
            "total_chunks": len(chunks),
        }
        save_checkpoint(checkpoint_file, final_checkpoint)

    return result


def process_single_pdf(pdf_path: str, output_mode: str = "console") -> Optional[Dict]:
    """Process a single PDF and output to console or file."""
    if not os.path.exists(pdf_path):
        logging.error(f"PDF file not found: {pdf_path}")
        return None

    logging.info(f"Processing PDF: {pdf_path}")

    # No checkpoint for single file console mode
    checkpoint_dir = None if output_mode == "console" else "./.checkpoints"
    result = process_pdf_file(pdf_path, checkpoint_dir=checkpoint_dir, resume=False)

    if result:
        if output_mode == "console":
            # Output to console
            print("\n" + "=" * 80)
            print(f"SUMMARY OF: {pdf_path}")
            print("=" * 80)
            print(result.get("summary", "No summary generated"))
            print("=" * 80)
            print(f"\nMetadata:")
            print(f"  - Chunks processed: {result['metadata'].get('chunks', 'N/A')}")
            print(f"  - Timestamp: {result['metadata'].get('timestamp', 'N/A')}")
            print("=" * 80 + "\n")
        return result
    else:
        logging.error(f"Failed to process {pdf_path}")
        return None


def process_batch_pdfs(
    pdf_folder: str,
    output_folder: str,
    resume: bool = False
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
    for filename in tqdm(pdf_files, desc="Processing PDF files"):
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
            pdf_path,
            checkpoint_dir=checkpoint_dir,
            resume=resume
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
  python main.py document.pdf

  # Process single PDF with custom output
  python main.py document.pdf --output summary.json

  # Process all PDFs in a folder (batch mode)
  python main.py --batch ./pdfs --output-dir ./summaries

  # Resume interrupted batch processing
  python main.py --batch ./pdfs --output-dir ./summaries --resume
        """
    )

    parser.add_argument(
        "pdf_file",
        nargs="?",
        help="Path to single PDF file to process (outputs to console by default)"
    )

    parser.add_argument(
        "--batch",
        metavar="FOLDER",
        help="Process all PDFs in the specified folder (batch mode)"
    )

    parser.add_argument(
        "--output", "-o",
        metavar="FILE",
        help="Output file for single PDF summary (JSON format)"
    )

    parser.add_argument(
        "--output-dir",
        metavar="DIR",
        default="./summaries",
        help="Output directory for batch mode summaries (default: ./summaries)"
    )

    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume processing from last checkpoint (batch mode only)"
    )

    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Set logging level (default: INFO)"
    )

    return parser.parse_args()


def main():
    """Main execution function with CLI argument support."""
    args = parse_arguments()

    # Configure logging level
    logging.getLogger().setLevel(getattr(logging, args.log_level))

    # Validate arguments
    if not args.pdf_file and not args.batch:
        print("Error: Either provide a PDF file or use --batch with a folder", file=sys.stderr)
        print("Run with --help for usage information", file=sys.stderr)
        sys.exit(1)

    if args.pdf_file and args.batch:
        print("Error: Cannot use both single file and batch mode", file=sys.stderr)
        sys.exit(1)

    # Single file mode
    if args.pdf_file:
        output_mode = "file" if args.output else "console"
        result = process_single_pdf(args.pdf_file, output_mode=output_mode)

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
            pdf_folder=args.batch,
            output_folder=args.output_dir,
            resume=args.resume
        )

        # Print summary
        total = len(results)
        success = sum(1 for status in results.values() if status == "success")
        skipped = sum(1 for status in results.values() if status == "skipped")
        failed = sum(1 for status in results.values() if status == "failed")

        print("\n" + "=" * 80)
        print("BATCH PROCESSING SUMMARY")
        print("=" * 80)
        print(f"Total files: {total}")
        print(f"Successful: {success}")
        print(f"Skipped: {skipped}")
        print(f"Failed: {failed}")
        print("=" * 80 + "\n")

        sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
