import os
import json
import time
import logging
from typing import Optional, List, Dict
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


def process_pdf_file(pdf_path: str) -> Optional[Dict[str, any]]:
    """Process a single PDF file and return summary data."""
    # Extract text from PDF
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

    # Process each chunk sequentially
    chunk_summaries = []
    for chunk in tqdm(chunks, desc="Processing chunks"):
        summary = summarize_text(chunk)
        if summary:
            chunk_summaries.append(summary)

    if not chunk_summaries:
        return None

    # Create final summary from all chunk summaries
    combined_summaries = " ".join(chunk_summaries)
    final_summary = summarize_text(combined_summaries, num_sentences=10)

    return {
        "summary": final_summary,
        "metadata": {
            "chunks": len(chunks),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
    }


def main():
    """Main execution function."""
    pdf_folder = "./pdfs"
    output_folder = os.path.join(pdf_folder, "summaries")
    os.makedirs(output_folder, exist_ok=True)

    pdf_files = [f for f in os.listdir(pdf_folder) if f.lower().endswith(".pdf")]
    for filename in tqdm(pdf_files, desc="Processing PDF files"):
        pdf_path = os.path.join(pdf_folder, filename)
        result = process_pdf_file(pdf_path)
        if result:
            safe_model_name = get_safe_model_name(CONFIG["model_name"])
            summary_filename = (
                f"{os.path.splitext(filename)[0]}_{safe_model_name}_summary.json"
            )
            summary_path = os.path.join(output_folder, summary_filename)
            with open(summary_path, "w", encoding="utf-8") as summary_file:
                json.dump(result, summary_file, indent=4, ensure_ascii=False)


if __name__ == "__main__":
    main()
