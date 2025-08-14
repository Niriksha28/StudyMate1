import os
from typing import List, Dict, Any

import fitz  # PyMuPDF


def save_uploaded_files(uploaded_files: List[Any], save_dir: str) -> List[str]:
    """Save Streamlit UploadedFile objects to disk.

    Args:
        uploaded_files: List of UploadedFile objects from Streamlit.
        save_dir: Directory to save files into.

    Returns:
        List of file paths saved to disk.
    """
    os.makedirs(save_dir, exist_ok=True)
    saved_paths: List[str] = []
    for f in uploaded_files:
        safe_name = f.name.replace("..", ".").replace("/", "_").replace("\\", "_")
        path = os.path.join(save_dir, safe_name)
        with open(path, "wb") as out:
            out.write(f.getbuffer())
        saved_paths.append(path)
    return saved_paths


def extract_text_from_pdfs(file_paths: List[str]) -> List[Dict[str, Any]]:
    """Extract plain text from a list of PDF files.

    Returns a list of page-level documents with metadata:
    [{"text": str, "metadata": {"source": str, "page": int}}]
    """
    documents: List[Dict[str, Any]] = []
    for path in file_paths:
        try:
            with fitz.open(path) as doc:
                for page_index in range(len(doc)):
                    page = doc.load_page(page_index)
                    text = page.get_text("text")
                    if text and text.strip():
                        documents.append(
                            {
                                "text": text,
                                "metadata": {
                                    "source": path,
                                    "page": page_index + 1,
                                },
                            }
                        )
        except Exception as exc:
            raise RuntimeError(f"Failed to process PDF '{path}': {exc}")
    return documents


def _chunk_text_words(text: str, chunk_size: int, overlap: int) -> List[str]:
    """Chunk a single string by words with overlap.

    This approximates token-based chunking by counting words.
    """
    words = text.split()
    if not words:
        return []
    if chunk_size <= 0:
        return [text]
    step = max(1, chunk_size - overlap)
    chunks: List[str] = []
    start = 0
    while start < len(words):
        end = min(len(words), start + chunk_size)
        chunk = " ".join(words[start:end]).strip()
        if chunk:
            chunks.append(chunk)
        if end == len(words):
            break
        start += step
    return chunks


def chunk_documents(
    documents: List[Dict[str, Any]], chunk_size: int = 600, overlap: int = 100
) -> List[Dict[str, Any]]:
    """Chunk page-level documents into overlapping segments.

    Args:
        documents: List of dicts with keys: text, metadata{source, page}.
        chunk_size: Approximate number of words per chunk.
        overlap: Words overlapping between consecutive chunks.

    Returns:
        List of chunk dicts: {"text": str, "metadata": {...}}
    """
    chunks: List[Dict[str, Any]] = []
    for doc in documents:
        text = doc.get("text", "") or ""
        meta = doc.get("metadata", {}) or {}
        parts = _chunk_text_words(text, chunk_size=chunk_size, overlap=overlap)
        for idx, part in enumerate(parts):
            metadata = {
                "source": meta.get("source"),
                "page": meta.get("page"),
                "chunk": idx + 1,
            }
            chunks.append({"text": part, "metadata": metadata})
    return chunks


