"""
document_processor.py
Handles PDF loading, cleaning, and chunking.
"""

import os
import re
from typing import List, Tuple, Dict, Any

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document


class DocumentProcessor:
    """Load PDFs → clean text → split into chunks."""

    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 50):
        self.chunk_size    = chunk_size
        self.chunk_overlap = chunk_overlap
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    # ── Public ────────────────────────────────────────────────────────────────

    def process_files(self, file_paths: List[str]) -> Tuple[List[Document], Dict[str, Any]]:
        """Process a list of PDF paths and return (chunks, stats)."""
        all_docs: List[Document] = []
        total_pages = 0

        for path in file_paths:
            docs = self._load_pdf(path)
            total_pages += len(docs)
            all_docs.extend(docs)

        cleaned = [self._clean_doc(d) for d in all_docs]
        chunks  = self.splitter.split_documents(cleaned)

        total_words = sum(len(c.page_content.split()) for c in chunks)

        stats = {
            "num_files":    len(file_paths),
            "total_pages":  total_pages,
            "total_chunks": len(chunks),
            "total_words":  f"{total_words:,}",
        }
        return chunks, stats

    # ── Private ───────────────────────────────────────────────────────────────

    def _load_pdf(self, path: str) -> List[Document]:
        try:
            loader = PyPDFLoader(path)
            docs   = loader.load()
            # Attach source filename to metadata
            fname  = os.path.basename(path)
            for d in docs:
                d.metadata["source_file"] = fname
            return docs
        except Exception as e:
            raise RuntimeError(f"Failed to load '{path}': {e}") from e

    @staticmethod
    def _clean_doc(doc: Document) -> Document:
        text = doc.page_content
        # Remove excessive whitespace / special chars
        text = re.sub(r"\s+", " ", text)
        text = re.sub(r"[^\x00-\x7F]+", " ", text)  # strip non-ASCII
        text = text.strip()
        doc.page_content = text
        return doc
