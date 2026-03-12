from typing import List
from langchain_core.documents import Document


def format_sources(source_docs: List[Document]) -> List[str]:
    """Format source documents into readable strings."""
    sources = []
    seen = set()
    for doc in source_docs:
        meta    = doc.metadata
        fname   = meta.get("source_file", meta.get("source", "Unknown"))
        page    = meta.get("page", "?")
        snippet = doc.page_content[:200].replace("\n", " ").strip()
        key     = f"{fname}-{page}"
        if key not in seen:
            seen.add(key)
            sources.append(f"📄 <strong>{fname}</strong> (page {page})<br><em>{snippet}…</em>")
    return sources


def get_model_list() -> List[str]:
    """Fetch available Ollama models, fall back to defaults."""
    try:
        import requests
        r = requests.get("http://localhost:11434/api/tags", timeout=2)
        if r.status_code == 200:
            models = [m["name"] for m in r.json().get("models", [])]
            if models:
                return models
    except Exception:
        pass
    return ["llama3.2", "llama3.1", "mistral", "phi3", "gemma2", "qwen2.5"]