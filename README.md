Here's the full README text — select all and paste into your `README.md` in VS Code:

```markdown
# 🧠 DocuMind — RAG-based Document Q&A

> Upload PDFs. Ask questions. Get intelligent answers — **100% free & local**.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![LangChain](https://img.shields.io/badge/LangChain-0.2+-green)
![Ollama](https://img.shields.io/badge/Ollama-Local_LLM-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-red)
![License](https://img.shields.io/badge/License-MIT-purple)

---

## 🏗️ Architecture

```
PDF Upload
    │
    ▼
┌─────────────────┐
│ Document Loader │  ← PyPDF (LangChain)
│ Text Cleaning   │
│ Chunking        │  ← RecursiveCharacterTextSplitter
└────────┬────────┘
         │ chunks
         ▼
┌─────────────────┐
│  HuggingFace    │  ← sentence-transformers (FREE, local)
│  Embeddings     │  ← all-MiniLM-L6-v2
└────────┬────────┘
         │ vectors
         ▼
┌─────────────────┐
│   ChromaDB      │  ← local vector store (persisted)
│  Vector Store   │
└────────┬────────┘
         │ MMR retrieval (top-k)
         ▼
┌─────────────────┐
│   Ollama LLM    │  ← llama3.2 / mistral (FREE, local)
│   RAG Chain     │  ← LangChain LCEL Pipeline
└────────┬────────┘
         │ answer + sources
         ▼
┌─────────────────┐
│  Streamlit UI   │  ← chat interface
└─────────────────┘
```

---

## ✨ Features

| Feature | Detail |
|---|---|
| 🆓 Completely Free | No API keys, no cloud costs |
| 🔒 100% Private | Everything runs locally on your machine |
| 📄 Multi-PDF | Upload & query multiple PDFs at once |
| 🔍 Smart Retrieval | MMR (Maximal Marginal Relevance) search |
| 📚 Source Citations | Every answer shows exact source page |
| 💬 Chat History | Full conversation with export to .txt |
| ⚙️ Configurable | Adjust models, chunk size, temperature |

---

## 🚀 Quick Start

### 1. Clone the repo
```bash
git clone https://github.com/mahendar1333/documind-rag.git
cd documind-rag
```

### 2. Create virtual environment
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac/Linux
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Install Ollama & pull a model
Download Ollama from https://ollama.com/download then:
```bash
ollama pull llama3.2
```
Ollama starts automatically on Windows after install.

### 5. Run the app
```bash
streamlit run app.py
```

Open http://localhost:8501 in your browser 🎉

---

## 🛠️ Tech Stack

| Component | Tool | Cost |
|---|---|---|
| UI | Streamlit | Free |
| LLM | Ollama — Llama 3.2 / Mistral | Free |
| Embeddings | HuggingFace sentence-transformers | Free |
| Vector DB | ChromaDB | Free |
| Orchestration | LangChain LCEL | Free |
| PDF Parsing | PyPDF | Free |

---

## 📁 Project Structure

```
documind-rag/
├── app.py                     # Streamlit UI
├── src/
│   ├── document_processor.py  # PDF loading & chunking
│   ├── rag_pipeline.py        # Embeddings, ChromaDB, LLM chain
│   └── utils.py               # Helpers
├── .streamlit/
│   └── config.toml            # Theme & settings
├── requirements.txt
└── README.md
```

---

## 💡 How RAG Works

1. **Indexing** — PDFs split into chunks → embedded into vectors → stored in ChromaDB
2. **Retrieval** — Question embedded → top-K similar chunks retrieved using MMR
3. **Generation** — Chunks + question sent to Ollama → LLM generates grounded answer

---

## 🧪 Supported Models

```bash
ollama pull llama3.2     # recommended — fast & accurate
ollama pull mistral      # good alternative
ollama pull phi3         # lightweight, less RAM
ollama pull gemma2       # Google's open model
ollama pull qwen2.5      # great for multilingual
```

---

## 🐛 Troubleshooting

| Problem | Fix |
|---|---|
| `ollama not recognized` | Restart terminal after installing Ollama |
| `Only one usage of each socket` | Ollama already running — that's fine! |
| `ModuleNotFoundError: langchain.chains` | Run `pip install langchain-community langchain-core` |
| `numpy` conflict warning | Safe to ignore |
| `embeddings.position_ids UNEXPECTED` | Safe to ignore |
| Slow first response | Normal — model loads into RAM, faster after |
| Port 8501 in use | Run `streamlit run app.py --server.port 8502` |

---

## 👤 Author

**Mahendar** — [github.com/mahendar1333](https://github.com/mahendar1333)

---

## 📄 License

MIT — free to use, modify, and distribute.
```

