import streamlit as st
import os
import time
from src.document_processor import DocumentProcessor
from src.rag_pipeline import RAGPipeline
from src.utils import format_sources, get_model_list

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DocuMind – RAG Q&A",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem; border-radius: 12px; color: white;
        text-align: center; margin-bottom: 2rem;
    }
    .chat-user {
        background: #e8f4f8; border-radius: 12px 12px 4px 12px;
        padding: 12px 16px; margin: 8px 0; margin-left: 20%;
        border-left: 4px solid #667eea;
    }
    .chat-bot {
        background: #f8f9fa; border-radius: 12px 12px 12px 4px;
        padding: 12px 16px; margin: 8px 0; margin-right: 20%;
        border-left: 4px solid #764ba2;
    }
    .source-card {
        background: #fff3cd; border-radius: 8px; padding: 10px;
        margin: 4px 0; border-left: 3px solid #ffc107; font-size: 0.85rem;
    }
    .status-ok  { color: #28a745; font-weight: bold; }
    .status-err { color: #dc3545; font-weight: bold; }
    .metric-box {
        background: white; border-radius: 8px; padding: 12px;
        text-align: center; box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
</style>
""", unsafe_allow_html=True)

# ── Session state ─────────────────────────────────────────────────────────────
for key, val in {
    "chat_history": [],
    "rag_pipeline": None,
    "doc_processed": False,
    "doc_stats": {},
}.items():
    if key not in st.session_state:
        st.session_state[key] = val

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>🧠 DocuMind</h1>
    <p>RAG-powered Document Q&A • Fully Local • Free & Private</p>
</div>
""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Configuration")

    st.subheader("🤖 Model Settings")
    available_models = get_model_list()
    selected_model = st.selectbox(
        "Ollama Model",
        available_models,
        help="Make sure Ollama is running: `ollama serve`",
    )

    embedding_model = st.selectbox(
        "Embedding Model",
        [
            "all-MiniLM-L6-v2",
            "all-mpnet-base-v2",
            "paraphrase-multilingual-MiniLM-L12-v2",
        ],
        help="HuggingFace sentence-transformers (free, local)",
    )

    st.subheader("📄 Chunking Settings")
    chunk_size    = st.slider("Chunk Size",    256, 2048, 512,  64)
    chunk_overlap = st.slider("Chunk Overlap", 0,   512,  50,   10)
    top_k         = st.slider("Top-K Results", 1,   10,   4)

    st.subheader("🌡️ Generation Settings")
    temperature = st.slider("Temperature", 0.0, 1.0, 0.1, 0.05)

    st.divider()

    # Ollama status
    st.subheader("📡 Ollama Status")
    if st.button("🔄 Check Connection"):
        try:
            import requests
            r = requests.get("http://localhost:11434/api/tags", timeout=3)
            if r.status_code == 200:
                models = [m["name"] for m in r.json().get("models", [])]
                st.markdown('<p class="status-ok">✅ Connected</p>', unsafe_allow_html=True)
                if models:
                    st.caption(f"Models: {', '.join(models[:3])}")
            else:
                st.markdown('<p class="status-err">❌ Not reachable</p>', unsafe_allow_html=True)
        except Exception:
            st.markdown('<p class="status-err">❌ Ollama not running</p>', unsafe_allow_html=True)
            st.caption("Run: `ollama serve`")

    st.divider()
    st.markdown("**🛠️ Quick Start**")
    st.code("ollama pull llama3.2\nollama serve", language="bash")

# ── Main layout ───────────────────────────────────────────────────────────────
col_upload, col_chat = st.columns([1, 2], gap="large")

# ── Upload panel ──────────────────────────────────────────────────────────────
with col_upload:
    st.subheader("📁 Upload Documents")

    uploaded_files = st.file_uploader(
        "Drop PDFs here",
        type=["pdf"],
        accept_multiple_files=True,
        help="Upload one or more PDF files to query",
    )

    if uploaded_files:
        st.info(f"📂 {len(uploaded_files)} file(s) selected")
        for f in uploaded_files:
            size_kb = f.size / 1024
            st.caption(f"📄 {f.name} ({size_kb:.1f} KB)")

    process_btn = st.button(
        "⚡ Process & Index Documents",
        type="primary",
        disabled=not uploaded_files,
        use_container_width=True,
    )

    if process_btn and uploaded_files:
        progress = st.progress(0, "Initializing…")
        status   = st.empty()

        try:
            # Save uploads
            status.text("💾 Saving files…")
            progress.progress(10)
            os.makedirs("data/uploads", exist_ok=True)
            saved_paths = []
            for f in uploaded_files:
                path = f"data/uploads/{f.name}"
                with open(path, "wb") as fh:
                    fh.write(f.getbuffer())
                saved_paths.append(path)

            # Process
            status.text("📖 Extracting text…")
            progress.progress(30)
            processor = DocumentProcessor(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
            chunks, stats = processor.process_files(saved_paths)

            # Index
            status.text("🔍 Building vector index…")
            progress.progress(60)
            pipeline = RAGPipeline(
                model_name=selected_model,
                embedding_model=embedding_model,
                top_k=top_k,
                temperature=temperature,
            )
            pipeline.index_documents(chunks)

            progress.progress(90)
            status.text("✅ Done!")
            time.sleep(0.5)
            progress.progress(100)

            st.session_state.rag_pipeline  = pipeline
            st.session_state.doc_processed = True
            st.session_state.doc_stats     = stats
            st.session_state.chat_history  = []
            status.empty()
            progress.empty()
            st.success("🎉 Documents indexed! Start chatting →")

        except Exception as e:
            progress.empty()
            st.error(f"❌ Error: {e}")
            st.caption("Make sure Ollama is running: `ollama serve`")

    # Stats
    if st.session_state.doc_processed and st.session_state.doc_stats:
        st.divider()
        st.subheader("📊 Index Stats")
        stats = st.session_state.doc_stats
        c1, c2 = st.columns(2)
        c1.metric("📄 Pages",  stats.get("total_pages",  "—"))
        c2.metric("🧩 Chunks", stats.get("total_chunks", "—"))
        c1.metric("📁 Files",  stats.get("num_files",    "—"))
        c2.metric("📝 Words",  stats.get("total_words",  "—"))

    # Clear
    if st.session_state.doc_processed:
        st.divider()
        if st.button("🗑️ Clear & Reset", use_container_width=True):
            st.session_state.rag_pipeline  = None
            st.session_state.doc_processed = False
            st.session_state.chat_history  = []
            st.session_state.doc_stats     = {}
            import shutil
            shutil.rmtree("vectorstore", ignore_errors=True)
            shutil.rmtree("data/uploads", ignore_errors=True)
            st.rerun()

# ── Chat panel ────────────────────────────────────────────────────────────────
with col_chat:
    st.subheader("💬 Chat with your Documents")

    if not st.session_state.doc_processed:
        st.info("👈 Upload and process PDFs first to start chatting.")
        # Example questions
        st.subheader("💡 Example Questions")
        examples = [
            "What is the main topic of this document?",
            "Summarize the key findings.",
            "What are the conclusions?",
            "List all recommendations mentioned.",
            "Explain the methodology used.",
        ]
        for ex in examples:
            st.markdown(f"- *{ex}*")
    else:
        # Chat history
        chat_container = st.container(height=450)
        with chat_container:
            if not st.session_state.chat_history:
                st.markdown("*Ask anything about your documents!*")
            for msg in st.session_state.chat_history:
                if msg["role"] == "user":
                    st.markdown(
                        f'<div class="chat-user">👤 <strong>You</strong><br>{msg["content"]}</div>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        f'<div class="chat-bot">🧠 <strong>DocuMind</strong><br>{msg["content"]}</div>',
                        unsafe_allow_html=True,
                    )
                    if msg.get("sources"):
                        with st.expander("📚 View Sources", expanded=False):
                            for src in msg["sources"]:
                                st.markdown(
                                    f'<div class="source-card">{src}</div>',
                                    unsafe_allow_html=True,
                                )

        # Input
        with st.form("chat_form", clear_on_submit=True):
            user_q = st.text_area(
                "Your question",
                placeholder="e.g. What are the key findings of this document?",
                height=80,
                label_visibility="collapsed",
            )
            c1, c2, c3 = st.columns([3, 1, 1])
            submit = c1.form_submit_button("🚀 Ask", type="primary", use_container_width=True)
            c2.form_submit_button("🧹 Clear Chat", use_container_width=True,
                                  on_click=lambda: st.session_state.update(chat_history=[]))

        if submit and user_q.strip():
            st.session_state.chat_history.append({"role": "user", "content": user_q})
            with st.spinner("🔍 Searching documents & generating answer…"):
                try:
                    result  = st.session_state.rag_pipeline.query(user_q)
                    answer  = result["answer"]
                    sources = format_sources(result.get("source_documents", []))
                    st.session_state.chat_history.append({
                        "role":    "assistant",
                        "content": answer,
                        "sources": sources,
                    })
                except Exception as e:
                    st.session_state.chat_history.append({
                        "role":    "assistant",
                        "content": f"❌ Error: {e}. Is Ollama running?",
                        "sources": [],
                    })
            st.rerun()

        # Export
        if st.session_state.chat_history:
            st.divider()
            chat_text = "\n\n".join(
                f"{'USER' if m['role']=='user' else 'BOT'}: {m['content']}"
                for m in st.session_state.chat_history
            )
            st.download_button(
                "⬇️ Export Chat",
                data=chat_text,
                file_name="chat_history.txt",
                mime="text/plain",
            )

# ── Footer ────────────────────────────────────────────────────────────────────
st.divider()
st.markdown(
    "<center>🧠 <strong>DocuMind</strong> • 100% Local • Free • Private • "
    "Built with LangChain + ChromaDB + Ollama + Streamlit</center>",
    unsafe_allow_html=True,
)
