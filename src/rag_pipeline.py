from typing import List, Dict, Any

from langchain_community.vectorstores import Chroma
from langchain_community.embeddings   import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM
from langchain_core.documents         import Document
from langchain_core.prompts           import PromptTemplate
from langchain_core.output_parsers    import StrOutputParser
from langchain_core.runnables         import RunnablePassthrough


RAG_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are DocuMind, a helpful AI assistant that answers questions
based ONLY on the provided document context.

Rules:
- Answer using ONLY the context below.
- If the answer is not in the context, say "I couldn't find this information in the uploaded documents."
- Be concise, clear, and factual.

Context:
{context}

Question: {question}

Answer:""",
)


def format_docs(docs):
    return "\n\n".join(d.page_content for d in docs)


class RAGPipeline:

    VECTORSTORE_DIR = "vectorstore"

    def __init__(self, model_name="llama3.2", embedding_model="all-MiniLM-L6-v2",
                 top_k=4, temperature=0.1):
        self.model_name      = model_name
        self.embedding_model = embedding_model
        self.top_k           = top_k
        self.temperature     = temperature
        self._embeddings     = None
        self._vectorstore    = None
        self._retriever      = None
        self._chain          = None

    def index_documents(self, chunks: List[Document]) -> None:
        self._embeddings = HuggingFaceEmbeddings(
            model_name=f"sentence-transformers/{self.embedding_model}",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
        self._vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=self._embeddings,
            persist_directory=self.VECTORSTORE_DIR,
        )
        self._build_chain()

    def query(self, question: str) -> Dict[str, Any]:
        if self._chain is None:
            raise RuntimeError("Call index_documents() first.")

        source_docs = self._retriever.invoke(question)
        answer      = self._chain.invoke(question)

        return {
            "answer":           answer,
            "source_documents": source_docs,
        }

    def _build_chain(self):
        llm = OllamaLLM(model=self.model_name, temperature=self.temperature)

        self._retriever = self._vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={"k": self.top_k, "fetch_k": self.top_k * 3},
        )

        self._chain = (
            {"context": self._retriever | format_docs, "question": RunnablePassthrough()}
            | RAG_PROMPT
            | llm
            | StrOutputParser()
        )