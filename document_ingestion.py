import os
import json
from typing import List
import uuid

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    Docx2txtLoader,
    CSVLoader,
    WebBaseLoader,
)

# ===============================
# CONFIG
# ===============================

VECTOR_DB_DIR = "embeddings"

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# ===============================
# HELPERS
# ===============================

def _split_and_store(docs: List[Document], source_name: str) -> int:
    if not docs:
        raise ValueError("No documents loaded")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150
    )

    chunks = splitter.split_documents(docs)

    if not chunks:
        raise ValueError("No valid text chunks created")

    # Stable document-level ID
    doc_id = f"doc_{uuid.uuid4().hex[:8]}"

    for idx, chunk in enumerate(chunks):
        chunk.metadata = chunk.metadata or {}
        chunk.metadata.update({
            "doc_id": doc_id,
            "chunk_id": idx,
            "chunk_total": len(chunks),
            "source": source_name,
            "page": chunk.metadata.get("page"),
        })

    db = Chroma(
        persist_directory=VECTOR_DB_DIR,
        embedding_function=embeddings
    )

    db.add_documents(chunks)
    return len(chunks)

# ===============================
# FILE INGESTION
# ===============================

def ingest_file(file_path: str) -> int:
    ext = os.path.splitext(file_path)[1].lower()
    filename = os.path.basename(file_path)

    if ext == ".pdf":
        loader = PyPDFLoader(file_path)

    elif ext in [".txt", ".md"]:
        loader = TextLoader(file_path, encoding="utf-8")

    elif ext == ".docx":
        loader = Docx2txtLoader(file_path)

    elif ext == ".csv":
        loader = CSVLoader(file_path)

    elif ext == ".json":
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        docs = [
            Document(
                page_content=json.dumps(data, indent=2),
                metadata={"source": filename}
            )
        ]
        return _split_and_store(docs, filename)

    else:
        raise ValueError(f"Unsupported file type: {ext}")

    docs = loader.load()

    # Normalize source for all chunks
    for d in docs:
        d.metadata = d.metadata or {}
        d.metadata["source"] = filename

    return _split_and_store(docs, filename)

# ===============================
# URL INGESTION
# ===============================

def ingest_url(url: str) -> int:
    loader = WebBaseLoader(url)
    docs = loader.load()

    if not docs:
        raise ValueError("No content fetched from URL")

    source_name = url.replace("https://", "").replace("http://", "")

    for d in docs:
        d.metadata = d.metadata or {}
        d.metadata["source"] = source_name

    return _split_and_store(docs, source_name)

# ===============================
# MAIN (MANUAL RUN)
# ===============================

def main():
    print("📥 IVF Chatbot – Document Ingestion")

    path = input("Enter file path or URL: ").strip()

    if not path:
        print("❌ No input provided")
        return

    try:
        if path.startswith("http://") or path.startswith("https://"):
            count = ingest_url(path)
            print(f"✅ URL indexed successfully ({count} chunks)")
        else:
            if not os.path.exists(path):
                raise FileNotFoundError(f"File not found: {path}")

            count = ingest_file(path)
            print(f"✅ File indexed successfully ({count} chunks)")

        print("📦 Embeddings stored in:", os.path.abspath(VECTOR_DB_DIR))

    except Exception as e:
        print("❌ Ingestion failed")
        print(str(e))


if __name__ == "__main__":
    main()