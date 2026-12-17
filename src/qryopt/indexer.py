"""
indexer.py - Indexer for query optimization. Index once per document set and reuse when documents are added, updated or removed. 
This is used by the query optimizer to quickly determine which documents match a query without having to scan all documents each time.

Usage:
    python -m qryopt.indexer
"""

import os
import json

# BELOW: Changed for Heading-split test
# from langchain_community.document_loaders import TextLoader, DirectoryLoader, PyPDFLoader, Docx2txtLoader
from langchain_community.document_loaders import TextLoader, DirectoryLoader, PyPDFLoader

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv

# BELOW: 4 imports added for Heading-split test
from pathlib import Path
from langchain_core.documents import Document
from unstructured.partition.docx import partition_docx
from unstructured.chunking.title import chunk_by_title

load_dotenv()

DOCS_DIR = os.getenv("DOCS_DIR", "./docs")
CHROMA_DIR = os.getenv("CHROMA_DIR", "./chroma_db")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")

# Function added for Heading-split test - DID NOT WORK
def OLD_load_docx_by_heading(docs_dir: str):
    """One chunk per heading section, capped at 1000 characters."""
    chunks = []
    for path in Path(docs_dir).rglob("*.docx"):
        if path.name.startswith("~$"):  # skip Word lock files
            continue
        elements = partition_docx(filename=str(path))
        for c in chunk_by_title(elements, max_characters=1000,
                                combine_text_under_n_chars=0):
            chunks.append(Document(page_content=c.text,
                                   metadata={"source": str(path)}))
    print(f" Split .docx by heading into {len(chunks)} chunk(s)")
    return chunks

# Function revised for Heading-split test 
def load_docx_by_heading(docs_dir: str):
    """One section per heading, tables included; heading prefixed to every piece."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    chunks = []
    for path in Path(docs_dir).rglob("*.docx"):
        if path.name.startswith("~$"):  # skip Word lock files
            continue
        sections, heading, body = [], "", []
        for el in partition_docx(filename=str(path)):
            if type(el).__name__ == "Title":
                if body:
                    sections.append((heading, "\n".join(body)))
                heading, body = el.text, []
            elif el.text.strip():
                body.append(el.text)
        if body:
            sections.append((heading, "\n".join(body)))
        for heading, text in sections:
            for piece in splitter.split_text(text):
                content = f"{heading}\n{piece}" if heading else piece
                chunks.append(Document(page_content=content,
                                       metadata={"source": str(path), "section": heading}))
    print(f" Split .docx by heading into {len(chunks)} chunk(s)")
    return chunks

def load_documents(docs_dir: str):
    txt_loader = DirectoryLoader(docs_dir, glob="**/*.txt", loader_cls=TextLoader)
    md_loader = DirectoryLoader(docs_dir, glob="**/*.md", loader_cls=TextLoader)
    pdf_loader = DirectoryLoader(docs_dir, glob="**/*.pdf", loader_cls=PyPDFLoader)
    #BELOW: Changed for Heading-split test 
    # docx_loader = DirectoryLoader(docs_dir, glob="**/*.docx", loader_cls=Docx2txtLoader)

    docs = (
        txt_loader.load() + 
        md_loader.load() +
        #BELOW: Changed for Heading-split test 
        # pdf_loader.load() +
        # docx_loader.load()
        pdf_loader.load() 
    )
    
    print(f" Loaded {len(docs)} document(s)")
    return docs

def tag_with_category(docs, docs_dir: str):
    """Tag each chunk with a category derived from its subfolder name."""
    for doc in docs:
        source = doc.metadata.get("source", "")
        parts = os.path.relpath(source, docs_dir).split(os.sep)
        doc.metadata["category"] = parts[0] if len(parts) > 1 else "root"
    return docs

def index(docs_dir: str = DOCS_DIR, chroma_dir: str = CHROMA_DIR, embed_model: str = EMBED_MODEL):
    docs = load_documents(docs_dir)
    docs = tag_with_category(docs, docs_dir)
    textSplitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)

    #BELOW: Changed for Heading-split test 
    # chunks = textSplitter.split_documents(docs) 
    docx_chunks = tag_with_category(load_docx_by_heading(docs_dir), docs_dir)
    chunks = textSplitter.split_documents(docs) + docx_chunks

    print(f"Split into {len(chunks)} chunk(s)")
    embeddings = OllamaEmbeddings(model=embed_model)
    vector_store = Chroma.from_documents(
        documents = chunks,
        embedding = embeddings,
        persist_directory = chroma_dir
    )
    print(f"Stored {len(chunks)} chunks in {chroma_dir}")
    print("Indexing complete!")
    return vector_store

def main():
    index()

if __name__ == "__main__":
    main()
