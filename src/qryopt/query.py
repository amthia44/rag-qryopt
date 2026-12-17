"""
query.py — Interactive RAG query loop against the Custom Query optimized pipeline

Usage:
    python -m qryopt.query
"""

from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
import os
from dotenv import load_dotenv

import textwrap

from .custom_retriever import retrieve

load_dotenv()

CHROMA_DIR  = os.getenv("CHROMA_DIR",  "./chroma_db")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
CHAT_MODEL  = os.getenv("CHAT_MODEL",  "qwen2.5:14b")


def build_rag_chain(llm: ChatOllama):
    prompt = ChatPromptTemplate.from_template(
        textwrap.dedent("""Answer the question based only on the following context.
            If the answer is not in the context, say "I don't have that information."
            Context:
            {context}
            Question: {question}
            Answer:""")
                )
    rag_chain = (
        prompt 
        | llm
        | StrOutputParser()
    )
    return rag_chain    

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

def main():
    embeddings  = OllamaEmbeddings(model=EMBED_MODEL)
    vectorstore = Chroma(persist_directory=CHROMA_DIR, embedding_function=embeddings)
    llm = ChatOllama(model=CHAT_MODEL, temperature=0)
    rewrite_llm = ChatOllama(model=CHAT_MODEL, temperature=0.5)    
    
    rag_chain = build_rag_chain(llm=llm)

    print("RAG Query Optimized system ready. Ask a question or type 'quit' or 'exit' or 'q' to exit.\n")
    while True:
        question = input("Ask: ")
        if question.lower() in ("quit", "exit", "q"):
            break
        final_docs = retrieve(question=question, vectorstore=vectorstore, embeddings=embeddings,
                              llm=llm, rewrite_llm=rewrite_llm)
        context = format_docs(final_docs)
        answer = rag_chain.invoke({"context": context, "question": question})
        print(f"\n Answer: {answer}")

if __name__ == "__main__":
    main()
