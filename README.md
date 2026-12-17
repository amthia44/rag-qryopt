# rag-qryopt

Does LLM help make RAG retrieval better? This repo tests that on a small, local, fully offline setup.

## What's compared

Four retrieval paths over the same Chroma index, all ending in MMR (k=3, lambda 0.6):

- **Fast:** plain vector search, no LLM
- **Mid:** adds 3 LLM query rewrites
- **MidBonus:** Mid plus a small score bonus for the LLM-guessed category
- **Full:** Mid plus a hard metadata filter on the LLM-guessed category

## Results

23 answerable questions over 5 documents, heading-split index (1000-char chunks):

| Path | Score | Time per query |
|---|---|---|
| Fast | 0.881 | ~30 ms |
| Mid | 0.859 | ~2-4 s |
| MidBonus | 0.859 | ~3-6 s |
| Full | 0.751 | ~3-6 s |

The full story is in the write-up: [When plain vector search beat the LLM smarts](https://medium.com/@mcamar33/when-plain-vector-search-beat-the-llm-smarts-9da3d155e3c6).

## Setup

Tested on macOS (Apple Silicon), Python 3.13, conda, Ollama.

    git clone https://github.com/amthia44/rag-qryopt.git
    cd rag-qryopt
    conda create -n ossllm python=3.13
    conda activate ossllm
    pip install -e .
    ollama pull qwen2.5:14b
    ollama pull nomic-embed-text

LLM: qwen2.5:14b. Embeddings: nomic-embed-text.

## Run

Build an index:

    python -m qryopt.indexer

Run the eval:

    CHROMA_DIR=./chroma_db_headings python -m qryopt.eval_rag_a5 --instrument

Settings in .env: CHROMA_DIR, RETRIEVER_K, FAST_RETRIEVER_K.

## Layout

- docs/: the 5 test documents
- src/qryopt/indexer.py: loads .docx, .md and .txt files, splits them into chunks and stores them in the Chroma vector store
- src/qryopt/custom_retriever.py: the four retrieval paths
- src/qryopt/eval_rag_a5.py: the eval harness

## New to this?

- **RAG (retrieval-augmented generation):** find the chunks of your documents that best match a question, then hand them to an LLM so it answers from your text, not from its memory.
- **Small, local, fully offline setup:** 5 documents and 23 test questions, with the LLM, the embedding model and the vector store all running on one Mac. No cloud API calls, so nothing leaves the machine. Meaning: we are not using frontier models such as ChatGPT, Claude or similar.
- **Chroma:** the vector database. It stores each chunk with its embedding (a list of numbers that captures its meaning), so the retriever can find the chunks closest to a question and pass them to the LLM.
- **MMR (maximal marginal relevance):** picks chunks that match the question but aren't near-copies of each other.
- **k:** how many chunks go to the LLM. Here it's 3.
- **Lambda:** MMR's dial between relevance (1.0) and variety (0.0). Here it's 0.6.
- **LLM query rewrites:** the LLM rephrases the question three ways, so a vague or oddly worded question can still find the right chunk. This repo tests whether that's worth the time.
- **Chunk:** a piece of a document. Here each one starts at a heading and is up to 1000 characters.
- **conda:** a tool that keeps separate Python environments, so this project's Python version and packages don't clash with others on your machine.
