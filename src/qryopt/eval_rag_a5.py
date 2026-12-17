"""
eval_rag_a5.py - Evaluates RAG retrieval accuracy and speed(latency) for 
                    the custom_retriever built in query optimization

This script:
1. Runs a suite of test questions
2. Scores the accuracy of the retrieval
3. Scores the speed of retrieval
4. Scores the diversity of retrieval
5. Returns results for comparison

Usage:
    python -m qryopt.eval_rag_a5

"""

from datetime import datetime
import json
import os
import time
from dotenv import load_dotenv
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma

from .custom_retriever import retrieve
import argparse

load_dotenv()

# --- Configuration ---
DOCS_DIR = os.getenv("DOCS_DIR", "./docs")
CHROMA_DIR = os.getenv("CHROMA_DIR", "./chroma_db")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
CHAT_MODEL  = os.getenv("CHAT_MODEL",  "qwen2.5:14b")
RETRIEVER_K = int(os.getenv("RETRIEVER_K", "5"))
FAST_RETRIEVER_K = int(os.getenv("FAST_RETRIEVER_K", "8"))

A4_BASELINE_RELEVANCE = 0.4833
A4_BASELINE_LATENCY = 19.1   # ms, from your A4 notes

WARMUP_QUESTION = "Who created the RAG framework?"

# --- TEST SUITE: Ground Truth questions ---
OLD_TEST_QUESTIONS = [
    # --- Benchmark questions
    {
        "id": "bm1",
        "category": "Benchmark",
        "question": "Which model scored perfect on all three tests?",
        "expected_keywords": ["qwen2.5:14b", "perfect", "3/3"],
    },
    {
        "id": "bm2",
        "category": "Benchmark",
        "question": "What happened when DeepSeek tried the weather tool call?",
        "expected_keywords": ["DeepSeek", "proprietary", "token", "format", "fail"],
    },
    {
        "id": "bm3",
        "category": "Benchmark",
        "question": "How did Mistral fail on the quantum mechanics chat test?",
        "expected_keywords": ["Mistral", "invented", "tool", "hallucination"],
    },
    {
        "id": "bm4",
        "category": "Benchmark",
        "question": "What was Llama3.1:8b's weakness?",
        "expected_keywords": ["Llama3.1", "8b", "partial", "tool", "unsolicited", "advertise"],
    },
    {
        "id": "bm5",
        "category": "Benchmark",
        "question": "Was any external network traffic detected during testing?",
        "expected_keywords": ["no", "external", "traffic", "zero", "local"],
    },
    # RAG Category
    {
        "id": "rag1",
        "category": "RAG",
        "question": "What embedding model does the RAG tutorial recommend?",
        "expected_keywords": ["nomic-embed-text", "embedding"],
    },
    {
        "id": "rag2",
        "category": "RAG",
        "question": "What is the recommended chunk size and overlap?",
        "expected_keywords": ["1000", "200", "chunk", "overlap"],
    },
    {
        "id": "rag3",
        "category": "RAG",
        "question": "Why do we use RunnablePassthrough in the RAG chain?",
        "expected_keywords": ["RunnablePassthrough", "pass", "unchanged", "question", "flow"],
    },
    {
        "id": "rag4",
        "category": "RAG",
        "question": "What does format_docs do?",
        "expected_keywords": ["format_docs", "join", "documents", "chunks", "page_content"],
    },
    {
        "id": "rag5",
        "category": "RAG",
        "question": "How does ChromaDB persist data?",
        "expected_keywords": ["ChromaDB", "persist", "directory", "disk", "local"],
    },
    # Cross-category
    {
        "id": "cross1",
        "category": "Cross",
        "question": "What model is recommended for agents?",
        "expected_keywords": ["qwen2.5:14b"],
    },
    {
        "id": "cross2",
        "category": "Cross",
        "question": "What is nomic-embed-text used for?",
        "expected_keywords": ["nomic-embed-text", "embedding", "embedding model"],
    },
    # Negative tests (should say "no information")
    {
        "id": "neg1",
        "category": "Negative",
        "question": "What is the weather in Detroit?",
        "expected_keywords": ["don't have", "not in", "information"],
    },
    {
        "id": "neg2",
        "category": "Negative",
        "question": "Who won the Super Bowl?",
        "expected_keywords": ["don't have", "not in", "information"],
    },
]

# --- TEST SUITE: Ground Truth questions ---
TEST_QUESTIONS = [
    # --- Benchmark questions
    {
        "id": "bm1",
        "category": "Benchmark",
        "question": "Which model scored perfect on all three tests?",
        "expected_keywords": ["qwen2.5:14b", "perfect", "3/3"],
    },
    {
        "id": "bm2",
        "category": "Benchmark",
        "question": "What happened when DeepSeek tried the weather tool call?",
        "expected_keywords": ["DeepSeek", "proprietary", "token", "format", "fail"],
    },
    {
        "id": "bm3",
        "category": "Benchmark",
        "question": "How did Mistral fail on the quantum mechanics chat test?",
        "expected_keywords": ["Mistral", "invented", "tool", "hallucination"],
    },
    {
        "id": "bm4",
        "category": "Benchmark",
        "question": "What was Llama3.1:8b's weakness?",
        "expected_keywords": ["Llama3.1", "8b", "partial", "tool", "unsolicited", "advertising"],
    },
    {
        "id": "bm5",
        "category": "Benchmark",
        "question": "Was any external network traffic detected during testing?",
        "expected_keywords": ["no", "external", "traffic", "zero", "local"],
    },
    # RAG Category
    {
        "id": "rag1",
        "category": "RAG",
        "question": "What embedding model does the RAG tutorial recommend?",
        "expected_keywords": ["nomic-embed-text", "embedding"],
    },
    {
        "id": "rag2",
        "category": "RAG",
        "question": "What is the recommended chunk size and overlap?",
        "expected_keywords": ["1000", "200", "chunk", "overlap"],
    },
    {
        "id": "rag3",
        "category": "RAG",
        "question": "Why do we use RunnablePassthrough in the RAG chain?",
        "expected_keywords": ["RunnablePassthrough", "pass", "unchanged", "question", "flow"],
    },
    {
        "id": "rag4",
        "category": "RAG",
        "question": "What does format_docs do?",
        "expected_keywords": ["format_docs", "join", "documents", "chunks", "page_content"],
    },
    {
        "id": "rag5",
        "category": "RAG",
        "question": "How does ChromaDB persist data?",
        "expected_keywords": ["ChromaDB", "persist", "directory", "disk", "local"],
    },
    # Cross-category
    {
        "id": "cross1",
        "category": "Cross",
        "question": "What model is recommended for agents?",
        "expected_keywords": ["qwen2.5:14b"],
    },
    {
        "id": "cross2",
        "category": "Cross",
        "question": "What is nomic-embed-text used for?",
        "expected_keywords": ["nomic-embed-text", "embedding", "embedding model"],
    },
    # Negative tests (should say "no information")
    {
        "id": "neg1",
        "category": "Negative",
        "question": "What is the weather in Detroit?",
        "expected_keywords": ["don't have", "not in", "information"],
    },
    {
        "id": "neg2",
        "category": "Negative",
        "question": "Who won the Super Bowl?",
        "expected_keywords": ["don't have", "not in", "information"],
    },
    # --- Paraphrase: worded unlike the docs (added Oct 31, 2026)
    {
        "id": "para1",
        "category": "Paraphrase",
        "question": "Which small model was great at conversation but couldn't handle function calling?",
        "expected_keywords": ["phi3", "conversational", "structured tool use"],
    },
    {
        "id": "para2",
        "category": "Paraphrase",
        "question": "How do I stop my model from making things up when it answers from my files?",
        "expected_keywords": ["based only on", "hallucinat"],
    },
    {
        "id": "para3",
        "category": "Paraphrase",
        "question": "My chat history kept breaking when the chain returned a dictionary. What's the workaround?",
        "expected_keywords": ["runnablewithmessagehistory", "manage history manually"],
    },
    {
        "id": "para4",
        "category": "Paraphrase",
        "question": "Why couldn't I use dot access on the parser's result?",
        "expected_keywords": ["dot notation", "pydantic"],
    },
    {
        "id": "para5",
        "category": "Paraphrase",
        "question": "Is there a beefier option than the default vectorizer if I don't mind slower runs?",
        "expected_keywords": ["mxbai-embed-large", "richer embeddings"],
    },
    {
        "id": "para6",
        "category": "Paraphrase",
        "question": "One model's JSON was valid but still wouldn't parse. Why?",
        "expected_keywords": ["json.loads()", "conversational text"],
    },
    {
        "id": "para7",
        "category": "Paraphrase",
        "question": "If my answers come back poor, what should I tweak before swapping models?",
        "expected_keywords": ["chunk_size", "chunk_overlap", "before blaming the model"],
    },
    {
        "id": "para8",
        "category": "Paraphrase",
        "question": "How can I prove nothing leaves my laptop when I ask questions?",
        "expected_keywords": ["tcpdump", "mdns", "offline"],
    },
    # --- Vague: indirect questions (added Oct 31, 2026)
    {
        "id": "vague1",
        "category": "Vague",
        "question": "Which model should I avoid for agents, and what is it good for instead?",
        "expected_keywords": ["deepseek-coder", "code generation"],
    },
    {
        "id": "vague2",
        "category": "Vague",
        "question": "What happens to my question before the model ever sees it?",
        "expected_keywords": ["embeds", "top k", "format_docs()"],
    },
    {
        "id": "vague3",
        "category": "Vague",
        "question": "What kind of machine were the experiments run on?",
        "expected_keywords": ["18 gb", "apple silicon"],
    },
    # --- On-topic negatives: in the project's territory, not answered by the docs (added Oct 31, 2026)
    {
        "id": "neg3",
        "category": "Negative",
        "question": "How many tokens per second did qwen2.5:14b generate?",
        "expected_keywords": ["don't have", "not in", "information"],
    },
    {
        "id": "neg4",
        "category": "Negative",
        "question": "What was Gemma's score in the agent benchmark?",
        "expected_keywords": ["don't have", "not in", "information"],
    },
    {
        "id": "neg5",
        "category": "Negative",
        "question": "Which chunk size worked best with FAISS?",
        "expected_keywords": ["don't have", "not in", "information"],
    },
    {
        "id": "neg6",
        "category": "Negative",
        "question": "How long did indexing take for the tutorial documents?",
        "expected_keywords": ["don't have", "not in", "information"],
    },
    {
        "id": "neg7",
        "category": "Negative",
        "question": "How do I deploy the RAG app in Docker?",
        "expected_keywords": ["don't have", "not in", "information"],
    },
    {
        "id": "neg8",
        "category": "Negative",
        "question": "Which Ollama version first added tool-calling support?",
        "expected_keywords": ["don't have", "not in", "information"],
    },
]

def score_relevance(answer: str, expected_keywords: list) -> float:
    """
    Score relevance of answer based on expected keywords.
    Returns 0.0 (no match) to 1.0 (all keywords found).
    """
    answer_lower = answer.lower()
    matches = sum(1 for kw in expected_keywords if kw.lower() in answer_lower)
    return matches / len(expected_keywords) if expected_keywords else 0.0

def run_eval(fast: bool = False, smoke_test: bool = False, docs_dir: str = DOCS_DIR,
             chroma_dir: str = CHROMA_DIR,
             embed_model: str = EMBED_MODEL):
    """
    Run fast or full evaluation suite for a given chunk size.

    fast=True runs a fast evaluation with limited retrieval and no self-query.
    smoke_test=True runs a limited set of test questions for quick testing.
    docs_dir specifies the directory where documents are stored for RAG retrieval.
    chroma_dir specifies the directory where ChromaDB is persisted.
    embed_model specifies the embedding model to use for retrieval.

    
    Returns:
        dict: Evaluation results with two keys:

            - ``test_results`` (list[dict]): One entry per test case, with:
                - ``id`` (str): Test case identifier.
                - ``category`` (str): Category the test belongs to.
                - ``question`` (str): Query sent to the retriever.
                - ``relevance`` (float): Relevance score of the retrieved docs.
                - ``latency_ms`` (float): Retrieval time in milliseconds.
                - ``diversity`` (float): Diversity score of the retrieved docs.
                - ``retrieved_doc_count`` (int): Number of documents retrieved.

            - ``by_category`` (dict[str, dict]): Running totals keyed by
              category name. Divide each total by ``count`` to get averages.
              Each value has:
                - ``count`` (int): Number of tests in the category.
                - ``total_relevance`` (float): Sum of relevance scores.
                - ``total_latency`` (float): Sum of latencies in milliseconds.
                - ``total_diversity`` (float): Sum of diversity scores.

    Example:
        >>> results = run_eval(fast=True)
        >>> cat = results["by_category"]["RAG"]
        >>> avg_relevance = cat["total_relevance"] / cat["count"]

    """
    embeddings  = OllamaEmbeddings(model=embed_model)
    vectorstore = Chroma(persist_directory=chroma_dir, embedding_function=embeddings)
    llm = ChatOllama(model=CHAT_MODEL, temperature=0)
    rewrite_llm = ChatOllama(model=CHAT_MODEL, temperature=0.5)    

    print(f"RETREIVER_K-default={RETRIEVER_K}, fast={fast}, smoke_test={smoke_test}")
    print(f"\n{'='*80}")
    print(f"EVALUATION: ")
    print(f"{'='*80}\n")

    # Run Test questions
    results = {
        "test_results": [],
        "by_category": {}
    }

    print(f"{'ID':<6} {'Category': <12} {'Relevance': <12} {'Latency (ms)': <15} {'Question': <60}")
    print("-" * 110)

    questions = TEST_QUESTIONS[:3] if smoke_test else TEST_QUESTIONS
    for test in questions:
        question = test["question"]
        expected_kw = test["expected_keywords"]
        category = test["category"]

        # Time the retrieval
        start_time = time.perf_counter()
        use_self_query = False if fast else True
        expand = False if fast else True
        retrieved_docs,retrieved_misc_objs = retrieve(question=question, vectorstore=vectorstore, embeddings=embeddings,
                              llm=llm, rewrite_llm=rewrite_llm, use_self_query=use_self_query, expand=expand,
                              fetch_k=FAST_RETRIEVER_K if fast else RETRIEVER_K)
        distances = retrieved_misc_objs.get("distances", [])  # Extract distances from the returned dict
        retrieval_time = (time.perf_counter() - start_time) * 1000 # ms

        categories = {doc.metadata.get("category") for doc in retrieved_docs}
        diversity = len(categories)   # 1 = all same category, up to 3 = maximally diverse

        # Combine retrieved docs into answer for scoring
        answer = "\n".join(doc.page_content for doc in retrieved_docs)

        # Score relevance
        relevance = score_relevance(answer=answer, expected_keywords=expected_kw)

        # Record results
        result = {
            "id": test["id"],
            "category": category,
            "question": question,
            "relevance": relevance,
            "latency_ms": retrieval_time,
            "diversity": diversity,
            "retrieved_doc_count": len(retrieved_docs)
        }
        results["test_results"].append(result)

        # Track by category
        if category not in results["by_category"]:
            results["by_category"][category] = {"count": 0, "total_relevance": 0, "total_latency": 0, "total_diversity": 0}
        results["by_category"][category]["count"] += 1
        results["by_category"][category]["total_relevance"] += relevance
        results["by_category"][category]["total_latency"] += retrieval_time
        results["by_category"][category]["total_diversity"] += diversity

        # Print row
        rel_str = f"{relevance:.2f}"
        lat_str = f"{retrieval_time:.2f}"
        q_short = question[:57] + "..." if len(question) > 60 else question
        print(f"{test['id']:<6} {category:<12} {rel_str:<12} {lat_str:<15} {q_short:<60}")

    # Calculate summary stats
    print("\n" + "=" * 110)
    print("SUMMARY BY CATEGORY:")
    print("-" * 110)

    total_relevance = 0
    total_latency = 0
    total_diversity = 0
    total_tests = len(results["test_results"])

    for category in sorted(results["by_category"].keys()):
        cat_data = results["by_category"][category]
        avg_rel = cat_data["total_relevance"] / cat_data["count"]
        avg_lat = cat_data["total_latency"] / cat_data["count"]
        avg_div = cat_data["total_diversity"] / cat_data["count"]
        total_relevance += cat_data["total_relevance"]
        total_latency += cat_data["total_latency"]
        total_diversity += cat_data["total_diversity"]
        print(f"{category:<15} Count: {cat_data['count']:<3} Avg Relevance: {avg_rel:.3f}  Avg Latency: {avg_lat:.2f}ms  Avg Diversity: {avg_div:.2f}")

    # overall stats
    overall_relevance = total_relevance / total_tests
    overall_latency = total_latency / total_tests
    overall_diversity = total_diversity / total_tests

    print("-" * 110)
    print(f"{'OVERALL':<15} Total Tests: {total_tests:<3} Overall Relevance: {overall_relevance:.3f}  Overall Latency: {overall_latency:.2f}ms  Overall Diversity: {overall_diversity:.2f}")
    print("=" * 110 + "\n")

    results["overall_relevance"] = overall_relevance
    results["overall_latency"] = overall_latency
    results["overall_diversity"] = overall_diversity

    print("COMPARISON: A4 baseline vs A5 pipeline")
    print(f"  Relevance:  A4={A4_BASELINE_RELEVANCE:.4f}   A5={overall_relevance:.4f}   Δ={overall_relevance - A4_BASELINE_RELEVANCE:+.4f}")
    print(f"  Latency:    A4={A4_BASELINE_LATENCY:.1f}ms   A5={overall_latency:.1f}ms   Δ={overall_latency - A4_BASELINE_LATENCY:+.1f}ms")
    print(f"  Diversity:  A4=(n/a)          A5={overall_diversity:.2f}")
    return results


def run_eval_instrument(smoke_test: bool = False, docs_dir: str = DOCS_DIR,
             chroma_dir: str = CHROMA_DIR,
             embed_model: str = EMBED_MODEL):
    """
    Run every test question through three retrieval paths and record
    per-query metrics, as input for building a RAG router.

    Paths compared:
        - fast: no self-query filter, no query expansion,
          fetch_k=FAST_RETRIEVER_K.
        - mid:  no self-query filter, query expansion (3 rewrites + original),
          fetch_k=RETRIEVER_K. Differs from full only by the filter, so
          mid vs full isolates the filter's effect, and mid vs fast the
          rewrites' effect.
        - full: self-query metadata filter and query expansion,
          fetch_k=RETRIEVER_K.

    Before timing, each path runs once on WARMUP_QUESTION so model and
    embedding load time is not counted in the first query's latency.

    smoke_test=True runs only the first 3 test questions.
    docs_dir is currently unused; it is kept to match run_eval's signature.
    chroma_dir specifies the directory where ChromaDB is persisted.
    embed_model specifies the embedding model to use for retrieval.

    Side effects:
        - Prints a per-query line and a fast/mid/full summary. The average
          scores count only answerable queries (category != "Negative").
        - Writes one JSON line per query to
          ``rag_eval_instrument_results_<YYYYmmdd_HHMMSS>.jsonl`` in the
          current working directory.

    Returns:
        dict: Evaluation results with two keys:

            - ``test_results`` (list[dict]): One entry per test case, with:
                - ``query_id`` (str): Test case identifier.
                - ``category`` (str): Category the test belongs to.
                - ``question`` (str): Query sent to the retriever.
                - ``is_answerable`` (bool): False for "Negative" tests.
                - ``fast_chroma_filter`` (dict | None): Metadata filter used
                  on the fast path; always None (no self-query).
                - ``fast_distances`` (list[float]): Ascending vector distances
                  (lower = closer) of the candidates on the fast path, before
                  MMR selection. All measured from the original question.
                - ``fast_score`` (float): Keyword relevance score, 0.0 to 1.0.
                - ``fast_latency_ms`` (float): Fast retrieval time in ms.
                - ``mid_chroma_filter`` (dict | None): Always None (no
                  self-query).
                - ``mid_distances`` (list[float]): Ascending distances of the
                  fused candidates on the mid path, before MMR. Each value is
                  the chunk's distance to whichever query variant came
                  closest (same ruler caveat as ``full_distances``).
                - ``mid_score`` (float): Keyword relevance score, 0.0 to 1.0.
                - ``mid_latency_ms`` (float): Mid retrieval time in ms.
                - ``full_chroma_filter`` (dict | None): Filter extracted by
                  the self-query stage, e.g. {"category": "rag"}, or None
                  when no usable filter was extracted.
                - ``full_distances`` (list[float]): Ascending distances of
                  the fused candidates on the full path, before MMR. Each
                  value is the chunk's distance to whichever query variant
                  (original or rewrite) came closest, so these are not on
                  the same ruler as ``fast_distances``; do not compare the
                  two lists value-for-value.
                - ``full_score`` (float): Keyword relevance score, 0.0 to 1.0.
                - ``full_latency_ms`` (float): Full retrieval time in ms.

            - ``by_category`` (dict): Always empty; kept so the result has
              the same shape as run_eval's.

    Example:
        >>> results = run_eval_instrument(smoke_test=True)
        >>> row = results["test_results"][0]
        >>> row["mid_score"] - row["fast_score"]    # gain from the rewrites
        >>> row["full_score"] - row["mid_score"]    # gain (or loss) from the filter
    """
    embeddings  = OllamaEmbeddings(model=embed_model)
    vectorstore = Chroma(persist_directory=chroma_dir, embedding_function=embeddings)
    llm = ChatOllama(model=CHAT_MODEL, temperature=0)
    # rewrite_llm = ChatOllama(model=CHAT_MODEL, temperature=0.5)    
    rewrite_llm = ChatOllama(model=CHAT_MODEL, temperature=0)    

    print(f"RETRIEVER_K={RETRIEVER_K}, FAST_RETRIEVER_K={FAST_RETRIEVER_K}, CHROMA_DIR={chroma_dir}, smoke_test={smoke_test}")
    print(f"\n{'='*80}")
    print(f"EVALUATION: ")
    print(f"{'='*80}\n")

    # Run Test questions
    results = {
        "test_results": [],
        "by_category": {}
    }

    print("-" * 110)
    is_answerable_count = 0
    total_fast_score = 0
    total_mid_score = 0
    total_mid_bonus_score = 0
    total_full_score = 0

    # WARMUP: Run a warmup query to load the model and embeddings
    _ = retrieve(question=WARMUP_QUESTION, vectorstore=vectorstore, embeddings=embeddings,
                              llm=llm, rewrite_llm=rewrite_llm, use_self_query=False, expand=False,
                              fetch_k=FAST_RETRIEVER_K)
    _ = retrieve(question=WARMUP_QUESTION, vectorstore=vectorstore, embeddings=embeddings,
                              llm=llm, rewrite_llm=rewrite_llm, use_self_query=False, expand=True,
                              fetch_k=RETRIEVER_K)
    _ = retrieve(question=WARMUP_QUESTION, vectorstore=vectorstore, embeddings=embeddings,
                              llm=llm, rewrite_llm=rewrite_llm, use_self_query=True, expand=True,
                              fetch_k=RETRIEVER_K, filter_mode="bonus")
    _ = retrieve(question=WARMUP_QUESTION, vectorstore=vectorstore, embeddings=embeddings,
                              llm=llm, rewrite_llm=rewrite_llm, use_self_query=True, expand=True,
                              fetch_k=RETRIEVER_K)
    

    questions = TEST_QUESTIONS[:3] if smoke_test else TEST_QUESTIONS
    for test in questions:
        question = test["question"]
        expected_kw = test["expected_keywords"]
        category = test["category"]
        is_answerable = test["category"] != "Negative"
        is_answerable_count += 1 if is_answerable else 0

        # Time the retrieval - fast path
        start_time_fast = time.perf_counter()
        retrieved_docs_fast,retrieved_misc_objs = retrieve(question=question, vectorstore=vectorstore, embeddings=embeddings,
                              llm=llm, rewrite_llm=rewrite_llm, use_self_query=False, expand=False,
                              fetch_k=FAST_RETRIEVER_K)
        distances_fast = retrieved_misc_objs.get("distances", [])
        chroma_filter_fast = retrieved_misc_objs.get("chroma_filter", None) 
        retrieval_time_fast = (time.perf_counter() - start_time_fast) * 1000 # ms

        answer_fast = "\n".join(doc.page_content for doc in retrieved_docs_fast)
        fast_score = score_relevance(answer=answer_fast, expected_keywords=expected_kw)

        # Time the retrieval - mid path - excluding self-query but including expansion
        start_time_mid = time.perf_counter()
        retrieved_docs_mid,retrieved_misc_objs = retrieve(question=question, vectorstore=vectorstore, embeddings=embeddings,
                              llm=llm, rewrite_llm=rewrite_llm, use_self_query=False, expand=True,
                              fetch_k=RETRIEVER_K)
        distances_mid = retrieved_misc_objs.get("distances", [])    
        chroma_filter_mid = retrieved_misc_objs.get("chroma_filter", None)
        retrieval_time_mid = (time.perf_counter() - start_time_mid) * 1000 # ms

        answer_mid = "\n".join(doc.page_content for doc in retrieved_docs_mid)
        mid_score = score_relevance(answer=answer_mid, expected_keywords=expected_kw)

        # Time the retrieval - mid bonus path - including self-query but including expansion and filter_mode="bonus" to test the bonus filter
        start_time_mid_bonus = time.perf_counter()
        retrieved_docs_mid_bonus,retrieved_misc_objs = retrieve(question=question, vectorstore=vectorstore, embeddings=embeddings,
                              llm=llm, rewrite_llm=rewrite_llm, use_self_query=True, expand=True,
                              fetch_k=RETRIEVER_K, filter_mode="bonus")
        distances_mid_bonus = retrieved_misc_objs.get("distances", [])    
        chroma_filter_mid_bonus = retrieved_misc_objs.get("chroma_filter", None)
        retrieval_time_mid_bonus = (time.perf_counter() - start_time_mid_bonus) * 1000 # ms

        answer_mid_bonus = "\n".join(doc.page_content for doc in retrieved_docs_mid_bonus)
        mid_bonus_score = score_relevance(answer=answer_mid_bonus, expected_keywords=expected_kw)

        # Time the retrieval - full path
        start_time_full = time.perf_counter()
        retrieved_docs_full,retrieved_misc_objs = retrieve(question=question, vectorstore=vectorstore, embeddings=embeddings,
                              llm=llm, rewrite_llm=rewrite_llm, use_self_query=True, expand=True,
                              fetch_k=RETRIEVER_K)
        distances_full = retrieved_misc_objs.get("distances", [])
        chroma_filter_full = retrieved_misc_objs.get("chroma_filter", None)
        retrieval_time_full = (time.perf_counter() - start_time_full) * 1000 # ms

        categories = {doc.metadata.get("category") for doc in retrieved_docs_full}

        # Combine retrieved docs into answer for scoring
        answer_full = "\n".join(doc.page_content for doc in retrieved_docs_full)

        # Score relevance
        full_score = score_relevance(answer=answer_full, expected_keywords=expected_kw)

        # Record results
        result = {
            "query_id": test["id"],
            "category": category,
            "question": question,
            "is_answerable": is_answerable,
            "fast_chroma_filter": chroma_filter_fast,
            "fast_distances": distances_fast,
            "fast_score": fast_score,
            "fast_latency_ms": retrieval_time_fast,
            "mid_chroma_filter": chroma_filter_mid,
            "mid_distances": distances_mid,
            "mid_score": mid_score,
            "mid_latency_ms": retrieval_time_mid,
            "mid_bonus_chroma_filter": chroma_filter_mid_bonus,
            "mid_bonus_distances": distances_mid_bonus,
            "mid_bonus_score": mid_bonus_score,
            "mid_bonus_latency_ms": retrieval_time_mid_bonus,
            "full_chroma_filter": chroma_filter_full,
            "full_distances": distances_full,
            "full_score": full_score,
            "full_latency_ms": retrieval_time_full,
        }
        results["test_results"].append(result)
        total_fast_score += fast_score if is_answerable else 0
        total_mid_score += mid_score if is_answerable else 0
        total_mid_bonus_score += mid_bonus_score if is_answerable else 0
        total_full_score += full_score if is_answerable else 0
        print(f"{test['id']} {category} Fast={fast_score:.2f} ({retrieval_time_fast:.2f}ms)  Mid={mid_score:.2f} ({retrieval_time_mid:.2f}ms) MidBonus={mid_bonus_score:.2f} ({retrieval_time_mid_bonus:.2f}ms) Full={full_score:.2f} ({retrieval_time_full:.2f}ms) d0={distances_fast[0]:.2f}")    

    # Calculate summary stats
    print("\n" + "=" * 110)
    print("SUMMARY: Fast vs Mid vs Full retrieval")
    print("-" * 110)
    avg_fast_score = total_fast_score / is_answerable_count if is_answerable_count > 0 else 0
    avg_mid_score = total_mid_score / is_answerable_count if is_answerable_count > 0 else 0
    avg_mid_bonus_score = total_mid_bonus_score / is_answerable_count if is_answerable_count > 0 else 0
    avg_full_score = total_full_score / is_answerable_count if is_answerable_count > 0 else 0
    print(f"Total Answerable Queries: {is_answerable_count}")
    print(f"Average Fast Score: {avg_fast_score:.4f}")
    print(f"Average Mid Score: {avg_mid_score:.4f}")
    print(f"Average Mid Bonus Score: {avg_mid_bonus_score:.4f}")
    print(f"Average Full Score: {avg_full_score:.4f}")

    out_path = f"rag_eval_instrument_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl"

    with open(out_path, "w") as f:
        for row in results["test_results"]:
            f.write(json.dumps(row) + "\n")

    return results




def main():
    parser = argparse.ArgumentParser(description="Evaluate RAG retrieval accuracy and speed.")
    parser.add_argument("--fast", 
                        action="store_true",
                        help="Run fast evaluation (default: full evaluation)")
    parser.add_argument("--smoke", 
                        action="store_true",
                        help="Run smoke test evaluation (default: full evaluation)")
    parser.add_argument("--instrument", action="store_true", help="Run fast+full instrumentation and write JSONL")

    args = parser.parse_args()
    if args.instrument:
        return run_eval_instrument(smoke_test=args.smoke)
    return run_eval(fast=args.fast, smoke_test=args.smoke)


if __name__ == "__main__":
    main()


