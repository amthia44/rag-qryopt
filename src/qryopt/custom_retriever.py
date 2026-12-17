"""
custom_retriever.py — Based on a user's query leverages an oss LLM to attach metadata info and
document descriptions of the RAG docs to the query adding context to the prompt

Usage:
    python -m qryopt.custom_retriever
"""

from langchain_classic.chains.query_constructor.schema import AttributeInfo
from langchain_classic.retrievers.self_query.base import SelfQueryRetriever
from langchain_core.documents import Document

from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_core.output_parsers import StrOutputParser
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate

from langchain_core.structured_query import Comparator, Comparison

from langchain_community.vectorstores.utils import maximal_marginal_relevance

import numpy as np

import os
from dotenv import load_dotenv

load_dotenv()
 
CHROMA_DIR  = os.getenv("CHROMA_DIR",  "./chroma_db")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
CHAT_MODEL  = os.getenv("CHAT_MODEL",  "qwen2.5:14b")
RETRIEVER_K = int(os.getenv("RETRIEVER_K", "5"))
DOC_CONTENTS = "Technical tutorials and notes on running local open-source LLMs, covering RAG, LangChain, Ollama, and benchmarks of models like Qwen and Llama."
ATTRIBUTE_NAME = "category"
ATTRIBUTE_TYPE = "string"
ATTRIBUTE_DESC = "This is the topic/subject area of the document, and it is one of: rag(Retrieval-Augmented Generation), langchain(python oss framework for LLM), benchmarks(benchmarking that was done on some oss LLM), ollama(tool used for interacting with oss LLM)"

# Stage 1: Provide a SelfQueryRetriever capable of metadata retrieval from user query
# def build_custom_retriever(chroma_dir: str = CHROMA_DIR, embed_model: str = EMBED_MODEL,
#                     chat_model: str = CHAT_MODEL, doc_contents: str = DOC_CONTENTS,
#                     attr_name: str = ATTRIBUTE_NAME, attr_type: str = ATTRIBUTE_TYPE, 
#                     attr_desc: str = ATTRIBUTE_DESC) -> SelfQueryRetriever: 
def build_custom_retriever(vectorstore: Chroma = None, 
                    llm: ChatOllama = None, doc_contents: str = DOC_CONTENTS,
                    attr_name: str = ATTRIBUTE_NAME, attr_type: str = ATTRIBUTE_TYPE, 
                    attr_desc: str = ATTRIBUTE_DESC) -> SelfQueryRetriever: 
    # llm = ChatOllama(model=chat_model, temperature=0)
    # embeddings  = OllamaEmbeddings(model=embed_model)
    # vectorstore = Chroma(persist_directory=chroma_dir, embedding_function=embeddings)
    attributeInfo = AttributeInfo(name=attr_name, type=attr_type, description=attr_desc)
    metadata_field_info = [attributeInfo]
    selfQueryRetriever = SelfQueryRetriever.from_llm(llm=llm, vectorstore=vectorstore, 
                                                     document_contents=doc_contents, metadata_field_info=metadata_field_info)
    return selfQueryRetriever


# Stage 2a: Using LLM, build three more queries that are semantically same but diverse from user query
#                  Ensure you send back the three new queries along with the original query back to orchestrstor
def expand_queries(question: str, llm: ChatOllama) -> list[str]:
    variants = []
    # 1. Define the prompt
    prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a helpful assistant. Rewrite the question in 3 different ways. Return ONLY the 3 rewrites, one per line, no numbering, no extra text. Be concise"),
            ("human", "{question}")
        ])

    # 2. Define the chain using the pipe operator
    chain = prompt | llm | StrOutputParser()

    # 3. Invoke it
    response = chain.invoke({"question": question})

    variants = [v.strip() for v in response.split('\n') if v.strip()]
    variants.append(question)
    return variants

# Stage 2b-H: Reduce a Bonus value from the distance score to provide a bonus for docs that match the chroma_filter
def apply_chroma_filter_bonus(scored_results: list[tuple[Document, float]], chroma_filter_category: str | None) -> list[tuple[Document, float]]:
    BONUS = 0.05
    if chroma_filter_category:
        scored_results = [(doc, distance - BONUS if doc.metadata.get("category") == chroma_filter_category else distance) for doc, distance in scored_results ]
    return scored_results

# Stage 2b: Use the vectorstore similarity search to provide the search results with SCORING
# def get_score_results(questions: list[str], chroma_filter : str, chroma_dir: str, embed_model: str ) -> list[tuple[Document, float]]:
def get_score_results(questions: list[str], chroma_filter : dict | None, 
                      vectorstore: Chroma,
                       retriever_k: int | None = None,
                        filter_mode: str = "hard") -> list[tuple[Document, float]]:
    scored_results = []
    results = []
    retriever_k = retriever_k if retriever_k is not None else RETRIEVER_K
    chroma_filter_category = chroma_filter.get("category", None) if chroma_filter is not None else None

    for q in (questions or []):
        if filter_mode == "bonus":
            results = apply_chroma_filter_bonus(vectorstore.similarity_search_with_score(q, k=2*retriever_k, filter=None), chroma_filter_category)
            results = sorted(results, key=lambda x: x[1])[:retriever_k]
        elif filter_mode == "union":
            results = vectorstore.similarity_search_with_score(q, k=retriever_k, filter=chroma_filter)
            nofilter_results = vectorstore.similarity_search_with_score(q, k=retriever_k, filter=None)
            results.extend(nofilter_results)
        else:
            results = vectorstore.similarity_search_with_score(q, k=retriever_k, filter=chroma_filter)
        scored_results.extend(results)
    return scored_results

# Stage 3: Delete duplicates and fuse the scored results
def fuse_dedup(scored_results: list[tuple[Document, float]]) -> list[tuple[Document, float]]:
    best = {}                          # key: doc.id, value: (Document, distance)
    for doc, distance in scored_results:
        key = doc.id
        if key not in best or distance < best[key][1]:
            best[key] = (doc, distance)
    return list(best.values())

# Stage 4: Use MMR (Max marginal relevance) to re-rank the top diverse outputs
def get_mmr_rankings(question: str, dedup_results: list[tuple[Document, float]], vectorstore: Chroma,
                     embeddings: OllamaEmbeddings) -> list[int]:  
    ids = [doc.id for doc, dist in dedup_results]
    collections = vectorstore._collection
    raw = collections.get(ids=ids, include=["embeddings"])
    id_to_vec = dict(zip(raw["ids"], raw["embeddings"]))
    candidate_embeddings = [id_to_vec[doc.id] for doc, dist in dedup_results]
    query_embedding = np.array(embeddings.embed_query(question))
    retriever_k = min(3, len(candidate_embeddings))
    return maximal_marginal_relevance(query_embedding=query_embedding, embedding_list=candidate_embeddings,
                                    #   lambda_mult=0.8, k=retriever_k)
                                      lambda_mult=0.6, k=retriever_k)

################################################################################################
# Orchestrator: The function that will be called by other classes to leverage this pipeline
#       The Orchestrator goes thru 4 stages to filter the list of RAG documents to
#       be forwarded to the caller of this function.
#       The Stages are:
#           1. Here we build a SelfQueryRetriever 
#               - This can be used to extract the catalog metadata that the 
#                 user question belongs to
#           2. This stage is subdivided into Stage 2a and 2b
#                2a. From the user's question, we create three more queries that is similar
#                    and diverse to what the user is asking to provide better responses
#                2b. Use the 4 queries (orig + 3 new) to search and on docs and get 
#                    results with scores for the search results
#           3. Dedup the scored results and remove duplicates from results 
#           4. Use Max_marginal_relevance(MMR) utility to assign diversity rankings to 
#               the above deduped results
#         Based on the MMR diversity rankings send the ordered selected documents to the caller
################################################################################################
def retrieve(question: str, vectorstore: Chroma, embeddings: OllamaEmbeddings,
            llm: ChatOllama, rewrite_llm: ChatOllama,
            use_self_query: bool = True, expand: bool = True,
            fetch_k: int = RETRIEVER_K,
            filter_mode: str = "hard"
            ) -> tuple[list[Document], dict]:
    chroma_filter = None # Soft fallback
    if use_self_query:
        # Stage 1: Retrieve the SelfQueryRetriever
        retriever = build_custom_retriever(vectorstore=vectorstore, llm=llm)

        # docs = retriever.invoke(question) # NOTE: Showing but not using this to show its like any other retriever

        # Extract the attribute and value into chroma_filter before proceeding to Stage 2
        structured = retriever.query_constructor.invoke({"query": question})

        if isinstance(structured.filter, Comparison) and structured.filter.comparator == Comparator.EQ:
            chroma_filter = {structured.filter.attribute: structured.filter.value}
                
    # Stage 2a: Expand queries and add the new and original questions to variants
    variants = expand_queries(question=question, llm=rewrite_llm) if expand else [question]

    # Stage 2b: Get the scored search results on all questions in the variants
    scored_results = get_score_results(variants, chroma_filter, vectorstore, retriever_k=fetch_k, filter_mode=filter_mode)

    # Stage 3: dedup and fuse the scored results into dedup_results
    dedup_results = fuse_dedup(scored_results) 

    # Stage 4: Assign MMR rankings to the dedup results - May drop some of the results completely
    mmr_rankings = get_mmr_rankings(question=question, dedup_results=dedup_results,
                                    vectorstore=vectorstore, embeddings=embeddings)

    # Using the MMR extract the final ordered search results to send to caller
    final_docs = [dedup_results[i][0] for i in mmr_rankings]
    # return final_docs, sorted(d for _, d in dedup_results)
    sorted_distances = sorted(d for _, d in dedup_results)
    return final_docs, {"distances": sorted_distances, "chroma_filter": chroma_filter}


# Utility function for separating outputs across pipeline
def print_sep():
    print("=" * 120)

# Utility function for separating outputs within one process in the pipeline
def print_spl_sep():
    print("*" * 60)

# main - Currently acting as Orchestrator - will change roles before UAT and certainly before PROD move
def main():
    embeddings  = OllamaEmbeddings(model=EMBED_MODEL)
    vectorstore = Chroma(persist_directory=CHROMA_DIR, embedding_function=embeddings)
    llm = ChatOllama(model=CHAT_MODEL, temperature=0)
    rewrite_llm = ChatOllama(model=CHAT_MODEL, temperature=0.5) # temperature setting is right for rewrite job
    
    question = "How does chunking work in RAG?"

    final_docs, _ = retrieve(question=question, vectorstore=vectorstore, embeddings=embeddings,
                          llm=llm, rewrite_llm=rewrite_llm)
    i = 0
    for doc in final_docs:
        i += 1
        print_spl_sep()
        print(f"              Search Rank = {i}")
        print_spl_sep()
        print(doc.page_content)

if __name__ == "__main__":
    main()



