import os
import time
import requests
import chromadb
from concurrent.futures import ThreadPoolExecutor, as_completed
from openai import OpenAI
from config import *

client = OpenAI(
    api_key=SILICONFLOW_API_KEY,
    base_url=SILICONFLOW_BASE_URL
)

os.makedirs(CHROMA_PATH, exist_ok=True)
chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
collection = chroma_client.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"}
)


def log(tag: str, msg: str, elapsed: float = None):
    t = time.strftime("%H:%M:%S")
    elapsed_str = f" ({elapsed:.1f}s)" if elapsed is not None else ""
    print(f"[{t}] [{tag}]{elapsed_str} {msg}")


def get_embedding(text: str) -> list:
    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=text
    )
    return response.data[0].embedding


def rerank(query: str, documents: list) -> list:
    url = f"{SILICONFLOW_BASE_URL}/rerank"
    headers = {
        "Authorization": f"Bearer {SILICONFLOW_API_KEY}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": RERANKER_MODEL,
        "query": query,
        "documents": documents,
        "top_n": TOP_K_RERANK,
        "return_documents": True
    }
    try:
        t0 = time.time()
        response = requests.post(url, json=payload, headers=headers, timeout=30)
        response.raise_for_status()
        results = response.json()["results"]
        ranked = sorted(results, key=lambda x: x["relevance_score"], reverse=True)
        log("Rerank", f"完成，Top{TOP_K_RERANK}已筛出", time.time() - t0)
        return [r["document"]["text"] for r in ranked]
    except Exception as e:
        log("Rerank", f"失败，使用原始顺序：{e}")
        return documents[:TOP_K_RERANK]


def _single_query(query: str, source_filter: list = None) -> tuple:
    """
    单次向量检索，返回(docs, metas)
    内部函数，供并行调用
    """
    try:
        t0 = time.time()
        query_embedding = get_embedding(query)

        where_filter = None
        if source_filter and len(source_filter) == 1:
            where_filter = {"source": {"$eq": source_filter[0]}}
        elif source_filter and len(source_filter) > 1:
            where_filter = {"source": {"$in": source_filter}}

        if where_filter:
            results = collection.query(
                query_embeddings=[query_embedding],
                n_results=TOP_K_RETRIEVE,
                where=where_filter,
                include=["documents", "metadatas"]
            )
        else:
            results = collection.query(
                query_embeddings=[query_embedding],
                n_results=TOP_K_RETRIEVE,
                include=["documents", "metadatas"]
            )

        docs = results["documents"][0]
        metas = results["metadatas"][0]
        log("检索", f"'{query[:20]}...' → {len(docs)}条", time.time() - t0)
        return docs, metas
    except Exception as e:
        log("检索", f"失败：{e}")
        return [], []


def rag_search(query: str, source_filter: list = None) -> str:
    """单个query的完整RAG检索：向量召回 → Rerank"""
    docs, metas = _single_query(query, source_filter)

    if not docs:
        return "未找到相关内容"

    reranked_docs = rerank(query, docs)

    context_parts = []
    for doc in reranked_docs:
        idx = docs.index(doc) if doc in docs else 0
        meta = metas[idx] if idx < len(metas) else {}
        page = meta.get("page", "?")
        source = meta.get("source", "未知")
        context_parts.append(f"[{source} · 第{page}页]\n{doc}")

    return "\n\n---\n\n".join(context_parts)


def rag_search_parallel(queries: list, source_filter: list = None) -> str:
    """
    多个query并行检索，合并去重后Rerank
    比串行检索快2-3倍
    """
    t0 = time.time()
    all_docs = []
    all_metas = []

    # 并行执行所有query的embedding+检索
    with ThreadPoolExecutor(max_workers=min(len(queries), 4)) as executor:
        futures = {
            executor.submit(_single_query, q, source_filter): q
            for q in queries
        }
        for future in as_completed(futures):
            docs, metas = future.result()
            for doc, meta in zip(docs, metas):
                # 简单去重：相同内容不重复加入
                if doc not in all_docs:
                    all_docs.append(doc)
                    all_metas.append(meta)

    log("并行检索", f"{len(queries)}个query完成，去重后{len(all_docs)}条", time.time() - t0)

    if not all_docs:
        return "未找到相关内容"

    # 用第一个query作为rerank的query（最接近用户原始意图）
    reranked_docs = rerank(queries[0], all_docs)

    context_parts = []
    for doc in reranked_docs:
        idx = all_docs.index(doc) if doc in all_docs else 0
        meta = all_metas[idx] if idx < len(all_metas) else {}
        page = meta.get("page", "?")
        source = meta.get("source", "未知")
        context_parts.append(f"[{source} · 第{page}页]\n{doc}")

    return "\n\n---\n\n".join(context_parts)


def rag_search_multi_paper_parallel(queries: list, paper_names: list) -> dict:
    """
    对比模式：多篇论文并行检索
    每篇论文用所有query并行检索，论文之间也并行
    """
    t0 = time.time()
    results = {}

    def search_one_paper(paper: str) -> tuple:
        context = rag_search_parallel(queries, source_filter=[paper])
        return paper, context

    with ThreadPoolExecutor(max_workers=min(len(paper_names), 4)) as executor:
        futures = {
            executor.submit(search_one_paper, paper): paper
            for paper in paper_names
        }
        for future in as_completed(futures):
            paper, context = future.result()
            results[paper] = context

    log("多论文并行检索", f"{len(paper_names)}篇论文检索完成", time.time() - t0)
    return results


def llm_call(system_prompt: str, user_prompt: str) -> str:
    t0 = time.time()
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=LLM_TEMPERATURE,
        extra_body={"enable_thinking": False}
    )
    result = response.choices[0].message.content
    log("LLM", f"调用完成，返回{len(result)}字", time.time() - t0)
    return result


def get_all_sources() -> list:
    try:
        results = collection.get(include=["metadatas"])
        if not results["metadatas"]:
            return []
        return sorted(list(set(m["source"] for m in results["metadatas"])))
    except:
        return []