import os
import time
import json
import subprocess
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
        response = requests.post(
            url, json=payload, headers=headers, timeout=30
        )
        response.raise_for_status()
        results = response.json()["results"]
        ranked = sorted(
            results, key=lambda x: x["relevance_score"], reverse=True
        )
        log("Rerank", f"完成 Top{TOP_K_RERANK}", time.time() - t0)
        return [r["document"]["text"] for r in ranked]
    except Exception as e:
        log("Rerank", f"失败，原始顺序：{e}")
        return documents[:TOP_K_RERANK]


def _single_query(query: str, source_filter: list = None) -> tuple:
    try:
        t0 = time.time()
        query_embedding = get_embedding(query)

        where_filter = None
        if source_filter and len(source_filter) == 1:
            where_filter = {"source": {"$eq": source_filter[0]}}
        elif source_filter and len(source_filter) > 1:
            where_filter = {"source": {"$in": source_filter}}

        kwargs = dict(
            query_embeddings=[query_embedding],
            n_results=TOP_K_RETRIEVE,
            include=["documents", "metadatas"]
        )
        if where_filter:
            kwargs["where"] = where_filter

        results = collection.query(**kwargs)
        docs = results["documents"][0]
        metas = results["metadatas"][0]
        log("检索", f"'{query[:15]}' → {len(docs)}条", time.time() - t0)
        return docs, metas
    except Exception as e:
        log("检索", f"失败：{e}")
        return [], []


def _format_context(
    docs: list, metas: list, reranked_docs: list
) -> tuple[str, list]:
    """
    格式化检索结果
    返回：(context文字, image_files列表)
    """
    context_parts = []
    image_files = []

    for doc in reranked_docs:
        idx = docs.index(doc) if doc in docs else 0
        meta = metas[idx] if idx < len(metas) else {}
        page = meta.get("page", "?")
        source = meta.get("source", "未知")
        doc_type = meta.get("type", "text")
        image_file = meta.get("image_file", "")
        type_label = "图表" if doc_type == "image" else "文字"

        context_parts.append(
            f"[{source} · 第{page}页 · {type_label}]\n{doc}"
        )

        # 收集有效的图片文件名
        if doc_type == "image" and image_file:
            img_path = os.path.join(IMAGE_SAVE_DIR, image_file)
            if os.path.exists(img_path) and image_file not in image_files:
                image_files.append(image_file)

    return "\n\n---\n\n".join(context_parts), image_files


def rag_search_parallel(
    queries: list, source_filter: list = None
) -> tuple[str, list]:
    """
    并行检索，返回(context, image_files)
    """
    t0 = time.time()
    all_docs = []
    all_metas = []

    with ThreadPoolExecutor(max_workers=min(len(queries), 4)) as executor:
        futures = {
            executor.submit(_single_query, q, source_filter): q
            for q in queries
        }
        for future in as_completed(futures):
            docs, metas = future.result()
            for doc, meta in zip(docs, metas):
                if doc not in all_docs:
                    all_docs.append(doc)
                    all_metas.append(meta)

    log(
        "并行检索",
        f"{len(queries)}个query，去重后{len(all_docs)}条",
        time.time() - t0
    )

    if not all_docs:
        return "未找到相关内容", []

    reranked_docs = rerank(queries[0], all_docs)
    return _format_context(all_docs, all_metas, reranked_docs)


def rag_search_multi_paper_parallel(
    queries: list, paper_names: list
) -> tuple[dict, dict]:
    """
    多论文并行检索
    返回：(compare_contexts字典, compare_images字典)
    """
    t0 = time.time()
    contexts = {}
    images = {}

    def search_one_paper(paper: str) -> tuple:
        context, image_files = rag_search_parallel(
            queries, source_filter=[paper]
        )
        return paper, context, image_files

    with ThreadPoolExecutor(
        max_workers=min(len(paper_names), 4)
    ) as executor:
        futures = {
            executor.submit(search_one_paper, paper): paper
            for paper in paper_names
        }
        for future in as_completed(futures):
            paper, context, image_files = future.result()
            contexts[paper] = context
            images[paper] = image_files

    log("多论文并行检索", f"{len(paper_names)}篇完成", time.time() - t0)
    return contexts, images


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
    log("LLM", f"返回{len(result)}字", time.time() - t0)
    return result


def get_all_sources() -> list:
    try:
        results = collection.get(include=["metadatas"])
        if not results["metadatas"]:
            return []
        return sorted(list(set(
            m["source"] for m in results["metadatas"]
        )))
    except:
        return []


def get_source_stats(source: str) -> dict:
    try:
        results = collection.get(
            where={"source": {"$eq": source}},
            include=["metadatas"]
        )
        text_count = sum(
            1 for m in results["metadatas"] if m.get("type") == "text"
        )
        image_count = sum(
            1 for m in results["metadatas"] if m.get("type") == "image"
        )
        return {
            "source": source,
            "text_chunks": text_count,
            "image_chunks": image_count,
            "total": len(results["metadatas"])
        }
    except:
        return {
            "source": source,
            "text_chunks": 0,
            "image_chunks": 0,
            "total": 0
        }


# ==================== MCP工具调用 ====================

MCP_SERVER_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "mcp_server.py"
)


def call_mcp_tool(tool_name: str, arguments: dict) -> str:
    try:
        init_request = json.dumps({
            "jsonrpc": "2.0",
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "agent", "version": "1.0"}
            },
            "id": 0
        })

        tool_request = json.dumps({
            "jsonrpc": "2.0",
            "method": "tools/call",
            "params": {"name": tool_name, "arguments": arguments},
            "id": 1
        })

        input_data = init_request + "\n" + tool_request + "\n"

        result = subprocess.run(
            ["python", MCP_SERVER_PATH],
            input=input_data,
            capture_output=True,
            text=True,
            timeout=60,
            encoding="utf-8",
            errors="replace"
        )

        if result.stdout:
            lines = [
                l.strip()
                for l in result.stdout.strip().split("\n")
                if l.strip()
            ]
            for line in reversed(lines):
                try:
                    response = json.loads(line)
                    if response.get("id") == 1:
                        content = (
                            response.get("result", {}).get("content", [])
                        )
                        if content:
                            return content[0].get("text", "")
                except:
                    continue

        return "MCP工具调用无返回"

    except subprocess.TimeoutExpired:
        return "MCP工具调用超时"
    except Exception as e:
        log("MCP", f"调用失败：{e}")
        return f"MCP调用失败：{str(e)}"


def web_search_via_mcp(query: str, max_results: int = 3) -> str:
    """直接调用搜索，不走MCP子进程"""
    t0 = time.time()

    try:
        from ddgs import DDGS
        results = []
        with DDGS(timeout=10, proxy=None) as ddgs:
            search_results = list(ddgs.text(
                query, max_results=max_results
            ))
        for i, r in enumerate(search_results, 1):
            results.append(
                f"[结果{i}] {r.get('title', '无标题')}\n"
                f"来源：{r.get('href', '')}\n"
                f"摘要：{r.get('body', '')[:300]}"
            )
        if results:
            text = f"搜索：{query}\n\n" + "\n\n---\n\n".join(results)
            log("搜索", f"成功，{len(results)}条结果", time.time() - t0)
            return text
        else:
            log("搜索", "无结果", time.time() - t0)
            return f"搜索'{query}'未找到结果"
    except Exception as e:
        log("搜索", f"失败：{e}", time.time() - t0)
        return f"联网搜索暂时不可用，已基于知识库内容分析"

def get_stats_via_mcp(paper_name: str = None) -> str:
    args = {"paper_name": paper_name} if paper_name else {}
    return call_mcp_tool("get_paper_stats", args)


def calculate_via_mcp(expression: str) -> str:
    return call_mcp_tool("calculate", {"expression": expression})