import os
import fitz
import chromadb
from openai import OpenAI
from config import *

client = OpenAI(
    api_key=SILICONFLOW_API_KEY,
    base_url=SILICONFLOW_BASE_URL
)

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(CHROMA_PATH, exist_ok=True)

chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
collection = chroma_client.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"}
)


def get_embedding(text: str) -> list:
    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=text
    )
    return response.data[0].embedding


def extract_chunks_from_pdf(pdf_path: str) -> list:
    doc = fitz.open(pdf_path)
    chunks = []
    filename = os.path.basename(pdf_path)

    for page_num in range(len(doc)):
        page = doc[page_num]
        text = page.get_text("text")
        lines = [l.strip() for l in text.split("\n") if l.strip()]
        text = " ".join(lines)

        if len(text) < 20:
            continue

        start = 0
        while start < len(text):
            end = start + CHUNK_SIZE
            chunk_text = text[start:end]
            if len(chunk_text) > 20:
                chunks.append({
                    "text": chunk_text,
                    "page": page_num + 1,
                    "source": filename
                })
            start = end - CHUNK_OVERLAP

    doc.close()
    print(f"[解析完成] {filename}：共 {len(chunks)} 个块")
    return chunks


def ingest_pdf(pdf_path: str):
    filename = os.path.basename(pdf_path)
    chunks = extract_chunks_from_pdf(pdf_path)

    if not chunks:
        print(f"[警告] {filename} 未提取到有效内容")
        return

    print(f"[入库开始] 共 {len(chunks)} 个块，正在向量化...")

    for i, chunk in enumerate(chunks):
        print(f"  进度：{i+1}/{len(chunks)}", end="\r")
        try:
            embedding = get_embedding(chunk["text"])
            doc_id = f"{filename}_p{chunk['page']}_c{i}"
            collection.upsert(
                ids=[doc_id],
                embeddings=[embedding],
                documents=[chunk["text"]],
                metadatas=[{
                    "page": chunk["page"],
                    "source": chunk["source"]
                }]
            )
        except Exception as e:
            print(f"\n[跳过第{i+1}块] {e}")
            continue

    print(f"\n[入库完成] {filename}")


def list_ingested_sources() -> list:
    try:
        results = collection.get(include=["metadatas"])
        if not results["metadatas"]:
            return []
        return list(set(m["source"] for m in results["metadatas"]))
    except:
        return []


if __name__ == "__main__":
    test_pdf = os.path.join(UPLOAD_DIR, "test.pdf")
    if os.path.exists(test_pdf):
        ingest_pdf(test_pdf)
        print(f"已入库：{list_ingested_sources()}")
    else:
        print(f"请把PDF放到 {UPLOAD_DIR} 目录，命名为 test.pdf")