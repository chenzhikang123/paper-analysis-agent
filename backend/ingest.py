import os
import fitz
import base64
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


def analyze_image_with_vlm(image_bytes: bytes, page_num: int) -> str:
    """调用Qwen3-VL分析图表内容"""
    try:
        img_base64 = base64.b64encode(image_bytes).decode("utf-8")
        response = client.chat.completions.create(
            model=VLM_MODEL,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{img_base64}"
                            }
                        },
                        {
                            "type": "text",
                            "text": """请详细描述这张论文图表，包含：
1. 图表类型（折线图/柱状图/架构图/流程图/对比表格等）
2. 图表标题或主题
3. 核心数据、趋势或结构
4. 关键数值、百分比或对比结论
5. 主要发现或结论
用中文回答，描述具体准确。如果不是图表（如公式、logo等），请简要说明。"""
                        }
                    ]
                }
            ],
            max_tokens=500
        )
        description = response.choices[0].message.content
        return f"[图表描述 · 第{page_num}页]\n{description}"
    except Exception as e:
        print(f"\n[VLM解析失败] 第{page_num}页：{e}")
        return ""


def extract_chunks_from_pdf(pdf_path: str, extract_images: bool = True) -> list:
    """提取PDF文字块和图表描述块"""
    doc = fitz.open(pdf_path)
    chunks = []
    filename = os.path.basename(pdf_path)
    total_pages = len(doc)
    text_count = 0
    image_count = 0

    for page_num in range(total_pages):
        print(f"  处理第{page_num+1}/{total_pages}页...", end="\r")
        page = doc[page_num]

        # 提取文字
        text = page.get_text("text")
        lines = [l.strip() for l in text.split("\n") if l.strip()]
        text = " ".join(lines)

        if len(text) >= 20:
            start = 0
            while start < len(text):
                end = start + CHUNK_SIZE
                chunk_text = text[start:end]
                if len(chunk_text) > 20:
                    chunks.append({
                        "text": chunk_text,
                        "page": page_num + 1,
                        "source": filename,
                        "type": "text"
                    })
                    text_count += 1
                start = end - CHUNK_OVERLAP

        # 提取图片并用VLM解析
        if extract_images:
            try:
                image_list = page.get_images(full=True)
                for img_info in image_list:
                    xref = img_info[0]
                    try:
                        base_image = doc.extract_image(xref)
                        image_bytes = base_image["image"]
                        img_w = base_image.get("width", 0)
                        img_h = base_image.get("height", 0)

                        # 过滤小图标
                        if len(image_bytes) < 5000 or img_w < 100 or img_h < 100:
                            continue

                        print(f"\n  [VLM] 解析第{page_num+1}页图片({img_w}x{img_h})...", end="")
                        description = analyze_image_with_vlm(image_bytes, page_num + 1)

                        if description:
                            chunks.append({
                                "text": description,
                                "page": page_num + 1,
                                "source": filename,
                                "type": "image"
                            })
                            image_count += 1
                            print(" 完成")

                    except Exception as e:
                        print(f"\n  [跳过图片] {e}")
                        continue
            except Exception as e:
                print(f"\n[页面图片提取失败] 第{page_num+1}页：{e}")

    doc.close()
    print(f"\n[解析完成] {filename}：文字块={text_count}，图表块={image_count}")
    return chunks


def ingest_pdf(pdf_path: str, extract_images: bool = True):
    """完整入库流程"""
    filename = os.path.basename(pdf_path)
    print(f"\n[入库开始] {filename}（图表解析：{'开启' if extract_images else '关闭'}）")

    chunks = extract_chunks_from_pdf(pdf_path, extract_images=extract_images)

    if not chunks:
        print(f"[警告] {filename} 未提取到有效内容")
        return

    print(f"[向量化] 共{len(chunks)}个块...")

    success = 0
    for i, chunk in enumerate(chunks):
        print(f"  进度：{i+1}/{len(chunks)}（{chunk['type']}）", end="\r")
        try:
            embedding = get_embedding(chunk["text"])
            doc_id = f"{filename}_p{chunk['page']}_{chunk['type']}_{i}"
            collection.upsert(
                ids=[doc_id],
                embeddings=[embedding],
                documents=[chunk["text"]],
                metadatas=[{
                    "page": chunk["page"],
                    "source": chunk["source"],
                    "type": chunk["type"]
                }]
            )
            success += 1
        except Exception as e:
            print(f"\n[跳过第{i+1}块] {e}")
            continue

    print(f"\n[入库完成] {filename}：成功{success}/{len(chunks)}块")


def list_ingested_sources() -> list:
    try:
        results = collection.get(include=["metadatas"])
        if not results["metadatas"]:
            return []
        return list(set(m["source"] for m in results["metadatas"]))
    except:
        return []


def get_source_stats(source: str) -> dict:
    try:
        results = collection.get(
            where={"source": {"$eq": source}},
            include=["metadatas"]
        )
        text_count = sum(1 for m in results["metadatas"] if m.get("type") == "text")
        image_count = sum(1 for m in results["metadatas"] if m.get("type") == "image")
        return {
            "source": source,
            "text_chunks": text_count,
            "image_chunks": image_count,
            "total": len(results["metadatas"])
        }
    except:
        return {"source": source, "text_chunks": 0, "image_chunks": 0, "total": 0}


if __name__ == "__main__":
    import sys
    no_image = "--no-image" in sys.argv
    test_pdf = os.path.join(UPLOAD_DIR, "test.pdf")
    if os.path.exists(test_pdf):
        ingest_pdf(test_pdf, extract_images=not no_image)
        sources = list_ingested_sources()
        for s in sources:
            stats = get_source_stats(s)
            print(f"{s}：文字={stats['text_chunks']}块，图表={stats['image_chunks']}块")
    else:
        print(f"请把PDF放到 {UPLOAD_DIR} 目录，命名为 test.pdf")