import os
import fitz
import base64
import hashlib
import chromadb
from openai import OpenAI
from concurrent.futures import ThreadPoolExecutor, as_completed
from config import *

client = OpenAI(
    api_key=SILICONFLOW_API_KEY,
    base_url=SILICONFLOW_BASE_URL
)

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(CHROMA_PATH, exist_ok=True)
os.makedirs(IMAGE_SAVE_DIR, exist_ok=True)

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


def save_image(
    image_bytes: bytes,
    filename: str,
    page_num: int,
    img_index: int
) -> str:
    """保存图片到本地，返回图片文件名"""
    base = os.path.splitext(filename)[0]
    img_filename = f"{base}_p{page_num}_i{img_index}.png"
    img_path = os.path.join(IMAGE_SAVE_DIR, img_filename)
    with open(img_path, "wb") as f:
        f.write(image_bytes)
    return img_filename


def analyze_image_with_vlm(
    image_bytes: bytes,
    page_num: int,
    img_index: int,
    filename: str
) -> dict:
    """
    调用Qwen3-VL分析图表，同时保存图片
    返回：{"description": str, "image_file": str}
    """
    try:
        img_filename = save_image(image_bytes, filename, page_num, img_index)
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
        return {
            "description": f"[图表描述 · 第{page_num}页]\n{description}",
            "image_file": img_filename
        }

    except Exception as e:
        print(f"\n[VLM解析失败] 第{page_num}页图片{img_index}：{e}")
        return {"description": "", "image_file": ""}


def is_valid_image(image_bytes: bytes, img_w: int, img_h: int) -> bool:
    """
    判断图片是否值得用VLM解析
    过滤掉：太小的图标、细长的分割线、重复图片
    """
    # 字节数过小
    if len(image_bytes) < IMAGE_MIN_BYTES:
        return False

    # 像素太小
    if img_w < 150 or img_h < 150:
        return False

    # 面积过小
    if img_w * img_h < IMAGE_MIN_AREA:
        return False

    # 宽高比过大（细长的分割线、箭头等）
    ratio = max(img_w, img_h) / max(min(img_w, img_h), 1)
    if ratio > IMAGE_MAX_RATIO:
        return False

    return True


def extract_chunks_from_pdf(
    pdf_path: str,
    extract_images: bool = True
) -> list:
    """提取PDF文字块和图表块，图片并行处理+哈希去重"""
    doc = fitz.open(pdf_path)
    chunks = []
    filename = os.path.basename(pdf_path)
    total_pages = len(doc)
    text_count = 0

    # 收集所有图片任务
    image_tasks = []
    processed_hashes = set()  # 哈希去重

    for page_num in range(total_pages):
        print(f"  扫描第{page_num+1}/{total_pages}页...", end="\r")
        page = doc[page_num]

        # ===== 提取文字 =====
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
                        "type": "text",
                        "image_file": ""
                    })
                    text_count += 1
                start = end - CHUNK_OVERLAP

        # ===== 收集图片 =====
        if extract_images:
            try:
                image_list = page.get_images(full=True)
                for img_index, img_info in enumerate(image_list):
                    xref = img_info[0]
                    try:
                        base_image = doc.extract_image(xref)
                        image_bytes = base_image["image"]
                        img_w = base_image.get("width", 0)
                        img_h = base_image.get("height", 0)

                        # 过滤无效图片
                        if not is_valid_image(image_bytes, img_w, img_h):
                            continue

                        # 哈希去重：同一张图在PDF里可能被多次引用
                        img_hash = hashlib.md5(image_bytes).hexdigest()
                        if img_hash in processed_hashes:
                            continue
                        processed_hashes.add(img_hash)

                        image_tasks.append({
                            "image_bytes": image_bytes,
                            "page_num": page_num + 1,
                            "img_index": img_index,
                            "filename": filename,
                            "img_w": img_w,
                            "img_h": img_h
                        })

                    except Exception:
                        continue
            except Exception as e:
                print(f"\n[页面图片提取失败] 第{page_num+1}页：{e}")

    doc.close()
    print(
        f"\n  文字块={text_count}，"
        f"有效图片={len(image_tasks)}张"
        f"（已过滤重复/小图）"
    )

    # ===== 并行处理图片 =====
    if image_tasks:
        print(
            f"[并行VLM] {len(image_tasks)}张图片，"
            f"{VLM_PARALLEL_WORKERS}线程并行处理..."
        )
        image_count = 0

        with ThreadPoolExecutor(
            max_workers=VLM_PARALLEL_WORKERS
        ) as executor:
            futures = {}
            for task in image_tasks:
                future = executor.submit(
                    analyze_image_with_vlm,
                    task["image_bytes"],
                    task["page_num"],
                    task["img_index"],
                    task["filename"]
                )
                futures[future] = task

            for i, future in enumerate(as_completed(futures)):
                task = futures[future]
                print(
                    f"  图片进度：{i+1}/{len(image_tasks)} "
                    f"(第{task['page_num']}页 "
                    f"{task['img_w']}x{task['img_h']})",
                    end="\r"
                )
                try:
                    result = future.result()
                    if result["description"]:
                        chunks.append({
                            "text": result["description"],
                            "page": task["page_num"],
                            "source": filename,
                            "type": "image",
                            "image_file": result["image_file"]
                        })
                        image_count += 1
                except Exception as e:
                    print(f"\n  [跳过图片] {e}")

        print(
            f"\n[VLM完成] 成功解析{image_count}/{len(image_tasks)}张"
        )

    print(
        f"[解析完成] {filename}："
        f"文字块={text_count}，"
        f"图表块={len([c for c in chunks if c['type']=='image'])}"
    )
    return chunks


def ingest_pdf(pdf_path: str, extract_images: bool = True):
    """完整入库流程"""
    filename = os.path.basename(pdf_path)
    print(
        f"\n[入库开始] {filename}"
        f"（图表解析：{'开启' if extract_images else '关闭'}，"
        f"并行线程：{VLM_PARALLEL_WORKERS}）"
    )

    chunks = extract_chunks_from_pdf(
        pdf_path, extract_images=extract_images
    )

    if not chunks:
        print(f"[警告] {filename} 未提取到有效内容")
        return

    print(f"[向量化] 共{len(chunks)}个块...")
    success = 0

    for i, chunk in enumerate(chunks):
        print(f"  进度：{i+1}/{len(chunks)}", end="\r")
        try:
            embedding = get_embedding(chunk["text"])
            doc_id = (
                f"{filename}_p{chunk['page']}"
                f"_{chunk['type']}_{i}"
            )
            collection.upsert(
                ids=[doc_id],
                embeddings=[embedding],
                documents=[chunk["text"]],
                metadatas=[{
                    "page": chunk["page"],
                    "source": chunk["source"],
                    "type": chunk["type"],
                    "image_file": chunk.get("image_file", "")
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
        return list(set(
            m["source"] for m in results["metadatas"]
        ))
    except:
        return []


def get_source_stats(source: str) -> dict:
    try:
        results = collection.get(
            where={"source": {"$eq": source}},
            include=["metadatas"]
        )
        text_count = sum(
            1 for m in results["metadatas"]
            if m.get("type") == "text"
        )
        image_count = sum(
            1 for m in results["metadatas"]
            if m.get("type") == "image"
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


if __name__ == "__main__":
    import sys
    no_image = "--no-image" in sys.argv
    test_pdf = os.path.join(UPLOAD_DIR, "test.pdf")

    if os.path.exists(test_pdf):
        ingest_pdf(test_pdf, extract_images=not no_image)
        sources = list_ingested_sources()
        for s in sources:
            stats = get_source_stats(s)
            print(
                f"{s}：文字={stats['text_chunks']}块，"
                f"图表={stats['image_chunks']}块"
            )
    else:
        print(f"请把PDF放到 {UPLOAD_DIR} 目录，命名为 test.pdf")
        print("运行参数：")
        print("  python ingest.py           # 开启图表解析")
        print("  python ingest.py --no-image # 跳过图表解析")