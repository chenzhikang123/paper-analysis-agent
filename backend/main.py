import os
import json
import asyncio
import datetime
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, FileResponse
from pydantic import BaseModel
from openai import OpenAI

os.chdir(Path(__file__).parent)

from ingest import ingest_pdf, list_ingested_sources
from tools import get_all_sources, get_source_stats
from graph import run_analysis, run_analysis_stream
from config import (
    UPLOAD_DIR, OUTPUT_DIR, IMAGE_SAVE_DIR,
    SILICONFLOW_API_KEY, SILICONFLOW_BASE_URL, CLASSIFY_MODEL
)

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(IMAGE_SAVE_DIR, exist_ok=True)

app = FastAPI(title="论文分析Agent API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 意图分类 + 闲聊回复 客户端
classify_client = OpenAI(
    api_key=SILICONFLOW_API_KEY,
    base_url=SILICONFLOW_BASE_URL
)

# 兜底回复（分类模型失败时使用）
CHITCHAT_RESPONSE = """你好！我是**多智能体科研论文分析助手** 🤖

我专门用于深度分析学术论文，可以帮你：

- 📖 **解读论文创新点**：提炼核心贡献与技术亮点
- 📊 **分析实验结果**：解读图表数据与对比结论
- ⚖️ **多篇论文对比**：横向比较方法差异与性能
- 💡 **发现不足与建议**：指出局限性并提出改进方向
- 🔍 **图表内容理解**：我能看懂论文里的实验图表！

**使用方式：**
1. 在左侧上传你的PDF论文
2. 选择论文后直接提问
3. 支持多轮追问，我会记住对话历史
4. 底部可开启联网搜索，补充最新学术资料

请上传论文开始分析吧！😊"""

NO_PAPER_RESPONSE = (
    "请先在**左侧选择一篇论文**，然后再提问。\n\n"
    "如果还没有上传论文，点击左侧「选择PDF上传入库」"
    "按钮上传你的论文 📄"
)


class AnalyzeRequest(BaseModel):
    query: str
    mode: str = "single"
    selected_papers: list[str] = []
    conversation_history: list[dict] = []
    enable_web_search: bool = False


class ExportRequest(BaseModel):
    messages: list[dict]


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _quick_response(content: str) -> StreamingResponse:
    """快速返回，不走Agent"""
    async def stream():
        yield _sse("done", {
            "analysis": content,
            "critic_score": None,
            "retry_count": 0,
            "image_files": []
        })
    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no"
        }
    )


async def classify_intent(query: str, has_paper: bool) -> str:
    """
    用Qwen3-8B判断用户意图
    返回：
      chitchat       → 闲聊，走get_chitchat_reply生成自然回复
      paper_question → 论文相关问题，走完整Agent分析
      need_paper     → 论文相关但没选论文，提示用户选择
    """
    system_prompt = """你是一个意图分类器，专门判断用户消息是否与论文分析相关。

规则：
- chitchat：问候、感谢、闲聊、无关话题
  例如："你好"、"谢谢"、"666"、"牛逼"、"辛苦了"、"天气怎么样"、"你是谁"、"哈哈"、"好的"、"再见"
- paper_question：与学术论文分析相关的问题
  例如："创新点是什么"、"实验结果如何"、"方法有什么优势"、"局限性"、"对比"
- need_paper：论文相关问题但用户没有选择论文

只返回以下三个词之一，不要任何其他内容：
chitchat
paper_question
need_paper"""

    user_prompt = (
        f"用户消息：{query}\n"
        f"用户是否已选择论文：{'是' if has_paper else '否'}"
    )

    try:
        response = classify_client.chat.completions.create(
            model=CLASSIFY_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            max_tokens=10,
            temperature=0,
            extra_body={"enable_thinking": False}
        )
        intent = response.choices[0].message.content.strip().lower()
        print(f"[意图分类] '{query[:20]}' → {intent}")

        if intent in ["chitchat", "paper_question", "need_paper"]:
            return intent
        return "paper_question"

    except Exception as e:
        print(f"[意图分类失败] {e}，默认paper_question")
        return "paper_question"


async def get_chitchat_reply(query: str) -> str:
    """
    用Qwen3-8B生成自然的闲聊回复
    根据用户说的话自然回应，同时引导使用论文功能
    """
    try:
        response = classify_client.chat.completions.create(
            model=CLASSIFY_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "你是一个论文分析助手，性格友好活泼。\n"
                        "对于用户的闲聊，用1-2句话自然回应，"
                        "然后简短引导用户上传论文进行分析。\n"
                        "回复要简短自然口语化，不要太正式，不要重复介绍自己所有功能。"
                    )
                },
                {"role": "user", "content": query}
            ],
            max_tokens=150,
            temperature=0.7,
            extra_body={"enable_thinking": False}
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"[闲聊回复失败] {e}")
        return CHITCHAT_RESPONSE


@app.get("/")
def root():
    return {"status": "ok"}


@app.get("/api/papers")
def get_papers():
    try:
        return {"papers": get_all_sources()}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/papers/stats")
def get_papers_stats():
    try:
        sources = get_all_sources()
        stats = [get_source_stats(s) for s in sources]
        return {"stats": stats}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/images/{filename}")
def get_image(filename: str):
    img_path = os.path.join(IMAGE_SAVE_DIR, filename)
    if not os.path.exists(img_path):
        raise HTTPException(status_code=404, detail="图片不存在")
    return FileResponse(img_path, media_type="image/png")


@app.post("/api/ingest")
async def upload_paper(
    file: UploadFile = File(...),
    extract_images: bool = True
):
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="只支持PDF文件")

    save_path = os.path.join(UPLOAD_DIR, file.filename)
    try:
        content = await file.read()
        with open(save_path, "wb") as f:
            f.write(content)

        ingest_pdf(save_path, extract_images=extract_images)
        papers = get_all_sources()

        return {
            "success": True,
            "filename": file.filename,
            "message": f"入库成功：{file.filename}",
            "papers": papers
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/analyze")
async def analyze_stream(request: AnalyzeRequest):
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="问题不能为空")

    # 过滤空字符串
    selected_papers = [
        p for p in request.selected_papers if p and p.strip()
    ]
    has_paper = len(selected_papers) > 0
    query = request.query.strip()

    # ===== 意图分类（Qwen3-8B）=====
    intent = await classify_intent(query, has_paper)

    # 闲聊：生成自然回复
    if intent == "chitchat":
        reply = await get_chitchat_reply(query)
        return _quick_response(reply)

    # 需要选论文
    if intent == "need_paper" or (
        not has_paper and intent == "paper_question"
    ):
        return _quick_response(NO_PAPER_RESPONSE)

    # 对比模式校验
    if request.mode == "compare" and len(selected_papers) < 2:
        return _quick_response(
            "对比分析需要**至少选择两篇论文**，请在左侧勾选后再提问。"
        )

    # ===== 正常论文分析：走完整Agent流程 =====
    async def event_generator():
        try:
            yield _sse("start", {
                "message": "开始分析...",
                "papers": selected_papers,
                "enable_web_search": request.enable_web_search
            })

            loop = asyncio.get_event_loop()
            queue = asyncio.Queue()

            def run_stream():
                try:
                    for chunk in run_analysis_stream(
                        query=query,
                        mode=request.mode,
                        selected_papers=selected_papers,
                        conversation_history=request.conversation_history,
                        enable_web_search=request.enable_web_search
                    ):
                        asyncio.run_coroutine_threadsafe(
                            queue.put(chunk), loop
                        )
                except Exception as e:
                    asyncio.run_coroutine_threadsafe(
                        queue.put({
                            "step": "error",
                            "message": str(e),
                            "data": {}
                        }),
                        loop
                    )
                finally:
                    asyncio.run_coroutine_threadsafe(
                        queue.put(None), loop
                    )

            import concurrent.futures
            executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
            loop.run_in_executor(executor, run_stream)

            while True:
                chunk = await queue.get()
                if chunk is None:
                    break

                step = chunk.get("step", "")
                message = chunk.get("message", "")
                data = chunk.get("data", {})

                if step == "error":
                    yield _sse("error", {"message": message})
                    break
                elif step == "done":
                    yield _sse("done", {
                        "analysis": data.get("analysis", ""),
                        "critic_score": data.get("critic_score"),
                        "retry_count": data.get("retry_count", 0),
                        "image_files": data.get("image_files", [])
                    })
                    break
                else:
                    yield _sse("progress", {
                        "step": step,
                        "message": message
                    })

        except Exception as e:
            yield _sse("error", {"message": str(e)})

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive"
        }
    )


@app.post("/api/analyze/simple")
def analyze_simple(request: AnalyzeRequest):
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="问题不能为空")
    try:
        selected_papers = [
            p for p in request.selected_papers if p and p.strip()
        ]
        result = run_analysis(
            query=request.query,
            mode=request.mode,
            selected_papers=selected_papers,
            conversation_history=request.conversation_history,
            enable_web_search=request.enable_web_search
        )
        image_files = result.get("image_files") or []
        compare_images = result.get("compare_images") or {}
        all_images = list(image_files)
        for imgs in compare_images.values():
            all_images.extend(imgs)

        return {
            "success": True,
            "analysis": result.get("analysis", ""),
            "critic_score": result.get("critic_score"),
            "retry_count": result.get("retry_count", 0),
            "image_files": list(set(all_images))
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/export")
def export_report(request: ExportRequest):
    if not request.messages:
        raise HTTPException(status_code=400, detail="没有可导出的内容")
    try:
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"report_{ts}.md"
        path = os.path.join(OUTPUT_DIR, filename)
        with open(path, "w", encoding="utf-8") as f:
            f.write(f"# 论文分析报告\n\n生成时间：{ts}\n\n---\n\n")
            for msg in request.messages:
                role = "用户" if msg.get("role") == "user" else "分析结果"
                f.write(
                    f"## {role}\n\n{msg.get('content', '')}\n\n---\n\n"
                )
        return {
            "success": True,
            "filename": filename,
            "message": f"已导出：{filename}"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/api/papers/{filename}")
def delete_paper(filename: str):
    try:
        from tools import collection
        results = collection.get(
            where={"source": {"$eq": filename}},
            include=["metadatas"]
        )
        for meta in results.get("metadatas", []):
            img_file = meta.get("image_file", "")
            if img_file:
                img_path = os.path.join(IMAGE_SAVE_DIR, img_file)
                if os.path.exists(img_path):
                    os.remove(img_path)

        if results["ids"]:
            collection.delete(ids=results["ids"])

        file_path = os.path.join(UPLOAD_DIR, filename)
        if os.path.exists(file_path):
            os.remove(file_path)

        return {"success": True, "message": f"已删除：{filename}"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)