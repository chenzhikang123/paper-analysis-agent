import os
import json
import asyncio
import datetime
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

os.chdir(Path(__file__).parent)

from ingest import ingest_pdf, list_ingested_sources
from tools import get_all_sources, get_source_stats
from graph import run_analysis, run_analysis_stream
from config import UPLOAD_DIR, OUTPUT_DIR

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

app = FastAPI(title="论文分析Agent API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AnalyzeRequest(BaseModel):
    query: str
    mode: str = "single"
    selected_papers: list[str] = []
    conversation_history: list[dict] = []


class ExportRequest(BaseModel):
    messages: list[dict]


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.get("/")
def root():
    return {"status": "ok", "message": "论文分析Agent后端运行中"}


@app.get("/api/papers")
def get_papers():
    try:
        papers = get_all_sources()
        return {"papers": papers}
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
    """
    SSE流式分析接口
    前端通过EventSource或fetch+ReadableStream接收
    每个Agent节点执行完毕推送一次进度
    最后推送done事件包含完整分析结果
    """
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="问题不能为空")
    if not request.selected_papers:
        raise HTTPException(status_code=400, detail="请选择论文")
    if request.mode == "compare" and len(request.selected_papers) < 2:
        raise HTTPException(status_code=400, detail="对比模式需要至少2篇论文")

    async def event_generator():
        try:
            # 推送开始信号
            yield _sse("start", {
                "message": f"开始{'对比分析' if request.mode == 'compare' else '分析'}...",
                "papers": request.selected_papers,
                "mode": request.mode
            })

            # 在线程池里运行同步的Agent流式生成器
            loop = asyncio.get_event_loop()
            queue = asyncio.Queue()

            def run_stream():
                """在子线程里运行Agent，把每步结果放入队列"""
                try:
                    for chunk in run_analysis_stream(
                        query=request.query,
                        mode=request.mode,
                        selected_papers=request.selected_papers,
                        conversation_history=request.conversation_history
                    ):
                        asyncio.run_coroutine_threadsafe(
                            queue.put(chunk),
                            loop
                        )
                except Exception as e:
                    asyncio.run_coroutine_threadsafe(
                        queue.put({"step": "error", "message": str(e), "data": {}}),
                        loop
                    )
                finally:
                    asyncio.run_coroutine_threadsafe(
                        queue.put(None),  # 结束信号
                        loop
                    )

            # 在线程池启动Agent
            import concurrent.futures
            executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
            loop.run_in_executor(executor, run_stream)

            # 从队列里取结果推送给前端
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
                        "message": "分析完成"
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
    """非流式备用接口"""
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="问题不能为空")

    try:
        result = run_analysis(
            query=request.query,
            mode=request.mode,
            selected_papers=request.selected_papers,
            conversation_history=request.conversation_history
        )
        return {
            "success": True,
            "analysis": result.get("analysis", ""),
            "critic_score": result.get("critic_score"),
            "retry_count": result.get("retry_count", 0)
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
                f.write(f"## {role}\n\n{msg.get('content', '')}\n\n---\n\n")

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
            include=["documents"]
        )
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