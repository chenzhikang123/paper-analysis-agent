import os
import json
import asyncio
import datetime
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

# 切换工作目录到backend，保证config里的相对路径正确
os.chdir(Path(__file__).parent)

from ingest import ingest_pdf, list_ingested_sources
from tools import get_all_sources
from graph import run_analysis
from config import UPLOAD_DIR, OUTPUT_DIR

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

app = FastAPI(title="论文分析Agent API", version="1.0.0")

# 允许前端跨域访问
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==================== 数据模型 ====================

class AnalyzeRequest(BaseModel):
    query: str
    mode: str = "single"                    # "single" 或 "compare"
    selected_papers: list[str] = []
    conversation_history: list[dict] = []   # 多轮记忆


class ExportRequest(BaseModel):
    messages: list[dict]                    # 聊天记录


# ==================== 接口 ====================

@app.get("/")
def root():
    return {"status": "ok", "message": "论文分析Agent后端运行中"}


@app.get("/api/papers")
def get_papers():
    """获取已入库的论文列表"""
    try:
        papers = get_all_sources()
        return {"papers": papers}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/ingest")
async def upload_paper(file: UploadFile = File(...)):
    """上传PDF并入库"""
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="只支持PDF文件")

    save_path = os.path.join(UPLOAD_DIR, file.filename)

    try:
        # 保存文件
        content = await file.read()
        with open(save_path, "wb") as f:
            f.write(content)

        # 入库
        ingest_pdf(save_path)
        papers = get_all_sources()

        return {
            "success": True,
            "filename": file.filename,
            "message": f"✅ {file.filename} 入库成功",
            "papers": papers
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/analyze")
async def analyze(request: AnalyzeRequest):
    """
    执行Agent分析，SSE流式返回
    前端用EventSource接收
    """
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="问题不能为空")

    if not request.selected_papers:
        raise HTTPException(status_code=400, detail="请选择论文")

    if request.mode == "compare" and len(request.selected_papers) < 2:
        raise HTTPException(status_code=400, detail="对比模式需要至少2篇论文")

    async def event_stream():
        """SSE生成器：实时推送Agent执行进度"""
        try:
            # 推送开始信号
            yield _sse("start", {
                "message": f"🔍 开始{'对比分析' if request.mode == 'compare' else '分析'}...",
                "mode": request.mode,
                "papers": request.selected_papers,
                "turns": len(request.conversation_history) // 2
            })

            # 推送各阶段进度
            yield _sse("progress", {"step": "supervisor", "message": "Supervisor：分析问题，拆解任务..."})
            await asyncio.sleep(0)

            # 在线程池里跑同步的Agent（不阻塞事件循环）
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(
                None,
                lambda: run_analysis(
                    query=request.query,
                    mode=request.mode,
                    selected_papers=request.selected_papers,
                    conversation_history=request.conversation_history
                )
            )

            analysis = result.get("analysis", "分析失败")
            score = result.get("critic_score")
            retries = result.get("retry_count", 0)

            # 推送完成
            yield _sse("done", {
                "analysis": analysis,
                "critic_score": round(score, 1) if score else None,
                "retry_count": retries,
                "message": "分析完成"
            })

        except Exception as e:
            yield _sse("error", {"message": str(e)})

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no"
        }
    )


@app.post("/api/analyze/simple")
def analyze_simple(request: AnalyzeRequest):
    """
    非流式分析接口（备用）
    等待分析完成后一次性返回
    """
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
    """导出对话为Markdown报告"""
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
            "path": path,
            "message": f"✅ 已导出：{filename}"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/api/papers/{filename}")
def delete_paper(filename: str):
    """从库中删除论文（可选功能）"""
    try:
        from tools import collection
        # 删除ChromaDB中该论文的所有chunks
        results = collection.get(
            where={"source": {"$eq": filename}},
            include=["documents"]
        )
        if results["ids"]:
            collection.delete(ids=results["ids"])

        # 删除文件
        file_path = os.path.join(UPLOAD_DIR, filename)
        if os.path.exists(file_path):
            os.remove(file_path)

        return {"success": True, "message": f"已删除：{filename}"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ==================== 工具函数 ====================

def _sse(event: str, data: dict) -> str:
    """格式化SSE消息"""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


# ==================== 启动 ====================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )