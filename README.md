# 多智能体科研论文深度分析系统

> 基于 LangGraph 的端到端多智能体论文分析系统

## 技术栈
- Agent框架：LangGraph StateGraph
- 大模型：Qwen3-30B / Qwen3-VL-32B（硅基流动）
- 向量检索：Qwen3-Embedding-4B + ChromaDB + Rerank
- 后端：FastAPI + SSE流式推送
- 前端：React + Tailwind CSS

## 核心功能
- Supervisor→Retriever→Analyst→Critic 四节点协作
- Adaptive RAG + 并行检索 + Rerank精排
- VLM多模态图表解析
- 多轮对话记忆（滑动窗口+摘要压缩）
- 单篇深度分析 / 多篇横向对比

## 启动方式

### 后端
cd backend
pip install -r requirements.txt
python main.py

### 前端
cd frontend
npm install
npm run dev