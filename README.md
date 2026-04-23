# 多智能体科研论文深度分析系统

基于 LangGraph 的端到端多智能体论文分析系统，支持单篇深度分析与多篇横向对比，具备多模态文档理解、自我反思质量校验、SSE实时流式输出与MCP工具扩展能力。

---

## 项目简介

面向科研场景独立设计并实现的多智能体论文分析系统。通过 LangGraph 编排 Supervisor→Retriever→Analyst→Critic 四个专职 Agent 协作完成任务，结合 Qwen3 系列模型实现文字+图表的多模态理解，Critic Agent 负责质量评审并驱动自我反思循环，保障输出质量。

---

## 核心功能

- **多Agent协作**：LangGraph StateGraph 编排四节点协作图，通过条件边驱动自我反思循环
- **自我反思**：Critic 从完整性/证据/深度三维度评审，评分不达标自动打回重做，最多重试2次
- **多模态RAG**：Qwen3-VL-32B 解析论文图表，图文统一入向量库，区别于纯文本RAG
- **图表展示**：检索到图表时回答旁同步展示原始图片，支持点击放大预览
- **并行检索**：多查询并行+Qwen3-Reranker二次精排，检索效率提升约60%
- **多轮记忆**：滑动窗口+LLM摘要压缩，历史Token消耗压缩至30%以内，支持无限轮追问
- **MCP工具**：集成MCP协议，支持联网搜索/论文统计/数学计算，工具热插拔
- **SSE流式输出**：实时推送各Agent执行进度，用户无需等待黑屏
- **前后端分离**：FastAPI + React + Tailwind CSS，接口标准化

---

## 系统架构

```
用户（浏览器）
    ↓ SSE流式请求
React前端（端口5173）
    ↓ HTTP / SSE
FastAPI后端（端口8000）
    ↓
LangGraph Agent图
    ├── Supervisor   →  分析问题，生成检索策略
    ├── Retriever    →  RAG并行检索 + MCP联网补充
    ├── Analyst      →  生成结构化分析报告
    └── Critic       →  质量评审，驱动自我反思
         ↓
Qwen3系列模型（硅基流动API）+ ChromaDB（本地）+ MCP工具服务
```

---

## 技术栈

| 类别 | 技术 | 说明 |
|------|------|------|
| Agent框架 | LangGraph StateGraph | 多节点状态图编排 |
| 主力LLM | Qwen3-30B | 推理分析 |
| 视觉LLM | Qwen3-VL-32B | 图表解析 |
| 向量化 | Qwen3-Embedding-4B | 文档向量化（2560维）|
| 重排序 | Qwen3-Reranker-4B | 检索二次精排 |
| 向量库 | ChromaDB | 本地持久化存储 |
| PDF解析 | PyMuPDF | 文字+图片提取 |
| 工具协议 | MCP | 标准化工具接口 |
| 联网搜索 | DuckDuckGo | 免费联网补充检索 |
| 后端框架 | FastAPI | RESTful API + SSE |
| 前端框架 | React 18 + Vite | 用户界面 |
| UI样式 | Tailwind CSS | 响应式样式 |
| 模型平台 | 硅基流动 API | 模型调用 |

---

## 快速启动

### 环境要求

- Python 3.10+
- Node.js 18+
- conda（推荐）

### 1. 克隆项目

```bash
git clone https://github.com/chenzhikang123/paper-analysis-agent.git
cd paper-analysis-agent
```

### 2. 后端配置

```bash
cd backend
conda create -n agent_env python=3.10
conda activate agent_env
pip install -r requirements.txt
```

创建 `.env` 文件并填入 API Key：

```bash
SILICONFLOW_API_KEY=你的硅基流动APIKey
```

### 3. 启动后端

```bash
cd backend
conda activate agent_env
python main.py
# 后端运行在 http://localhost:8000
```

### 4. 启动前端

```bash
cd frontend
npm install
npm run dev
# 前端运行在 http://localhost:5173
```

### 5. 浏览器访问

打开 `http://localhost:5173`，上传PDF论文后即可开始分析。

---

## 使用说明

1. 左侧点击「选择PDF上传入库」，选择是否开启VLM图表解析（开启后入库时间较长但支持图表检索）
2. 单篇分析：左侧单选一篇论文，右侧输入问题
3. 多篇对比：左侧多选至少两篇论文，切换到「多篇对比分析」Tab
4. 实时查看 Agent 各节点执行进度
5. 分析完成后，若检索到图表，回答下方会展示相关图片缩略图，点击可放大

---

## 项目亮点

**真正的多模态RAG**

区别于纯文本RAG，系统通过 Qwen3-VL-32B 解析论文图表，将实验结果图、架构图的视觉语义统一入向量库，实现文字+图表联合检索，分析结果引用图表内容时同步展示原图。

**自我反思质量保障**

Critic Agent 从完整性、证据充分性、分析深度三个维度评审报告，低于阈值（7.0/10）自动打回 Analyst 重做，最多重试2次，报告均分稳定在 8.5/10 以上。

**MCP标准化工具协议**

集成 MCP（Model Context Protocol）协议，Agent 通过标准化 JSON-RPC 接口调用外部工具，支持热插拔扩展，无需修改 Agent 代码即可新增工具能力。

**工程化设计**

- 多查询并行检索 + Rerank 二次精排，效率提升约60%
- 滑动窗口 + LLM 摘要压缩，Token消耗压缩至30%以内
- SSE 流式推送各节点实时进度
- VLM图片解析多线程并行 + 哈希去重过滤

---

## 目录结构

```
paper-analysis-agent/
├── backend/
│   ├── main.py          # FastAPI 入口 + API接口
│   ├── graph.py         # LangGraph 图定义
│   ├── agents.py        # 四个 Agent 节点实现
│   ├── tools.py         # RAG检索 + MCP工具调用
│   ├── ingest.py        # PDF入库（文字+图表并行处理）
│   ├── mcp_server.py    # MCP Server（工具定义）
│   ├── config.py        # 全局配置
│   └── .env.example     # 环境变量模板
├── frontend/
│   ├── src/
│   │   ├── App.jsx           # 主组件 + 状态管理
│   │   ├── api.js            # API调用封装
│   │   └── components/
│   │       ├── Sidebar.jsx       # 左侧论文管理
│   │       ├── ChatWindow.jsx    # 聊天窗口 + 图片展示
│   │       └── InputBar.jsx      # 输入框 + 示例问题
│   └── package.json
└── README.md
```

---

## 可量化指标

- 端到端分析耗时约25-40秒，并行检索优化后较串行提升约60%
- Critic自我反思机制使报告质量均分稳定在8.5/10以上
- 多轮记忆压缩使Token消耗控制在原始上下文的30%以内
- VLM图表解析6线程并行+哈希去重，有效图片处理数量减少约40%

---

## 作者

**chenzhikang123**

上海工程技术大学 · AI方向硕士研究生

研究方向：轻量化语义分割 · 多模态大模型 · LLM工程化应用

---

## License

MIT License