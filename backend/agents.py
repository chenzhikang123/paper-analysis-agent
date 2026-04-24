import json
import time
from tools import (
    rag_search_parallel,
    rag_search_multi_paper_parallel,
    llm_call,
    web_search_via_mcp,
    log
)
from config import *

RECENT_TURNS = 5
SUMMARY_THRESHOLD = 8

CHITCHAT_KEYWORDS = [
    "你好", "hello", "hi", "嗨", "早上好", "晚上好", "下午好",
    "你是谁", "你叫什么", "介绍一下", "你能做什么", "你有什么功能",
    "谢谢", "感谢", "再见", "拜拜", "bye", "好的", "明白",
    "懂了", "哈哈", "哦", "嗯", "天气", "今天", "吃饭", "睡觉"
]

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


def is_chitchat(query: str) -> bool:
    """判断是否为闲聊/非论文问题"""
    query_lower = query.lower().strip()
    if len(query) <= 5:
        return True
    for kw in CHITCHAT_KEYWORDS:
        if kw in query_lower:
            return True
    return False


def parse_json_response(response: str) -> dict:
    response = response.strip()
    if "```" in response:
        parts = response.split("```")
        for part in parts:
            part = part.strip()
            if part.startswith("json"):
                part = part[4:].strip()
            try:
                return json.loads(part)
            except:
                continue
    try:
        return json.loads(response)
    except:
        return {}


def build_history_context(conversation_history: list) -> str:
    if not conversation_history:
        return ""

    turns = []
    i = 0
    while i < len(conversation_history) - 1:
        if (conversation_history[i]["role"] == "user" and
                conversation_history[i + 1]["role"] == "assistant"):
            turns.append((
                conversation_history[i]["content"],
                conversation_history[i + 1]["content"]
            ))
            i += 2
        else:
            i += 1

    if not turns:
        return ""

    total = len(turns)
    lines = []

    if total <= RECENT_TURNS:
        recent_turns = turns
    else:
        old_turns = turns[:-RECENT_TURNS]
        recent_turns = turns[-RECENT_TURNS:]

        if total > SUMMARY_THRESHOLD:
            old_text = "\n".join(
                f"用户：{u[:200]}\n助手：{a[:300]}"
                for u, a in old_turns
            )
            try:
                summary = llm_call(
                    "你是对话摘要助手。将以下多轮对话压缩成150字以内摘要，保留关键信息。只返回摘要。",
                    old_text
                )
                lines.append(
                    f"【早期对话摘要（共{len(old_turns)}轮）】{summary}"
                )
            except:
                lines.append(
                    f"【早期对话（{len(old_turns)}轮）】用户已就论文进行了多轮提问。"
                )
        else:
            lines.append(
                f"【早期对话（{len(old_turns)}轮）】用户已就论文进行了多轮提问。"
            )
        lines.append("")

    lines.append(f"【最近{len(recent_turns)}轮完整对话】")
    for idx, (u, a) in enumerate(recent_turns, 1):
        lines.append(f"第{idx}轮 用户：{u}")
        lines.append(f"第{idx}轮 助手（摘要）：{a[:500]}")
        lines.append("")

    return "\n".join(lines)


def supervisor_node(state: dict) -> dict:
    t0 = time.time()
    query = state["query"]

    # 过滤空字符串，防止['']被当成有效论文
    selected_papers = [
        p for p in state.get("selected_papers", []) if p and p.strip()
    ]
    state["selected_papers"] = selected_papers

    history_ctx = build_history_context(
        state.get("conversation_history", [])
    )

    # ===== 闲聊检测 =====
    if not selected_papers and is_chitchat(query):
        log("Supervisor", "检测到闲聊，直接回复引导")
        state["task_info"] = {"task_type": "闲聊"}
        state["search_queries"] = []
        state["is_chitchat"] = True
        state["analysis"] = CHITCHAT_RESPONSE
        state["passed"] = True
        state["critic_score"] = 10.0
        state["retry_count"] = 0
        return state

    # ===== 没有选论文但问了论文相关问题 =====
    if not selected_papers and not is_chitchat(query):
        log("Supervisor", "未选论文，提示用户选择")
        state["task_info"] = {"task_type": "引导"}
        state["search_queries"] = []
        state["is_chitchat"] = True
        state["analysis"] = (
            "请先在**左侧选择一篇论文**，然后再提问。\n\n"
            "如果还没有上传论文，点击左侧「选择PDF上传入库」"
            "按钮上传你的论文 📄"
        )
        state["passed"] = True
        state["critic_score"] = 10.0
        state["retry_count"] = 0
        return state

    # ===== 正常论文分析流程 =====
    state["is_chitchat"] = False
    history_hint = (
        f"\n\n【对话历史】：\n{history_ctx}" if history_ctx else ""
    )

    system_prompt = """你是论文分析任务的主管Agent。
分析用户问题，只返回如下JSON，不要其他任何内容：
{
  "search_queries": ["检索词1", "检索词2"],
  "analysis_focus": "分析重点",
  "task_type": "创新点/实验结果/方法对比/局限性/其他"
}"""

    try:
        response = llm_call(
            system_prompt,
            f"用户问题：{query}{history_hint}"
        )
        task_info = parse_json_response(response)
        if not task_info or "search_queries" not in task_info:
            raise ValueError("缺少search_queries字段")
    except Exception as e:
        log("Supervisor", f"JSON解析失败，使用默认：{e}")
        task_info = {
            "search_queries": [query],
            "analysis_focus": "综合分析",
            "task_type": "其他"
        }

    state["task_info"] = task_info
    state["search_queries"] = task_info.get("search_queries", [query])

    # 确保search_queries不为空
    if not state["search_queries"]:
        state["search_queries"] = [query]

    turns = len(state.get("conversation_history", [])) // 2
    log(
        "Supervisor",
        f"类型={task_info.get('task_type')} | "
        f"检索词={state['search_queries']} | 历史={turns}轮",
        time.time() - t0
    )
    return state


def retriever_node(state: dict) -> dict:
    t0 = time.time()

    # 过滤空查询词，防止max_workers=0报错
    queries = [
        q for q in state.get("search_queries", []) if q and q.strip()
    ]
    if not queries:
        queries = [state.get("query", "")]

    mode = state.get("mode", "single")
    selected_papers = state.get("selected_papers", [])
    task_type = state.get("task_info", {}).get("task_type", "其他")
    enable_web_search = state.get("enable_web_search", False)

    log(
        "Retriever",
        f"模式={mode} | 论文={selected_papers} | "
        f"联网={enable_web_search} | 查询词={queries}"
    )

    # ===== RAG向量检索 =====
    if mode == "single" and selected_papers:
        context, image_files = rag_search_parallel(
            queries, source_filter=[selected_papers[0]]
        )
        state["context"] = context
        state["image_files"] = image_files
        state["compare_contexts"] = None
        state["compare_images"] = None
    elif mode == "compare" and selected_papers:
        compare_contexts, compare_images = rag_search_multi_paper_parallel(
            queries, selected_papers
        )
        state["compare_contexts"] = compare_contexts
        state["compare_images"] = compare_images
        state["context"] = None
        state["image_files"] = []
    else:
        context, image_files = rag_search_parallel(queries)
        state["context"] = context
        state["image_files"] = image_files
        state["compare_contexts"] = None
        state["compare_images"] = None

    # ===== MCP联网补充（用户手动开启才执行）=====
    if enable_web_search:
        try:
            log("MCP", "用户开启联网搜索，调用搜索引擎...")
            web_result = web_search_via_mcp(queries[0])
            if web_result and len(web_result) > 20:
                supplement = f"\n\n【联网补充信息】\n{web_result}"
                if state.get("context") is not None:
                    state["context"] = (
                        (state["context"] or "") + supplement
                    )
                elif state.get("compare_contexts"):
                    for paper in state["compare_contexts"]:
                        state["compare_contexts"][paper] += supplement
                log("MCP", "联网补充完成")
            else:
                log("MCP", "联网搜索无有效结果，跳过")
        except Exception as e:
            log("MCP", f"联网搜索失败（不影响主流程）：{e}")

    img_count = len(state.get("image_files") or [])
    log("Retriever", f"检索完成，图片={img_count}张", time.time() - t0)
    return state


def analyst_node(state: dict) -> dict:
    t0 = time.time()
    query = state["query"]
    mode = state.get("mode", "single")
    task_info = state.get("task_info", {})
    retry_feedback = state.get("retry_feedback", "")
    enable_web_search = state.get("enable_web_search", False)
    history_ctx = build_history_context(
        state.get("conversation_history", [])
    )

    feedback_text = (
        f"\n\n【上次改进意见】：{retry_feedback}"
        if retry_feedback else ""
    )
    history_text = (
        f"\n\n【对话历史】：\n{history_ctx}"
        if history_ctx else ""
    )
    is_followup = bool(history_ctx)
    web_hint = (
        "（已补充联网搜索结果，请结合知识库和网络信息综合分析）"
        if enable_web_search else ""
    )

    if mode == "single":
        context = state.get("context", "")
        selected_papers = state.get("selected_papers", [])
        paper_name = selected_papers[0] if selected_papers else "未知论文"

        system_prompt = f"""你是专业的AI论文深度分析专家。{web_hint}
{"重要：这是追问，请基于对话历史继续深入，不要重复已经说过的内容。" if is_followup else ""}

报告格式：

## 核心回答
直接回答用户问题

## 论文依据
列举具体内容，标注页码（第X页）
如果有图表内容，请说明图表展示了什么

## 深度分析
结合领域背景深入解读

## 不足与局限
指出论文的局限性

## 改进建议
提出具体可行的改进方向"""

        user_prompt = f"""分析论文：{paper_name}
当前问题：{query}
分析重点：{task_info.get('analysis_focus', '综合分析')}
{history_text}
{feedback_text}

论文相关内容：
{context}"""

    else:
        compare_contexts = state.get("compare_contexts", {})
        selected_papers = state.get("selected_papers", [])
        compare_text = ""
        for paper, ctx in compare_contexts.items():
            compare_text += (
                f"\n\n{'='*40}\n论文：{paper}\n{'='*40}\n{ctx}"
            )

        system_prompt = f"""你是专业的AI论文对比分析专家。{web_hint}
{"重要：这是追问，请基于对话历史继续深入。" if is_followup else ""}

报告格式：

## 对比总览
简要概括各论文核心特点

## 逐维度对比
按维度逐一对比，标注页码

## 优劣势分析
各论文优势和不足

## 综合结论
综合评价与推荐"""

        user_prompt = f"""对比论文：{', '.join(selected_papers)}
当前问题：{query}
{history_text}
{feedback_text}

各论文内容：
{compare_text}"""

    analysis = llm_call(system_prompt, user_prompt)
    state["analysis"] = analysis
    log("Analyst", f"报告生成完成，{len(analysis)}字", time.time() - t0)
    return state


def critic_node(state: dict) -> dict:
    t0 = time.time()
    query = state["query"]
    analysis = state.get("analysis", "")
    retry_count = state.get("retry_count", 0)
    mode = state.get("mode", "single")

    if retry_count >= MAX_RETRY:
        log("Critic", f"达到最大重试次数{MAX_RETRY}，直接输出")
        state["passed"] = True
        return state

    mode_hint = (
        "对比报告必须有清晰的横向比较"
        if mode == "compare"
        else "单篇报告必须有具体页码引用，改进建议必须具体可操作"
    )

    system_prompt = f"""你是严格的论文分析质量评审专家。
{mode_hint}

扣分规则：
- 无页码引用 → 证据分-3
- 改进建议笼统 → 深度分-2
- 对比无横向比较 → 完整性-3

只返回如下JSON：
{{
  "completeness": 分数,
  "evidence": 分数,
  "depth": 分数,
  "average": 三项平均分,
  "feedback": "具体改进意见",
  "passed": average>=7.0时为true否则false
}}"""

    try:
        response = llm_call(
            system_prompt,
            f"原始问题：{query}\n\n分析报告：\n{analysis}"
        )
        evaluation = parse_json_response(response)
        if not evaluation or "average" not in evaluation:
            raise ValueError("缺少average字段")

        avg_score = float(evaluation.get("average", 8.0))
        passed = avg_score >= CRITIC_THRESHOLD
        feedback = evaluation.get("feedback", "")
        scores = (
            f"完整性={evaluation.get('completeness')} "
            f"证据={evaluation.get('evidence')} "
            f"深度={evaluation.get('depth')} "
            f"均分={avg_score:.1f}"
        )
        log(
            "Critic",
            f"{scores} → {'✅通过' if passed else '❌打回'}",
            time.time() - t0
        )
        if not passed and feedback:
            log("Critic", f"改进：{feedback}")

        state["passed"] = passed
        state["critic_score"] = avg_score
        state["retry_feedback"] = feedback

    except Exception as e:
        log("Critic", f"解析失败，默认通过：{e}")
        state["passed"] = True
        state["critic_score"] = 8.0
        state["retry_feedback"] = ""

    return state