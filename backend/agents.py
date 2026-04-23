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
    history_ctx = build_history_context(
        state.get("conversation_history", [])
    )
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
    queries = state.get("search_queries", [state["query"]])
    mode = state.get("mode", "single")
    selected_papers = state.get("selected_papers", [])
    task_type = state.get("task_info", {}).get("task_type", "其他")

    log(
        "Retriever",
        f"模式={mode} | 论文={selected_papers} | 查询词={queries}"
    )

    # ===== RAG向量检索 =====
    if mode == "single" and selected_papers:
        context = rag_search_parallel(
            queries, source_filter=[selected_papers[0]]
        )
        state["context"] = context
        state["compare_contexts"] = None
    elif mode == "compare" and selected_papers:
        compare_contexts = rag_search_multi_paper_parallel(
            queries, selected_papers
        )
        state["compare_contexts"] = compare_contexts
        state["context"] = None
    else:
        context = rag_search_parallel(queries)
        state["context"] = context
        state["compare_contexts"] = None

    # ===== MCP联网补充检索 =====
    # 当检索内容不足或需要最新对比信息时，通过MCP调用DuckDuckGo补充
    current_context = state.get("context", "") or ""
    context_too_short = (
        len(current_context) < 200 and
        "未找到" not in current_context
    )
    needs_latest_info = task_type in ["方法对比", "实验结果"]

    if context_too_short or needs_latest_info:
        try:
            log("MCP", "启动DuckDuckGo联网补充搜索...")
            web_result = web_search_via_mcp(queries[0])

            if web_result and "失败" not in web_result and "无返回" not in web_result:
                supplement = f"\n\n【MCP联网补充信息】\n{web_result}"

                if state.get("context") is not None:
                    state["context"] = (
                        state["context"] + supplement
                        if state["context"]
                        else supplement
                    )
                elif state.get("compare_contexts"):
                    for paper in state["compare_contexts"]:
                        state["compare_contexts"][paper] += supplement

                log("MCP", "联网补充搜索完成，已合并到上下文")
            else:
                log("MCP", "联网搜索无有效结果，跳过")

        except Exception as e:
            log("MCP", f"联网搜索失败（不影响主流程）：{e}")

    log("Retriever", "检索完成", time.time() - t0)
    return state


def analyst_node(state: dict) -> dict:
    t0 = time.time()
    query = state["query"]
    mode = state.get("mode", "single")
    task_info = state.get("task_info", {})
    retry_feedback = state.get("retry_feedback", "")
    history_ctx = build_history_context(
        state.get("conversation_history", [])
    )

    feedback_text = (
        f"\n\n【上次改进意见，请重点修正】：{retry_feedback}"
        if retry_feedback else ""
    )
    history_text = (
        f"\n\n【对话历史】：\n{history_ctx}"
        if history_ctx else ""
    )
    is_followup = bool(history_ctx)

    if mode == "single":
        context = state.get("context", "")
        selected_papers = state.get("selected_papers", [])
        paper_name = (
            selected_papers[0] if selected_papers else "未知论文"
        )

        system_prompt = f"""你是专业的AI论文深度分析专家。
{"重要：这是追问，请基于对话历史继续深入，不要重复已经说过的内容。" if is_followup else ""}

报告格式：

## 核心回答
直接回答用户问题

## 论文依据
列举具体内容，标注页码（第X页）
如果包含图表内容，请明确说明图表展示了什么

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

论文相关内容（含文字和图表描述）：
{context}"""

    else:
        compare_contexts = state.get("compare_contexts", {})
        selected_papers = state.get("selected_papers", [])
        compare_text = ""
        for paper, ctx in compare_contexts.items():
            compare_text += f"\n\n{'='*40}\n论文：{paper}\n{'='*40}\n{ctx}"

        system_prompt = f"""你是专业的AI论文对比分析专家。
{"重要：这是追问，请基于对话历史继续深入，不要重复已说内容。" if is_followup else ""}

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
        "对比报告必须有清晰的横向比较，不能只分别描述各论文"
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
  "feedback": "具体改进意见（average<7时必填）",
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