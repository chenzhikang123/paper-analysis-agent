from langgraph.graph import StateGraph, END
from typing import TypedDict, Optional
from agents import supervisor_node, retriever_node, analyst_node, critic_node
from config import MAX_RETRY


class AgentState(TypedDict):
    query: str
    mode: str
    selected_papers: Optional[list]
    conversation_history: Optional[list]
    task_info: Optional[dict]
    search_queries: Optional[list]
    context: Optional[str]
    compare_contexts: Optional[dict]
    analysis: Optional[str]
    passed: Optional[bool]
    critic_score: Optional[float]
    retry_feedback: Optional[str]
    retry_count: Optional[int]


def should_retry(state: AgentState) -> str:
    if state.get("passed", True):
        return "end"
    if state.get("retry_count", 0) >= MAX_RETRY:
        return "end"
    return "retry"


def increment_retry(state: AgentState) -> AgentState:
    state["retry_count"] = state.get("retry_count", 0) + 1
    print(f"[Graph] 第{state['retry_count']}次重试...")
    return state


def build_graph():
    workflow = StateGraph(AgentState)
    workflow.add_node("supervisor", supervisor_node)
    workflow.add_node("retriever", retriever_node)
    workflow.add_node("analyst", analyst_node)
    workflow.add_node("critic", critic_node)
    workflow.add_node("retry_counter", increment_retry)
    workflow.set_entry_point("supervisor")
    workflow.add_edge("supervisor", "retriever")
    workflow.add_edge("retriever", "analyst")
    workflow.add_edge("analyst", "critic")
    workflow.add_conditional_edges(
        "critic",
        should_retry,
        {"end": END, "retry": "retry_counter"}
    )
    workflow.add_edge("retry_counter", "analyst")
    return workflow.compile()


graph = build_graph()


def run_analysis(
    query: str,
    mode: str = "single",
    selected_papers: list = None,
    conversation_history: list = None
) -> dict:
    """非流式版本（备用）"""
    initial_state = {
        "query": query,
        "mode": mode,
        "selected_papers": selected_papers or [],
        "conversation_history": conversation_history or [],
        "task_info": None,
        "search_queries": None,
        "context": None,
        "compare_contexts": None,
        "analysis": None,
        "passed": None,
        "critic_score": None,
        "retry_feedback": None,
        "retry_count": 0
    }

    mode_label = "单篇分析" if mode == "single" else "多篇对比"
    history_turns = len(conversation_history) // 2 if conversation_history else 0
    print(f"\n{'='*50}")
    print(f"[开始{mode_label}] {query}")
    if selected_papers:
        print(f"[选中论文] {selected_papers}")
    if history_turns > 0:
        print(f"[历史轮数] {history_turns} 轮")
    print(f"{'='*50}")

    result = graph.invoke(initial_state)

    print(f"\n{'='*50}")
    print(f"[分析完成] 评分：{result.get('critic_score', 'N/A')}")
    print(f"{'='*50}\n")

    return result


def run_analysis_stream(
    query: str,
    mode: str = "single",
    selected_papers: list = None,
    conversation_history: list = None
):
    """流式版本：只执行一遍，边执行边推送进度"""
    initial_state = {
        "query": query,
        "mode": mode,
        "selected_papers": selected_papers or [],
        "conversation_history": conversation_history or [],
        "task_info": None,
        "search_queries": None,
        "context": None,
        "compare_contexts": None,
        "analysis": None,
        "passed": None,
        "critic_score": None,
        "retry_feedback": None,
        "retry_count": 0
    }

    step_messages = {
        "supervisor": "Supervisor：分析问题，拆解检索策略...",
        "retriever": "Retriever：并行检索相关内容...",
        "analyst": "Analyst：基于检索内容生成分析报告...",
        "critic": "Critic：评审报告质量...",
        "retry_counter": "Critic评分不达标，重新生成分析..."
    }

    print(f"\n{'='*50}")
    print(f"[流式{'单篇' if mode=='single' else '对比'}分析] {query}")
    print(f"{'='*50}")

    # 保存最终state
    final_state = dict(initial_state)

    for chunk in graph.stream(initial_state, stream_mode="updates"):
        for node_name, node_output in chunk.items():
            # 合并state
            final_state.update(node_output)

            msg = step_messages.get(node_name, f"{node_name} 执行中...")

            if node_name == "retriever":
                context = node_output.get("context", "")
                msg = "Retriever：检索完成，找到相关内容" if context and "未找到" not in context else "Retriever：检索完成"

            if node_name == "critic":
                score = node_output.get("critic_score")
                passed = node_output.get("passed", True)
                if score:
                    msg = f"Critic：评审{'通过' if passed else '不通过'}（{score:.1f}/10）"

            if node_name == "retry_counter":
                retry_count = node_output.get("retry_count", 1)
                msg = f"第{retry_count}次自我反思，重新生成..."

            print(f"[流式] {node_name} → {msg}")
            yield {"step": node_name, "message": msg, "data": {}}

    # 流式结束，推送最终结果
    yield {
        "step": "done",
        "message": "分析完成",
        "data": {
            "analysis": final_state.get("analysis", ""),
            "critic_score": final_state.get("critic_score"),
            "retry_count": final_state.get("retry_count", 0)
        }
    }