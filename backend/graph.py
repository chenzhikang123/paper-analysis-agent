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