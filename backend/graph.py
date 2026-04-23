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
    image_files: Optional[list]        # 单篇模式检索到的图片
    compare_contexts: Optional[dict]
    compare_images: Optional[dict]     # 对比模式各论文的图片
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
        "image_files": [],
        "compare_contexts": None,
        "compare_images": None,
        "analysis": None,
        "passed": None,
        "critic_score": None,
        "retry_feedback": None,
        "retry_count": 0
    }

    print(f"\n{'='*50}")
    print(f"[开始分析] {query}")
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
    initial_state = {
        "query": query,
        "mode": mode,
        "selected_papers": selected_papers or [],
        "conversation_history": conversation_history or [],
        "task_info": None,
        "search_queries": None,
        "context": None,
        "image_files": [],
        "compare_contexts": None,
        "compare_images": None,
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
        "retry_counter": "Critic评分不达标，重新生成..."
    }

    print(f"\n{'='*50}")
    print(f"[流式分析] {query}")
    print(f"{'='*50}")

    final_state = dict(initial_state)

    for chunk in graph.stream(initial_state, stream_mode="updates"):
        for node_name, node_output in chunk.items():
            final_state.update(node_output)

            msg = step_messages.get(node_name, f"{node_name} 执行中...")

            if node_name == "retriever":
                img_count = len(node_output.get("image_files") or [])
                msg = f"Retriever：检索完成，找到相关内容（含{img_count}张图片）"

            if node_name == "critic":
                score = node_output.get("critic_score")
                passed = node_output.get("passed", True)
                if score:
                    msg = f"Critic：{'评审通过' if passed else '不通过'}（{score:.1f}/10）"

            if node_name == "retry_counter":
                retry_count = node_output.get("retry_count", 1)
                msg = f"第{retry_count}次自我反思，重新生成..."

            print(f"[流式] {node_name} → {msg}")
            yield {"step": node_name, "message": msg, "data": {}}

    # 推送最终结果，包含图片文件列表
    image_files = final_state.get("image_files") or []
    compare_images = final_state.get("compare_images") or {}
    all_images = list(image_files)
    for imgs in compare_images.values():
        all_images.extend(imgs)

    yield {
        "step": "done",
        "message": "分析完成",
        "data": {
            "analysis": final_state.get("analysis", ""),
            "critic_score": final_state.get("critic_score"),
            "retry_count": final_state.get("retry_count", 0),
            "image_files": list(set(all_images))
        }
    }