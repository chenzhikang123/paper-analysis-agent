import os
import datetime
import gradio as gr
from ingest import ingest_pdf
from tools import get_all_sources
from graph import run_analysis
from config import UPLOAD_DIR, OUTPUT_DIR

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

css = """
footer { display: none !important; }
.header {
    background: #5b5bd6;
    padding: 20px 28px;
    border-radius: 10px;
    margin-bottom: 16px;
}
.header h2 {
    color: white !important;
    margin: 0 0 4px 0;
    font-size: 20px;
    font-weight: 600;
}
.header p {
    color: rgba(255,255,255,0.8) !important;
    margin: 0;
    font-size: 13px;
}
"""


def upload_and_ingest(file):
    if file is None:
        choices = get_all_sources()
        return "请选择PDF文件", gr.update(choices=choices), gr.update(choices=choices)
    try:
        filename = os.path.basename(file)
        save_path = os.path.join(UPLOAD_DIR, filename)
        with open(file, "rb") as src, open(save_path, "wb") as dst:
            dst.write(src.read())
        ingest_pdf(save_path)
        choices = get_all_sources()
        return f"✅ {filename} 入库成功", gr.update(choices=choices), gr.update(choices=choices)
    except Exception as e:
        choices = get_all_sources()
        return f"❌ {str(e)}", gr.update(choices=choices), gr.update(choices=choices)


def refresh_papers():
    choices = get_all_sources()
    return gr.update(choices=choices), gr.update(choices=choices)


def single_analyze(query, selected_paper, chatbot, history_state):
    if not query.strip():
        yield chatbot, "", history_state
        return

    chatbot = chatbot or []
    history_state = history_state or []

    if not selected_paper:
        chatbot.append({"role": "user", "content": query})
        chatbot.append({"role": "assistant", "content": "⚠️ 请先在左侧选择一篇论文"})
        yield chatbot, "", history_state
        return

    turns = len(history_state) // 2
    tip = f"（第{turns+1}轮对话）" if turns > 0 else ""
    chatbot.append({"role": "user", "content": query})
    chatbot.append({"role": "assistant", "content": f"🔍 分析中...{tip}"})
    yield chatbot, "", history_state

    try:
        result = run_analysis(
            query,
            mode="single",
            selected_papers=[selected_paper],
            conversation_history=history_state
        )
        analysis = result.get("analysis", "分析失败")
        score = result.get("critic_score")
        retries = result.get("retry_count", 0)

        footer = f"\n\n---\n📊 Critic评分：{score:.1f}/10" if score else ""
        if retries > 0:
            footer += f"　·　🔄 自我反思 {retries} 次"

        chatbot[-1] = {"role": "assistant", "content": analysis + footer}
        history_state = history_state + [
            {"role": "user", "content": query},
            {"role": "assistant", "content": analysis[:600]}
        ]
    except Exception as e:
        chatbot[-1] = {"role": "assistant", "content": f"❌ 出错：{str(e)}"}

    yield chatbot, "", history_state


def compare_analyze(query, selected_papers, chatbot, history_state):
    if not query.strip():
        yield chatbot, "", history_state
        return

    chatbot = chatbot or []
    history_state = history_state or []

    if not selected_papers or len(selected_papers) < 2:
        chatbot.append({"role": "user", "content": query})
        chatbot.append({"role": "assistant", "content": "⚠️ 请至少勾选两篇论文"})
        yield chatbot, "", history_state
        return

    turns = len(history_state) // 2
    tip = f"（第{turns+1}轮）" if turns > 0 else ""
    paper_list = "、".join([f"《{p}》" for p in selected_papers])
    chatbot.append({"role": "user", "content": query})
    chatbot.append({"role": "assistant", "content": f"🔍 对比 {paper_list}...{tip}"})
    yield chatbot, "", history_state

    try:
        result = run_analysis(
            query,
            mode="compare",
            selected_papers=selected_papers,
            conversation_history=history_state
        )
        analysis = result.get("analysis", "分析失败")
        score = result.get("critic_score")
        retries = result.get("retry_count", 0)

        footer = f"\n\n---\n📊 Critic评分：{score:.1f}/10" if score else ""
        if retries > 0:
            footer += f"　·　🔄 自我反思 {retries} 次"

        chatbot[-1] = {"role": "assistant", "content": analysis + footer}
        history_state = history_state + [
            {"role": "user", "content": query},
            {"role": "assistant", "content": analysis[:600]}
        ]
    except Exception as e:
        chatbot[-1] = {"role": "assistant", "content": f"❌ 出错：{str(e)}"}

    yield chatbot, "", history_state


def clear_chat():
    return [], "", []


def export_report(chatbot):
    if not chatbot:
        return gr.update(value="暂无内容可导出", visible=True)
    try:
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        path = os.path.join(OUTPUT_DIR, f"report_{ts}.md")
        with open(path, "w", encoding="utf-8") as f:
            f.write(f"# 论文分析报告\n\n生成时间：{ts}\n\n---\n\n")
            for msg in chatbot:
                role = "用户" if msg["role"] == "user" else "分析结果"
                f.write(f"## {role}\n\n{msg['content']}\n\n---\n\n")
        return gr.update(value=f"✅ 已导出：{path}", visible=True)
    except Exception as e:
        return gr.update(value=f"❌ {str(e)}", visible=True)


with gr.Blocks(title="多智能体论文分析系统") as demo:

    single_history = gr.State([])
    compare_history = gr.State([])

    gr.HTML("""
    <div class="header">
        <h2>多智能体科研论文深度分析系统</h2>
        <p>LangGraph &nbsp;·&nbsp; Qwen3-30B &nbsp;·&nbsp;
           Qwen3-Embedding &nbsp;·&nbsp; RAG + Rerank &nbsp;·&nbsp;
           Self-Reflection &nbsp;·&nbsp; 多轮对话记忆</p>
    </div>
    """)

    with gr.Row():

        # ===== 左侧 =====
        with gr.Column(scale=1, min_width=280):

            gr.Markdown("### 论文管理")
            file_upload = gr.File(
                label="上传PDF论文",
                file_types=[".pdf"],
                type="filepath"
            )
            upload_btn = gr.Button("入库", variant="primary")
            upload_status = gr.Textbox(
                label="状态",
                interactive=False,
                lines=1,
                max_lines=2
            )

            gr.Markdown("---")
            gr.Markdown("### 已入库论文")

            gr.Markdown("**单篇分析（单选）**")
            single_paper_radio = gr.Radio(
                choices=get_all_sources(),
                label="",
                interactive=True,
                show_label=False
            )

            gr.Markdown("**对比分析（多选，至少2篇）**")
            compare_paper_checkbox = gr.CheckboxGroup(
                choices=get_all_sources(),
                label="",
                interactive=True,
                show_label=False
            )

            refresh_btn = gr.Button("刷新列表", variant="secondary", size="sm")

        # ===== 右侧 =====
        with gr.Column(scale=2):
            with gr.Tabs():

                # 单篇
                with gr.TabItem("单篇深度分析"):

                    gr.Markdown(
                        "选中左侧一篇论文提问，Agent只在该论文范围内检索。"
                        "**支持多轮追问，记忆上下文。**"
                    )

                    single_chatbot = gr.Chatbot(
                        label="分析结果",
                        height=460,
                        placeholder="选择左侧论文后提问，可持续追问"
                    )

                    with gr.Row():
                        single_input = gr.Textbox(
                            placeholder="输入问题，可追问上一轮内容...",
                            label="",
                            show_label=False,
                            scale=4,
                            lines=2,
                            max_lines=5
                        )
                        single_submit = gr.Button("分析", variant="primary", scale=1)

                    with gr.Row():
                        single_clear = gr.Button("清空对话", size="sm", variant="secondary")
                        single_export_btn = gr.Button("导出报告", size="sm", variant="secondary")

                    single_export_status = gr.Textbox(
                        interactive=False,
                        visible=False,
                        show_label=False
                    )

                    gr.Examples(
                        examples=[
                            ["这篇论文的主要创新点是什么？"],
                            ["实验结果如何？和其他方法相比有什么优势？"],
                            ["有哪些局限性和不足？"],
                            ["请给出具体的改进建议"],
                            ["使用了哪些数据集和评估指标？"],
                        ],
                        inputs=[single_input],
                        label="示例问题（点击填入）"
                    )

                # 对比
                with gr.TabItem("多篇对比分析"):

                    gr.Markdown(
                        "勾选左侧多篇论文，Agent分别检索后横向对比。"
                        "**支持多轮追问，记忆上下文。**"
                    )

                    compare_chatbot = gr.Chatbot(
                        label="对比结果",
                        height=460,
                        placeholder="勾选至少两篇论文后提问，可持续追问"
                    )

                    with gr.Row():
                        compare_input = gr.Textbox(
                            placeholder="输入对比问题，可追问...",
                            label="",
                            show_label=False,
                            scale=4,
                            lines=2,
                            max_lines=5
                        )
                        compare_submit = gr.Button("对比分析", variant="primary", scale=1)

                    with gr.Row():
                        compare_clear = gr.Button("清空对话", size="sm", variant="secondary")
                        compare_export_btn = gr.Button("导出报告", size="sm", variant="secondary")

                    compare_export_status = gr.Textbox(
                        interactive=False,
                        visible=False,
                        show_label=False
                    )

                    gr.Examples(
                        examples=[
                            ["这几篇论文的核心方法有什么异同？"],
                            ["对比实验结果，哪篇性能最好？"],
                            ["从工程落地角度看哪篇最实用？"],
                            ["各自的局限性是什么？有没有互补之处？"],
                            ["在轻量化设计上各有什么特点？"],
                        ],
                        inputs=[compare_input],
                        label="示例对比问题（点击填入）"
                    )

    # ===== 事件绑定 =====

    upload_btn.click(
        fn=upload_and_ingest,
        inputs=[file_upload],
        outputs=[upload_status, single_paper_radio, compare_paper_checkbox]
    )
    refresh_btn.click(
        fn=refresh_papers,
        outputs=[single_paper_radio, compare_paper_checkbox]
    )

    single_submit.click(
        fn=single_analyze,
        inputs=[single_input, single_paper_radio, single_chatbot, single_history],
        outputs=[single_chatbot, single_input, single_history]
    )
    single_input.submit(
        fn=single_analyze,
        inputs=[single_input, single_paper_radio, single_chatbot, single_history],
        outputs=[single_chatbot, single_input, single_history]
    )
    single_clear.click(fn=clear_chat, outputs=[single_chatbot, single_input, single_history])
    single_export_btn.click(
        fn=export_report,
        inputs=[single_chatbot],
        outputs=[single_export_status]
    )

    compare_submit.click(
        fn=compare_analyze,
        inputs=[compare_input, compare_paper_checkbox, compare_chatbot, compare_history],
        outputs=[compare_chatbot, compare_input, compare_history]
    )
    compare_input.submit(
        fn=compare_analyze,
        inputs=[compare_input, compare_paper_checkbox, compare_chatbot, compare_history],
        outputs=[compare_chatbot, compare_input, compare_history]
    )
    compare_clear.click(fn=clear_chat, outputs=[compare_chatbot, compare_input, compare_history])
    compare_export_btn.click(
        fn=export_report,
        inputs=[compare_chatbot],
        outputs=[compare_export_status]
    )


if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        inbrowser=True,
        theme=gr.themes.Soft(),
        css=css
    )