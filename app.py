import gradio as gr
from agent import run_agent


def query_agent(question: str):
    if not question.strip():
        return "Enter a research question to get started.", ""
    answer, trace = run_agent(question)
    return answer, "\n".join(trace)


with gr.Blocks(title="ScholarAgent", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        "# ScholarAgent\n"
        "Searches ArXiv, Semantic Scholar, and the web to produce a structured literature review. "
        "The trace panel shows which tools the agent called and in what order."
    )

    with gr.Row():
        question_box = gr.Textbox(
            label="Research Question",
            placeholder="e.g. What are the main approaches to reducing hallucinations in LLMs?",
            lines=2,
            scale=4
        )
        go_btn = gr.Button("Search", variant="primary", scale=1)

    with gr.Row():
        with gr.Column(scale=3):
            output = gr.Markdown(label="Literature Review")
        with gr.Column(scale=1):
            trace = gr.Textbox(label="Agent Trace", lines=22, interactive=False)

    go_btn.click(query_agent, inputs=question_box, outputs=[output, trace])
    question_box.submit(query_agent, inputs=question_box, outputs=[output, trace])

    gr.Examples(
        examples=[
            ["Advances in reinforcement learning from human feedback for LLMs"],
            ["State of the art in vision language models and multimodal learning"],
            ["Parameter efficient fine-tuning methods like LoRA and adapters"],
            ["LLM agent systems with tool use and multi-step planning"],
        ],
        inputs=question_box
    )


demo.launch()
