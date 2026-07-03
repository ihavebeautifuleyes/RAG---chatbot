import config

import gradio as gr
import requests
import time

API_URL = "http://localhost:8000"

CUSTOM_CSS = """
.gradio-container {
    max-width: 900px !important;
    margin: auto !important;
    font-family: 'Inter', 'Segoe UI', sans-serif !important;
}

.header-container {
    text-align: center;
    padding: 20px 0 10px 0;
    border-bottom: 2px solid #e0e0e0;
    margin-bottom: 15px;
}

.header-container h1 {
    font-size: 2rem;
    font-weight: 700;
    color: #1a1a2e;
    margin: 0;
}

.header-container p {
    color: #6b7280;
    font-size: 0.95rem;
    margin-top: 5px;
}

.example-queries {
    background: #f0f4ff;
    border-radius: 10px;
    padding: 14px;
    margin-top: 10px;
}

.example-queries p {
    font-weight: 600;
    margin-bottom: 6px;
    color: #1a1a2e;
}

footer {
    display: none !important;
}
"""


def get_health():
    try:
        resp = requests.get(f"{API_URL}/health", timeout=5)
        if resp.status_code == 200:
            data = resp.json()
            return (
                f"Status: **Online** | "
                f"Documents: **{data['total_documents']:,}** | "
                f"Model: **{data['llm_model']}** | "
                f"Embeddings: **{data['embedding_model']}**"
            )
        return "Status: **Error** - API returned non-200"
    except Exception:
        return "Status: **Offline** - Cannot reach API at " + API_URL


def ask_question(message, history, session_id):
    if not message.strip():
        return "", history

    history.append({"role": "user", "content": message})

    try:
        resp = requests.post(
            f"{API_URL}/ask",
            json={"question": message, "session_id": session_id},
            timeout=120,
        )

        if resp.status_code == 200:
            data = resp.json()
            answer = data["answer"]
            sources = data.get("sources", [])
            api_time = data.get("response_time_ms", 0)

            source_text = ""
            if sources:
                source_text = "\n\n---\n**Sources:**\n"
                for i, s in enumerate(sources, 1):
                    title = s.get("title", "Unknown")
                    tags = s.get("tags", "")
                    score = s.get("relevance_score", 0)
                    a_score = s.get("answer_score", 0)
                    source_text += (
                        f"\n{i}. **{title}**\n"
                        f"   Tags: `{tags}` | "
                        f"Answer Score: {a_score} | "
                        f"Relevance: {score:.3f}\n"
                    )

            source_text += f"\n*Response time: {api_time:.0f}ms*"

            full_response = answer + source_text
            history.append({"role": "assistant", "content": full_response})
        else:
            history.append({
                "role": "assistant",
                "content": f"Error: API returned status {resp.status_code}\n{resp.text}"
            })

    except requests.exceptions.ConnectionError:
        history.append({
            "role": "assistant",
            "content": "Cannot connect to API. Make sure the server is running:\n```\npython main.py\n```"
        })
    except requests.exceptions.Timeout:
        history.append({
            "role": "assistant",
            "content": "Request timed out. The server may be overloaded. Try again."
        })
    except Exception as e:
        history.append({
            "role": "assistant",
            "content": f"Unexpected error: {str(e)}"
        })

    return "", history


def reset_chat(session_id):
    try:
        requests.post(f"{API_URL}/reset?session_id={session_id}", timeout=5)
    except Exception:
        pass
    return [], "Chat history cleared."


def set_example(example_text):
    return example_text


with gr.Blocks(title="Python Q&A Bot") as demo:

    gr.HTML("""
        <div class="header-container">
            <h1>Python Q&A Bot</h1>
            <p>RAG-powered programming assistant built on 412,000+ Stack Overflow Q&A pairs</p>
        </div>
    """)

    with gr.Row():
        status_display = gr.Markdown(value=get_health, every=30)

    with gr.Row():
        with gr.Column(scale=4):
            chatbot = gr.Chatbot(
                label="Chat",
                height=520,
                placeholder="Ask any Python question to get started...",
            )

            with gr.Row():
                msg = gr.Textbox(
                    placeholder="e.g., How to read a CSV file in Python?",
                    scale=5,
                    show_label=False,
                    container=False,
                    lines=1,
                )
                submit_btn = gr.Button("Send", variant="primary", scale=1, min_width=80)

            with gr.Row():
                clear_btn = gr.Button("Clear Chat", size="sm")
                session_id = gr.Textbox(
                    value="default",
                    label="Session ID",
                    scale=2,
                    info="Use different IDs for separate conversations",
                )

        with gr.Column(scale=1, min_width=220):
            gr.HTML("""<div class="example-queries"><p>Try these queries:</p></div>""")

            examples = [
                "How to read a CSV file in Python?",
                "Difference between list and tuple?",
                "How do decorators work?",
                "How to handle exceptions?",
                "Sort a dictionary by value",
                "What is the GIL?",
                "How to reverse a string?",
                "List comprehension vs map()",
                "How to merge two dictionaries?",
                "What are generators?",
            ]

            for ex in examples:
                btn = gr.Button(ex, size="sm", variant="secondary")
                btn.click(fn=set_example, inputs=[gr.State(ex)], outputs=[msg]).then(
                    fn=ask_question,
                    inputs=[msg, chatbot, session_id],
                    outputs=[msg, chatbot],
                )

    msg.submit(
        fn=ask_question,
        inputs=[msg, chatbot, session_id],
        outputs=[msg, chatbot],
    )

    submit_btn.click(
        fn=ask_question,
        inputs=[msg, chatbot, session_id],
        outputs=[msg, chatbot],
    )

    clear_btn.click(
        fn=reset_chat,
        inputs=[session_id],
        outputs=[chatbot, msg],
    )


if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        css=CUSTOM_CSS,
        theme=gr.themes.Soft(),
    )