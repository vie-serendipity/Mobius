"""Gradio chat client for Möbius."""

from __future__ import annotations

import json
import uuid

import gradio as gr
import httpx
import ray


def _build_chat_app(proxy_url: str, model: str) -> gr.Blocks:
    """Build Gradio chat app."""
    client = httpx.Client(
        base_url=proxy_url.rstrip("/"),
        timeout=httpx.Timeout(120.0),
        transport=httpx.HTTPTransport(retries=5),
    )

    def fetch_model_list() -> list[str]:
        try:
            resp = client.get("/admin/models")
            resp.raise_for_status()
            return [m["id"] for m in resp.json().get("data", [])]
        except Exception:
            return [model]

    def chat(
        message: str, history: list[dict], conv_id: str, selected_model: str
    ) -> str:
        messages = list(history) + [{"role": "user", "content": message}]
        resp = client.post(
            "/v1/chat/completions",
            json={"model": selected_model, "messages": messages},
            headers={"X-Conversation-Id": conv_id} if conv_id else {},
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]

    def get_status() -> str:
        try:
            resp = client.get("/admin/status")
            resp.raise_for_status()
            data = resp.json()
            return f"Pairs: {data['pairs']} | Conversations: {data['conversations']} | Samples: {data['training_samples']}"
        except Exception as e:
            return f"Error: {e}"

    def trigger_process() -> str:
        try:
            resp = client.post("/admin/process")
            resp.raise_for_status()
            result = resp.json().get("result", {})
            return f"✓ Processed {result.get('total_conversations', 0)} conversations\nSamples: {result.get('samples_generated', 0)}"
        except Exception as e:
            return f"Error: {e}"

    def trigger_train() -> str:
        try:
            resp = client.post("/admin/train")
            resp.raise_for_status()
            result = resp.json().get("result", {})
            return f"{'✓' if result.get('success') == 'True' else '✗'} {json.dumps(result, indent=2, ensure_ascii=False)}"
        except Exception as e:
            return f"Error: {e}"

    def get_models() -> str:
        try:
            resp = client.get("/admin/models")
            resp.raise_for_status()
            models = resp.json().get("data", [])
            if not models:
                return "No models loaded"
            return "Models:\n" + "\n".join(f"  • {m.get('id')}" for m in models)
        except Exception as e:
            return f"Error: {e}"

    def load_model(model_id: str) -> str:
        try:
            resp = client.post("/admin/models/load", json={"model_id": model_id})
            resp.raise_for_status()
            data = resp.json()
            if data.get("status") == "ok":
                return f"✓ Loaded: {model_id}"
            return f"✗ Failed: {data.get('message', 'Unknown error')}"
        except Exception as e:
            return f"Error: {e}"

    with gr.Blocks(title="Möbius Chat") as demo:
        gr.Markdown("## Möbius Chat")

        with gr.Tab("Chat"):
            with gr.Row():
                model_dropdown = gr.Dropdown(
                    label="Model",
                    choices=fetch_model_list(),
                    value=model,
                    allow_custom_value=True,
                )
                gr.Button("🔄").click(
                    fn=lambda: gr.update(choices=fetch_model_list()),
                    outputs=[model_dropdown],
                )

            conv_id = gr.Textbox(
                label="Conversation ID",
                value=lambda: uuid.uuid4().hex[:12],
            )
            gr.Button("🔄 New Chat").click(
                fn=lambda: uuid.uuid4().hex[:12],
                outputs=[conv_id],
            )

            gr.ChatInterface(fn=chat, additional_inputs=[conv_id, model_dropdown])

        with gr.Tab("Admin"):
            gr.Markdown("### Training Control")
            status_text = gr.Textbox(
                label="Status", value=get_status, interactive=False
            )
            gr.Button("🔄 Refresh").click(fn=get_status, outputs=[status_text])

            with gr.Row():
                process_btn = gr.Button("🔍 Process", variant="secondary")
                train_btn = gr.Button("🧠 Train", variant="primary")

            process_result = gr.Textbox(label="Result", interactive=False, lines=4)
            process_btn.click(fn=trigger_process, outputs=[process_result])

            train_result = gr.Textbox(label="Result", interactive=False, lines=4)
            train_btn.click(fn=trigger_train, outputs=[train_result])

            gr.Markdown("### Model Management")
            models_text = gr.Textbox(
                label="Models", value=get_models, interactive=False, lines=4
            )
            gr.Button("🔄 Refresh").click(fn=get_models, outputs=[models_text])

            model_input = gr.Textbox(
                label="Model ID", placeholder="Qwen/Qwen2.5-0.5B-Instruct"
            )
            load_btn = gr.Button("🚀 Load Model", variant="primary")
            load_result = gr.Textbox(label="Result", interactive=False)
            load_btn.click(fn=load_model, inputs=[model_input], outputs=[load_result])

    return demo


@ray.remote
class GradioServer:
    """Ray actor for Gradio UI."""

    def __init__(self, proxy_url: str, model: str, port: int = 7860):
        self._demo = _build_chat_app(proxy_url=proxy_url, model=model)
        self._port = port

    def launch(self) -> None:
        self._demo.launch(
            server_name="0.0.0.0",
            server_port=self._port,
            prevent_thread_lock=True,
        )

    def ready(self) -> bool:
        return True
