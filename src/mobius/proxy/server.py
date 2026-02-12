"""Reverse proxy — forwards OpenAI-compatible requests to inference service."""

from __future__ import annotations

import logging
from typing import AsyncIterator

import httpx
import ray
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from ray import serve

from mobius.proxy.tee import TeeMiddleware

logger = logging.getLogger(__name__)

app = FastAPI(title="Möbius Proxy")
app.add_middleware(TeeMiddleware)


@serve.deployment
@serve.ingress(app)
class ProxyServer:
    def __init__(
        self,
        inference_url: str,
        inference_server_actor: str | None = None,
        model_registry_actor: str | None = None,
    ):
        self.client = httpx.AsyncClient(
            base_url=inference_url.rstrip("/"),
            timeout=httpx.Timeout(120.0),
        )
        self.inference_server_actor = inference_server_actor
        self.model_registry_actor = model_registry_actor

    async def __del__(self):
        await self.client.aclose()

    # ── Admin endpoints ───────────────────────────────────────────────────

    @app.get("/admin/status")
    async def admin_status(self) -> JSONResponse:
        """Get current Orchestrator status."""
        try:
            orch = ray.get_actor("orchestrator")
            return JSONResponse(
                {
                    "status": "ok",
                    "pairs": ray.get(orch.get_pair_count.remote()),
                    "conversations": ray.get(orch.get_conversation_count.remote()),
                    "training_samples": len(
                        ray.get(orch.get_training_samples.remote())
                    ),
                }
            )
        except ValueError:
            return JSONResponse(
                {"status": "error", "message": "Orchestrator not found"},
                status_code=503,
            )

    # TODO: Processing and training should be automated; handlers added here for manual debugging
    @app.post("/admin/process")
    async def admin_process(self) -> JSONResponse:
        """Process collected conversations."""
        try:
            orch = ray.get_actor("orchestrator")
            result = await orch.analyze_conversations.remote()
            return JSONResponse({"status": "ok", "result": result})
        except ValueError:
            return JSONResponse(
                {"status": "error", "message": "Orchestrator not found"},
                status_code=503,
            )

    @app.post("/admin/train")
    async def admin_train(self) -> JSONResponse:
        """Trigger training."""
        try:
            orch = ray.get_actor("orchestrator")
            result = await orch.train.remote()
            return JSONResponse({"status": "ok", "result": result})
        except ValueError:
            return JSONResponse(
                {"status": "error", "message": "Orchestrator not found"},
                status_code=503,
            )

    @app.get("/admin/models")
    async def admin_models(self) -> JSONResponse:
        """List available models."""
        try:
            resp = await self.client.get("/v1/models")
            resp.raise_for_status()
            return JSONResponse(resp.json())
        except Exception as e:
            return JSONResponse({"status": "error", "message": str(e)}, status_code=500)

    @app.post("/admin/models/load")
    async def admin_load_model(self, request: Request) -> JSONResponse:
        """Load a different model."""
        if not self.inference_server_actor:
            return JSONResponse(
                {
                    "status": "error",
                    "message": "Model loading only supported when vLLM is managed by Möbius",
                },
                status_code=400,
            )

        try:
            body = await request.json()
            model_id = body.get("model_id")
            if not model_id:
                return JSONResponse(
                    {"status": "error", "message": "model_id is required"},
                    status_code=400,
                )

            vllm_server = ray.get_actor(self.inference_server_actor)
            success = await vllm_server.load_model.remote(
                model_id,
                model_registry_actor=self.model_registry_actor,
            )

            if success:
                return JSONResponse({"status": "ok", "model": model_id})
            return JSONResponse(
                {"status": "error", "message": "Failed to load model"},
                status_code=500,
            )
        except ValueError:
            return JSONResponse(
                {"status": "error", "message": "vLLM server actor not found"},
                status_code=503,
            )

    # ── Proxy endpoint ────────────────────────────────────────────────────

    @app.api_route(
        "/{path:path}",
        methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS", "HEAD"],
    )
    async def proxy(self, request: Request, path: str) -> Response:
        if path.startswith("admin/"):
            return Response(status_code=404)

        url = f"/{path}"
        if request.url.query:
            url = f"{url}?{request.url.query}"

        body = await request.body()
        headers = dict(request.headers)
        headers.pop("host", None)

        upstream_req = self.client.build_request(
            method=request.method,
            url=url,
            headers=headers,
            content=body,
        )
        upstream_resp = await self.client.send(upstream_req, stream=True)

        content_type = upstream_resp.headers.get("content-type", "")
        if "text/event-stream" in content_type:
            return StreamingResponse(
                content=_stream_response(upstream_resp),
                status_code=upstream_resp.status_code,
                headers=dict(upstream_resp.headers),
                media_type=content_type,
            )

        response_body = await upstream_resp.aread()
        await upstream_resp.aclose()
        return Response(
            content=response_body,
            status_code=upstream_resp.status_code,
            headers=dict(upstream_resp.headers),
            media_type=content_type or None,
        )


async def _stream_response(upstream_resp: httpx.Response) -> AsyncIterator[bytes]:
    try:
        async for chunk in upstream_resp.aiter_bytes():
            yield chunk
    finally:
        await upstream_resp.aclose()
