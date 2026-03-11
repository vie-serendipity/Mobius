"""Möbius — deploy services on Ray cluster."""

from __future__ import annotations

import argparse
import atexit
import logging
import os
import time

import ray
from ray import serve

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(name)s %(levelname)s %(message)s",
)
logger = logging.getLogger(__name__)

_inference_actor = None
_serve_deployed = False


def _cleanup():
    """Release all remote resources."""
    global _inference_actor, _serve_deployed

    if _serve_deployed:
        try:
            serve.delete("proxy")
            serve.shutdown()
        except Exception:
            pass
        _serve_deployed = False

    if _inference_actor:
        try:
            ray.get(_inference_actor.stop.remote(), timeout=30)
        except Exception:
            pass
        _inference_actor = None


def main():
    global _inference_actor, _serve_deployed

    parser = argparse.ArgumentParser(description="Möbius — self-evolving LLM")
    parser.add_argument("--ray-address", default="auto")
    parser.add_argument("--proxy-port", type=int, default=9000)
    parser.add_argument("--client-port", type=int, default=7860)
    parser.add_argument("--model-store", default="/mnt/mobius/model_store")

    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--inference-url", help="Connect to existing inference service")
    group.add_argument("--model", help="Auto-start vLLM with this model")

    args = parser.parse_args()

    from mobius.inference.inference_server import VLLMServer
    from mobius.orchestrator.orchestrator import Orchestrator
    from mobius.proxy.server import ProxyServer
    from mobius.registry.model_registry import ModelRegistry
    from mobius.ui.app import GradioServer

    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    runtime_env = {
        "working_dir": project_root,
        "uv": "requirements-gpu.txt",
        "env_vars": {"VLLM_USE_MODELSCOPE": "True"},
        "excludes": ["*.md"],
    }
    ray.init(address=args.ray_address, runtime_env=runtime_env)
    atexit.register(_cleanup)

    # Start model registry
    model_registry = ModelRegistry.options(name="model_registry").remote(
        store_path=args.model_store
    )
    ray.get(model_registry.list_model_ids.remote())

    # Start inference
    inference_server_actor_name = None
    if args.model:
        inference_server_actor_name = "vllm_server"
        _inference_actor = VLLMServer.options(name=inference_server_actor_name).remote(
            model=args.model
        )
        ray.get(_inference_actor.ready.remote())
        inference_url = ray.get(_inference_actor.get_url.remote())
    else:
        inference_url = args.inference_url

    # Start orchestrator
    orch = Orchestrator.options(name="orchestrator").remote(
        inference_url=inference_url,
        model=args.model,
        model_store_path=args.model_store,
    )
    ray.get(orch.get_pair_count.remote())

    # Deploy proxy
    proxy = ProxyServer.bind(
        inference_url=inference_url,
        inference_server_actor=inference_server_actor_name,
        model_registry_actor="model_registry",
    )
    serve.start(http_options={"host": "0.0.0.0", "port": args.proxy_port})
    serve.run(proxy, name="proxy", route_prefix="/")
    _serve_deployed = True

    head_ip = ray.get_runtime_context().gcs_address.split(":")[0]
    proxy_url = f"http://{head_ip}:{args.proxy_port}"

    # Start Gradio UI
    gradio = GradioServer.remote(
        proxy_url=proxy_url,
        model=args.model or "default",
        port=args.client_port,
    )
    ray.get(gradio.launch.remote())
    logger.info(
        "Möbius ready: proxy=%s, ui=http://%s:%d", proxy_url, head_ip, args.client_port
    )

    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
