"""sglang utilities: generate_fn wrappers for Engine and server backends.

Usage::

    from sglang import Engine
    from lite.infer.serving import make_engine_generate_fn

    # Wrap an Engine directly (quick-start / single-GPU)
    engine = Engine(model_path="Qwen/Qwen3-VL-4B-Instruct")
    generate_fn = make_engine_generate_fn(engine, {"max_new_tokens": 1024})

    # Or connect to a running server
    from lite.infer.serving import make_server_generate_fn
    generate_fn = make_server_generate_fn("http://localhost:30000", {"max_new_tokens": 1024})

Every generate fn here returns ``{"response": <text>, "finish_reason": <str>}``.
``finish_reason`` is the provider's own stop signal (``"stop"`` / ``"length"`` /
...), read by ``LiteBaseAgent._predict_with_details`` to tell a truncated turn
from a deliberate finish. It is never defaulted: a missing signal is
indistinguishable from a clean stop, so the backends index it and fail loudly.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import signal
import sys

import httpx

from lite.utils.path import project_root

_SERVE_SCRIPT = project_root() / "scripts" / "serve_sglang.py"
log = logging.getLogger(__name__)


def make_engine_generate_fn(engine, sampling_kwargs: dict):
    """Return an async generate function backed by a sglang ``Engine`` instance.

    Args:
        engine: A ``sglang.Engine`` instance.
        sampling_kwargs: Passed as ``sampling_params`` to ``engine.async_generate``.
    """
    async def generate(*, prompt: str, images, sampling_seed: int | None = None, **_) -> dict:
        # See make_server_generate_fn: a per-call seed overrides the frozen
        # sampling_kwargs; None → unchanged (back-compat); a caller-pinned
        # sampling_kwargs["sampling_seed"] wins over the per-call one.
        sp = (
            sampling_kwargs
            if sampling_seed is None or "sampling_seed" in sampling_kwargs
            else {**sampling_kwargs, "sampling_seed": sampling_seed}
        )
        out = await engine.async_generate(
            prompt=prompt,
            sampling_params=sp,
            image_data=images or None,
        )
        return {
            "response": out.get("text", ""),
            "finish_reason": out["meta_info"]["finish_reason"]["type"],
        }

    return generate


def make_server_generate_fn(server_url: str, sampling_kwargs: dict):
    """Return an async generate function that POSTs to a sglang server's /generate endpoint.

    Used by eval/sample scripts to connect to a server started via scripts/serve_sglang.py.

    Args:
        server_url: Base URL of the sglang server, e.g. "http://localhost:30000".
        sampling_kwargs: Passed as ``sampling_params`` in the request payload.
    """
    from lite.utils.image import encode_image_b64

    url = f"{server_url.rstrip('/')}/generate"
    # Shared client for connection pooling; lives for the process lifetime.
    # Not explicitly closed — acceptable for long-running eval/sample scripts.
    client = httpx.AsyncClient(
        timeout=httpx.Timeout(None),
        # High-concurrency rollout can exceed 64 in-flight requests; keep the client
        # pool from becoming an unintended bottleneck in front of sglang.
        limits=httpx.Limits(max_connections=256, max_keepalive_connections=256),
    )

    async def generate(*, prompt: str, images, sampling_seed: int | None = None, **_) -> dict:
        # Per-call ``sampling_seed`` (member-distinct, supplied by the rollout
        # caller) overrides the frozen ``sampling_kwargs`` so collect-mode
        # reproducibility can vary the seed per sample without rebuilding this fn.
        # ``None`` → payload unchanged (back-compat). A caller-PINNED
        # ``sampling_kwargs["sampling_seed"]`` wins over the per-call one — the same
        # "pinned seed wins" escape hatch the training path honors.
        sp = (
            sampling_kwargs
            if sampling_seed is None or "sampling_seed" in sampling_kwargs
            else {**sampling_kwargs, "sampling_seed": sampling_seed}
        )
        payload: dict = {"text": prompt, "sampling_params": sp}
        if images:
            payload["image_data"] = list(await asyncio.gather(
                *[asyncio.to_thread(encode_image_b64, img) for img in images]
            ))
        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                resp = await client.post(url, json=payload)
                resp.raise_for_status()
                body = resp.json()
                return {
                    "response": body.get("text", ""),
                    "finish_reason": body["meta_info"]["finish_reason"]["type"],
                }
            except (httpx.ReadError, httpx.ConnectError, httpx.RemoteProtocolError) as e:
                last_exc = e
                log.warning("sglang request failed (attempt %d/3): %s", attempt + 1, e)
                await asyncio.sleep(2 ** attempt)
        raise last_exc

    generate.close = client.aclose  # allow explicit cleanup if needed
    return generate


#: Sampling keys the ``openai`` backend forwards, by their sglang name -> request field.
#: ``top_k`` / ``min_p`` / ``repetition_penalty`` are vLLM extensions of the OpenAI API.
_OPENAI_SAMPLING_FIELDS = {
    "temperature": "temperature",
    "top_p": "top_p",
    "top_k": "top_k",
    "min_p": "min_p",
    "max_new_tokens": "max_tokens",
    "presence_penalty": "presence_penalty",
    "frequency_penalty": "frequency_penalty",
    "repetition_penalty": "repetition_penalty",
    "sampling_seed": "seed",
    "stop": "stop",
}


def openai_chat_messages(messages: list[dict], images: list) -> list[dict]:
    """Agent messages (``{"type": "image", "index": i}`` parts, dict tool-call
    arguments) -> OpenAI chat messages. Image parts take ``images`` in message
    order (the order ``AdapterBasedAgent`` binds them in) as PNG data URLs."""
    from lite.utils.image import encode_image_b64

    it = iter(images or [])
    out: list[dict] = []
    for msg in messages:
        m: dict = {"role": msg["role"]}
        content = msg.get("content")
        if isinstance(content, list):
            parts = []
            for p in content:
                kind = p.get("type")
                if kind == "image":
                    try:
                        img = next(it)
                    except StopIteration:
                        raise ValueError("more image parts than images") from None
                    url = img if isinstance(img, str) else encode_image_b64(img)
                    parts.append({"type": "image_url", "image_url": {"url": url}})
                elif kind == "text" or "text" in p:
                    parts.append({"type": "text", "text": p.get("text", "")})
            m["content"] = parts
        elif content is not None:
            m["content"] = content
        else:
            m["content"] = ""
        if msg.get("tool_calls"):
            m["tool_calls"] = [
                {"id": tc.get("id"), "type": "function",
                 "function": {"name": tc["function"]["name"],
                              "arguments": tc["function"]["arguments"]
                              if isinstance(tc["function"]["arguments"], str)
                              else json.dumps(tc["function"]["arguments"], ensure_ascii=False)}}
                for tc in msg["tool_calls"]
            ]
        if msg.get("tool_call_id"):
            m["tool_call_id"] = msg["tool_call_id"]
        out.append(m)
    if next(it, None) is not None:
        raise ValueError("more images than image parts")
    return out


def make_openai_chat_generate_fn(
    server_url: str,
    model_name: str,
    sampling_kwargs: dict,
    *,
    api_key: str | None = None,
    timeout_s: float | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
):
    """Return a generate function for an OpenAI-compatible chat server (vLLM).

    The agent's ``prompt`` is the request body as JSON (``{"messages", "tools"}``,
    see :mod:`lite.agents.models.minimax_m3.agent`); ``images`` fill its image
    parts in order. The server applies the chat template and parses the reply;
    the returned ``response`` is JSON ``{"content", "reasoning_content",
    "tool_calls": [{"name", "arguments"}]}`` and ``finish_reason`` is the
    server's (``stop`` / ``tool_calls`` / ``length``). A prompt the server
    rejects for its length ends the turn as ``length`` with an empty reply, like
    a truncated generation; other errors raise after three tries.
    """
    base = server_url.rstrip("/")
    url = f"{base}/chat/completions" if base.endswith("/v1") else f"{base}/v1/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    client = httpx.AsyncClient(
        timeout=httpx.Timeout(timeout_s),
        limits=httpx.Limits(max_connections=256, max_keepalive_connections=256),
        headers=headers,
        transport=transport,
    )
    fixed = {_OPENAI_SAMPLING_FIELDS[k]: v for k, v in sampling_kwargs.items()
             if k in _OPENAI_SAMPLING_FIELDS and v is not None}
    if fixed.get("top_k") in (-1, 0):
        fixed.pop("top_k")
    ignored = sorted(set(sampling_kwargs) - set(_OPENAI_SAMPLING_FIELDS))
    if ignored:
        log.warning("openai backend ignores sampling keys %s", ignored)

    async def generate(*, prompt: str, images, sampling_seed: int | None = None, **_) -> dict:
        body = json.loads(prompt)
        messages = await asyncio.to_thread(openai_chat_messages, body["messages"], images)
        payload: dict = {"model": model_name, "messages": messages, **fixed}
        if sampling_seed is not None and "seed" not in fixed:
            payload["seed"] = sampling_seed
        if body.get("tools"):
            payload["tools"] = body["tools"]
            payload["tool_choice"] = "auto"
        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                resp = await client.post(url, json=payload)
                if resp.status_code == 400 and "context length" in resp.text.lower():
                    log.warning("prompt over the server's context length: %s", resp.text[:300])
                    return {"response": json.dumps({"content": ""}), "finish_reason": "length"}
                resp.raise_for_status()
                out = resp.json()
                choice = out["choices"][0]
                msg = choice.get("message") or {}
                reply = {
                    "content": msg.get("content"),
                    "reasoning_content": msg.get("reasoning_content") or msg.get("reasoning"),
                    "tool_calls": [
                        {"name": (tc.get("function") or {}).get("name"),
                         "arguments": (tc.get("function") or {}).get("arguments")}
                        for tc in msg.get("tool_calls") or []
                    ],
                }
                return {
                    "response": json.dumps(reply, ensure_ascii=False),
                    "finish_reason": choice["finish_reason"],
                    "usage": out.get("usage"),
                }
            except (httpx.ReadError, httpx.ConnectError, httpx.RemoteProtocolError) as e:
                last_exc = e
            except httpx.HTTPStatusError as e:
                if e.response.status_code < 500:
                    raise
                last_exc = e
            log.warning("chat request failed (attempt %d/3): %s", attempt + 1, last_exc)
            await asyncio.sleep(2 ** attempt)
        raise last_exc

    generate.close = client.aclose
    return generate


async def start_server(
    model_id: str,
    model_path: str | None = None,
    engine_kwargs: dict | None = None,
) -> tuple[asyncio.subprocess.Process, str]:
    """Launch scripts/serve_sglang.py with --port 0 (auto-pick) and wait until healthy.

    Args:
        model_id: HuggingFace model ID (key in LOCAL_AGENTS).
        model_path: Override model path (e.g. a local checkpoint).
        engine_kwargs: Override sglang engine kwargs (e.g. ``{"tp_size": 4}``).

    Returns:
        ``(proc, server_url)`` where ``server_url`` is e.g. ``"http://localhost:30001"``.
        Caller is responsible for calling ``await stop_server(proc)`` when done.
    """
    cmd = [sys.executable, str(_SERVE_SCRIPT), "--model-id", model_id, "--port", "0"]
    if model_path is not None:
        cmd.extend(["--model-path", model_path])
    if engine_kwargs is not None:
        cmd.extend(["--engine-kwargs", json.dumps(engine_kwargs)])

    proc = await asyncio.create_subprocess_exec(
        *cmd, stdout=asyncio.subprocess.PIPE,
        start_new_session=True,  # own process group so stop_server can kill the tree
    )
    assert proc.stdout is not None

    # Read stdout until we see PORT=<port>
    while True:
        line = await proc.stdout.readline()
        if not line:
            raise RuntimeError("serve_sglang.py exited before printing PORT=")
        text = line.decode().strip()
        log.info("[serve_sglang.py] %s", text)
        if text.startswith("PORT="):
            port = int(text.split("=", 1)[1])
            break

    server_url = f"http://localhost:{port}"
    health_url = f"{server_url}/health"
    log.info("Waiting for sglang server at %s ...", health_url)

    # Drain stdout in background so serve_sglang.py doesn't block on pipe buffer
    async def _drain():
        async for _line in proc.stdout:
            pass
    drain_task = asyncio.create_task(_drain())
    drain_task.add_done_callback(lambda t: t.exception() if not t.cancelled() else None)

    async with httpx.AsyncClient(timeout=httpx.Timeout(5)) as hc:
        for _ in range(300):  # poll every 2s, up to 10 minutes
            await asyncio.sleep(2)
            if proc.returncode is not None:
                raise RuntimeError(f"sglang server exited early (code {proc.returncode})")
            try:
                resp = await hc.get(health_url)
                resp.raise_for_status()
                log.info("sglang server is ready at %s", server_url)
                return proc, server_url
            except (httpx.HTTPError, OSError):
                pass
    raise RuntimeError("sglang server did not become ready within 600s")


async def stop_server(
    proc: asyncio.subprocess.Process,
    *,
    generate_fn=None,
    timeout: float = 30.0,
) -> None:
    """Terminate the server process group (serve_sglang.py + sglang child).

    Two ordered steps so sglang's graceful-drain doesn't hang forever:

    1. If ``generate_fn`` is given, ``await generate_fn.close()`` first so the
       httpx client's TCP connections are closed before sglang sees SIGTERM.
       Without this, sglang's drain logic waits for clients that never
       disconnect (httpx is configured with ``timeout=None`` for long
       prefill) and the ``Gracefully exiting... Remaining number of
       requests N`` loop runs forever.
    2. SIGTERM the process group, then ``proc.wait()`` with a hard
       ``timeout`` (default 30s). On timeout, escalate to SIGKILL — handles
       the residual case where sglang ignored the disconnects too.
    """
    if generate_fn is not None and hasattr(generate_fn, "close"):
        try:
            await generate_fn.close()
        except Exception as e:
            log.warning("generate_fn.close() raised: %s", e)

    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return  # already exited
    try:
        await asyncio.wait_for(proc.wait(), timeout=timeout)
    except asyncio.TimeoutError:
        log.warning("sglang did not exit within %.0fs of SIGTERM; SIGKILL", timeout)
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        await proc.wait()


# ---------------------------------------------------------------------------
# Inference-entry helpers (shared by lite/infer/cli.py — one home for the
# local-model serving glue the rollout/sample scripts used to each inline)
# ---------------------------------------------------------------------------

#: Default sampling for local models. ``temperature=1.0`` matches slime's RL
#: default (avoids argmax mode-collapse when training data has any modal bias);
#: yaml ``agent_kwargs.sampling_kwargs`` and ``--sampling-kwargs`` override it.
DEFAULT_SAMPLING_KWARGS: dict = {"temperature": 1.0, "top_p": 1.0, "max_new_tokens": 2048}


def load_processor(model_path: str):
    """Load the HF processor for a local model (one home for every local backend)."""
    from transformers import AutoProcessor
    return AutoProcessor.from_pretrained(model_path, trust_remote_code=True)


def extract_sampling_kwargs(agent_kwargs: dict, cli_sampling_kwargs: dict | None) -> dict:
    """Resolve sampling params: ``DEFAULT_SAMPLING_KWARGS`` < yaml
    (``agent_kwargs['sampling_kwargs']``) < CLI ``--sampling-kwargs``.

    Pops ``sampling_kwargs`` out of *agent_kwargs* in place — it is a generate_fn
    concern consumed here, not an adapter kwarg.
    """
    return {
        **DEFAULT_SAMPLING_KWARGS,
        **(agent_kwargs.pop("sampling_kwargs", None) or {}),
        **(cli_sampling_kwargs or {}),
    }


def make_hf_generate_fn(model_path: str, processor, sampling_kwargs: dict):
    """In-process ``transformers`` generation (the ``hf`` backend — no server)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText

    try:
        hf_model = AutoModelForImageTextToText.from_pretrained(
            model_path, trust_remote_code=True, dtype=torch.bfloat16).to("cuda")
    except ValueError:
        hf_model = AutoModelForCausalLM.from_pretrained(
            model_path, trust_remote_code=True, dtype=torch.bfloat16).to("cuda")
    hf_model.eval()

    temperature = sampling_kwargs.get("temperature", 1.0)
    max_new_tokens = sampling_kwargs.get("max_new_tokens", 2048)

    @torch.no_grad()
    async def generate(*, prompt: str, images, **_) -> dict:
        inputs = processor(
            text=[prompt], images=images or None, return_tensors="pt", padding=True,
        ).to(hf_model.device)
        gen_kw: dict = dict(max_new_tokens=max_new_tokens, do_sample=temperature > 0,
                            pad_token_id=processor.tokenizer.eos_token_id)
        if temperature > 0:
            gen_kw["temperature"] = temperature
        prompt_len = inputs["input_ids"].shape[1]
        out_ids = hf_model.generate(**inputs, **gen_kw)
        new_ids = out_ids[0, prompt_len:]
        text = processor.batch_decode(out_ids[:, prompt_len:],
                                      skip_special_tokens=True)[0]
        # HF stops for exactly two reasons — eos, or the token budget — so reading
        # the last generated id is exact rather than a heuristic. The sglang
        # backends read the provider's own field; the consumer sees the same key.
        eos_id = processor.tokenizer.eos_token_id
        return {
            "response": text,
            "finish_reason": "stop" if int(new_ids[-1]) == eos_id else "length",
        }

    return generate


@contextlib.asynccontextmanager
async def local_model(
    model_id: str,
    *,
    model_path: str | None = None,
    backend: str = "sglang",
    engine_kwargs: dict | None = None,
    server_url: str | None = None,
    sampling_kwargs: dict,
    served_model_name: str | None = None,
):
    """Yield ``(processor, generate_fn)`` for a local model; tear down on exit.

    Backends:
      * ``"sglang"`` (default): connect to *server_url* (falling back to
        ``$SGLANG_SERVER_URL``), else auto-start ``scripts/serve_sglang.py`` and
        SIGTERM it on exit. This is the one place the start/connect/teardown
        dance lives (the rollout/sample scripts each used to inline it).
      * ``"hf"``: in-process ``transformers`` generation (no server).
      * ``"openai"``: an OpenAI-compatible server (vLLM) at *server_url*
        (falling back to ``$OPENAI_SERVER_URL``), reached through
        ``/v1/chat/completions`` as *served_model_name* (default *model_id*).
        No local processor (``None``): the server renders the chat template and
        parses the reply. Bearer token from ``$LITE_OPENAI_API_KEY``.
    """
    model_path = model_path or model_id
    if backend == "openai":
        url = server_url or os.environ.get("OPENAI_SERVER_URL")
        if not url:
            raise ValueError("the openai backend needs --sglang-server-url (or $OPENAI_SERVER_URL)")
        gen = make_openai_chat_generate_fn(
            url, served_model_name or model_id, sampling_kwargs,
            api_key=os.environ.get("LITE_OPENAI_API_KEY") or None,
        )
        try:
            yield None, gen
        finally:
            await gen.close()
        return
    processor = load_processor(model_path)
    if backend == "hf":
        yield processor, make_hf_generate_fn(model_path, processor, sampling_kwargs)
        return
    if backend != "sglang":
        raise ValueError(f"unknown local backend {backend!r} (expected 'sglang', 'hf' or 'openai')")

    proc = None
    gen = None
    url = server_url or os.environ.get("SGLANG_SERVER_URL")
    try:
        if not url:
            proc, url = await start_server(
                model_id, model_path=model_path, engine_kwargs=engine_kwargs)
        gen = make_server_generate_fn(url, sampling_kwargs)
        yield processor, gen
    finally:
        if proc is not None:
            await stop_server(proc, generate_fn=gen)
