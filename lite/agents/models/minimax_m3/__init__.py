"""MiniMax-M3.1-Flash agent dialect package.

The model is served by vLLM (``vllm/vllm-openai:minimax-m31-flash``) with its
own ``minimax_m3`` tool-call and reasoning parsers, so this family talks to the
server through ``/v1/chat/completions`` (the ``openai`` local backend in
:mod:`lite.infer.serving`) instead of SGLang's ``/generate``.

Import leaf modules directly, or call :func:`lite.agents.bootstrap.register_all`
for built-in registration.
"""
