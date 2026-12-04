# SPDX-License-Identifier: Apache-2.0
"""Verify Qwen TP=2 store and replay through a Graid-only LMCache server.

Set LMCACHE_SGLANG_GRAID_URL and LMCACHE_SGLANG_GRAID_MP_URL to the HTTP
endpoints of dedicated SGLang and Graid-only MP servers. Provide the MP server
log as LMCACHE_SGLANG_GRAID_MP_LOG. Use Qwen3.8-Flash-Next with the original
chat template, cache reporting, and a context limit of at least 8192 tokens.
"""

# Standard
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen
import json
import os
import re
import secrets
import time

# Third Party
import pytest

_SGLANG = os.environ.get("LMCACHE_SGLANG_GRAID_URL")
_MP = os.environ.get("LMCACHE_SGLANG_GRAID_MP_URL")
_LOG = os.environ.get("LMCACHE_SGLANG_GRAID_MP_LOG")
_CACHE_MIN = 2304  # Exercise sparse attention beyond the 2048-token index budget.


def _request(base: str, path: str, payload: dict[str, Any] | None = None) -> bytes:
    """Read an HTTP response, using a JSON POST when a payload is supplied."""
    url = f"{base.rstrip('/')}{path}"
    request = Request(
        url,
        data=None if payload is None else json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=180) as response:
        return response.read()


@pytest.mark.skipif(
    not (_SGLANG and _MP and _LOG),
    reason="requires dedicated SGLang Qwen TP=2 and Graid-only LMCache servers",
)
def test_qsa_prefix_restores_on_both_tp_ranks() -> None:
    """Replay a sparse-attention prefix from Graid after clearing GPU cache."""
    assert _SGLANG and _MP and _LOG
    model = json.loads(_request(_SGLANG, "/v1/models"))["data"][0]["id"]
    storage = json.loads(_request(_MP, "/status"))["storage_manager"]
    assert storage["is_healthy"]
    assert set(storage["l1_capacity_bytes_by_backend"]) == {"gds"}
    assert storage["num_l2_adapters"] == 0
    log = Path(_LOG)
    log_offset = log.stat().st_size

    prompt = (
        f"The verification identifier is {secrets.token_hex(8)}.\n"
        + "The grass is green. The sky is blue. This line is filler. " * 280
        + "\nWhat color is the sky? Reply with the single word Blue."
    )
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 8,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    cold = json.loads(_request(_SGLANG, "/v1/chat/completions", payload))
    text = cold["choices"][0]["message"]["content"]
    assert text and text.strip()
    assert cold["usage"]["prompt_tokens"] > _CACHE_MIN
    assert not (cold["usage"].get("prompt_tokens_details") or {}).get("cached_tokens")

    deadline = time.monotonic() + 60
    while True:
        with log.open("rb") as source:
            source.seek(log_offset)
            records = source.read().decode(errors="replace")
        stored_tokens = sum(
            int(tokens)
            for tokens in re.findall(r"Stored (\d+) of \d+ requested tokens", records)
        )
        if stored_tokens >= 2 * _CACHE_MIN:
            break
        if time.monotonic() >= deadline:
            pytest.fail(
                f"Graid stores covered {stored_tokens} tokens across both ranks"
            )
        time.sleep(0.25)

    _request(_SGLANG, "/flush_cache?timeout=60", {})
    warm = json.loads(_request(_SGLANG, "/v1/chat/completions", payload))
    assert warm["choices"][0]["message"]["content"] == text
    cached = warm["usage"]["prompt_tokens_details"]["cached_tokens"]
    assert cached >= _CACHE_MIN
    deadline = time.monotonic() + 20
    while True:
        with log.open("rb") as source:
            source.seek(log_offset)
            records = source.read().decode(errors="replace")
        restores = [
            (int(tokens), device, worker)
            for tokens, device, worker in re.findall(
                r"Retrieved (\d+) tokens on (cuda:\d+) in [\d.]+ seconds "
                r"\(worker_id=(\d+), request_id=[^\)]+\)",
                records,
            )
            if int(tokens) >= _CACHE_MIN
        ]
        if {device for _, device, _ in restores} == {"cuda:0", "cuda:1"}:
            assert len({worker for _, _, worker in restores}) == 2
            print(
                f"Prompt {cold['usage']['prompt_tokens']} tokens, cached {cached}, "
                f"verified Graid restores {restores}"
            )
            return
        if time.monotonic() >= deadline:
            pytest.fail(f"Expected a completed Graid restore on both GPUs: {restores}")
        time.sleep(0.25)
