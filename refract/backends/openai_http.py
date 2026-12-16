"""Generic OpenAI-compatible HTTP backend for REFRACT.

Zero-dependency (Python stdlib only) HTTP client that talks to any
OpenAI-compatible inference server (llama-server, mlx_lm.server, vLLM
serve, SGLang, LM Studio, Ollama, or custom servers) over
``/v1/chat/completions`` and ``/v1/models``.

Dual-server routing
-------------------

When evaluating two server configurations side-by-side (for example an
fp16-KV reference server and a quantized-KV candidate server), point the
backend at both endpoints via ``REFRACT_OPENAI_REF_URL`` and
``REFRACT_OPENAI_CAND_URL``:

  - Requests whose ``kv_config_str`` matches ``REFRACT_OPENAI_REF_KV``
    (default ``ctk=f16,ctv=f16``) route to ``REFRACT_OPENAI_REF_URL``.
  - All other ``kv_config_str`` values route to ``REFRACT_OPENAI_CAND_URL``.
  - ``run_kld`` queries both endpoints directly on the same corpus chunks
    using teacher-forced ``logprobs=true, top_logprobs=K`` next-token
    distributions.

Single-server mode (``REFRACT_OPENAI_URL``) works for completion,
trajectory, R-NIAH, PLAD, and self-consistency floor checks.

Env knobs
---------

  REFRACT_OPENAI_URL               single-server base URL
                                   (default http://127.0.0.1:8000)
  REFRACT_OPENAI_REF_URL           reference server base URL
  REFRACT_OPENAI_CAND_URL          candidate server base URL
  REFRACT_OPENAI_REF_KV            kv_config_str treated as reference
                                   (default ctk=f16,ctv=f16)
  REFRACT_OPENAI_API_KEY           optional Bearer token
  REFRACT_OPENAI_MODEL             optional model id override (else /v1/models)
  REFRACT_OPENAI_TIMEOUT           per-request timeout in seconds (default 600)
  REFRACT_OPENAI_KLD_TOPK          top_logprobs K for KLD@D, 1..20 (default 20)
  REFRACT_OPENAI_DISABLE_THINKING  set to 0/false to omit
                                   chat_template_kwargs.enable_thinking=false
"""

from __future__ import annotations

import json
import math
import os
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Optional

from .base import (
    Backend,
    BackendCapabilityError,
    CompletionResult,
    KLDResult,
    TrajectoryResult,
)


def _normalize_kv(kv_str: str) -> str:
    parts = [p.strip().lower() for p in kv_str.split(",") if p.strip()]
    return ",".join(sorted(parts))


def _is_truthy(val: Optional[str], *, default: bool) -> bool:
    if val is None or val == "":
        return default
    return val.strip().lower() not in ("0", "false", "no", "off")


def _headers() -> dict[str, str]:
    hdrs = {"Content-Type": "application/json", "Accept": "application/json"}
    api_key = os.environ.get("REFRACT_OPENAI_API_KEY", "").strip()
    if api_key:
        hdrs["Authorization"] = f"Bearer {api_key}"
    return hdrs


def _request_json(
    url: str,
    path: str,
    body: Optional[dict[str, Any]] = None,
    *,
    timeout_s: float = 600.0,
) -> dict[str, Any]:
    full_url = url.rstrip("/") + path
    data = json.dumps(body).encode("utf-8") if body is not None else None
    method = "POST" if body is not None else "GET"
    req = urllib.request.Request(full_url, data=data, headers=_headers(), method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return json.loads(raw)
    except urllib.error.HTTPError as exc:
        err_body = ""
        try:
            err_body = exc.read().decode("utf-8", errors="replace")[:300]
        except Exception:
            pass
        raise BackendCapabilityError(
            f"OpenAI HTTP {method} {full_url} returned {exc.code}: {err_body}"
        ) from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise BackendCapabilityError(
            f"OpenAI HTTP server unreachable at {full_url}: {exc}. "
            f"Set REFRACT_OPENAI_URL (or REFRACT_OPENAI_REF_URL / "
            f"REFRACT_OPENAI_CAND_URL) to a running server."
        ) from exc


def _resolve_url(kv_config_str: str) -> str:
    ref_url = os.environ.get("REFRACT_OPENAI_REF_URL", "").strip().rstrip("/")
    cand_url = os.environ.get("REFRACT_OPENAI_CAND_URL", "").strip().rstrip("/")
    if ref_url and cand_url:
        ref_kv = os.environ.get("REFRACT_OPENAI_REF_KV", "ctk=f16,ctv=f16")
        if _normalize_kv(kv_config_str) == _normalize_kv(ref_kv):
            return ref_url
        return cand_url
    if ref_url:
        return ref_url
    if cand_url:
        return cand_url
    return os.environ.get("REFRACT_OPENAI_URL", "http://127.0.0.1:8000").strip().rstrip("/")


def _default_timeout() -> float:
    return float(os.environ.get("REFRACT_OPENAI_TIMEOUT", "600"))


def _kld_topk() -> int:
    raw = int(os.environ.get("REFRACT_OPENAI_KLD_TOPK", "20"))
    return max(1, min(raw, 20))


def _kld_from_logprobs(
    ref_top: dict[str, float],
    cand_top: dict[str, float],
) -> tuple[float, float, bool]:
    """Compute (kl_nats, rms_dp, same_top1) from two token->logprob maps.

    Returns bit-exact 0.0 nats and 0.0 rms_dp when both maps are identical.
    """
    if not ref_top or not cand_top:
        return 0.0, 0.0, False

    ref_top1 = max(ref_top.items(), key=lambda kv: kv[1])[0]
    cand_top1 = max(cand_top.items(), key=lambda kv: kv[1])[0]
    same_top1 = ref_top1 == cand_top1

    if ref_top == cand_top:
        return 0.0, 0.0, True

    keys = sorted(set(ref_top.keys()) | set(cand_top.keys()))
    eps = 1e-12

    ref_probs = {k: math.exp(v) for k, v in ref_top.items()}
    cand_probs = {k: math.exp(v) for k, v in cand_top.items()}

    # Renormalize over the union support with tiny floor for unseen tokens so
    # KL(P || Q) is always finite and non-negative.
    p_raw = [max(ref_probs.get(k, 0.0), eps) for k in keys]
    q_raw = [max(cand_probs.get(k, 0.0), eps) for k in keys]
    p_sum = sum(p_raw)
    q_sum = sum(q_raw)
    p = [v / p_sum for v in p_raw]
    q = [v / q_sum for v in q_raw]

    kl = sum(pi * math.log(pi / qi) for pi, qi in zip(p, q))
    kl = max(0.0, kl)
    rms_dp = math.sqrt(sum((pi - qi) ** 2 for pi, qi in zip(p, q)) / len(keys))
    return kl, rms_dp, same_top1


def _extract_top_logprobs(choice: dict[str, Any]) -> dict[str, float]:
    """Extract {token_str: logprob} for the first generated token."""
    lp = choice.get("logprobs") or {}
    content = lp.get("content") or []
    if not content:
        return {}
    first = content[0]
    out: dict[str, float] = {}
    for entry in first.get("top_logprobs") or []:
        tok = entry.get("token")
        val = entry.get("logprob")
        if tok is not None and val is not None:
            out[str(tok)] = float(val)
    if not out and first.get("token") is not None and first.get("logprob") is not None:
        out[str(first["token"])] = float(first["logprob"])
    return out


class OpenAIHttpBackend(Backend):
    """Zero-dependency OpenAI-compatible HTTP backend."""

    name = "openai-http"

    def __init__(self) -> None:
        self._model_cache: dict[str, str] = {}
        self._piece_vocab: dict[str, int] = {}

    def _model_id(self, url: str, model: Path) -> str:
        override = os.environ.get("REFRACT_OPENAI_MODEL", "").strip()
        if override:
            return override
        if url in self._model_cache:
            return self._model_cache[url]
        try:
            data = _request_json(url, "/v1/models", body=None, timeout_s=30.0)
            items = data.get("data") or []
            if items and items[0].get("id"):
                mid = str(items[0]["id"])
                self._model_cache[url] = mid
                return mid
        except Exception:
            pass
        fallback = model.name if str(model) else "default"
        self._model_cache[url] = fallback
        return fallback

    def _piece_to_id(self, piece: str) -> int:
        idx = self._piece_vocab.get(piece)
        if idx is None:
            idx = len(self._piece_vocab) + 1
            self._piece_vocab[piece] = idx
        return idx

    def _build_chat_body(
        self,
        *,
        url: str,
        model: Path,
        prompt: str,
        n_predict: int,
        temperature: float,
        seed: int,
        system: Optional[str],
        reasoning: str,
        logprobs: bool = False,
        top_logprobs: Optional[int] = None,
    ) -> dict[str, Any]:
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        body: dict[str, Any] = {
            "model": self._model_id(url, model),
            "messages": messages,
            "max_tokens": n_predict,
            "temperature": temperature,
            "seed": seed,
        }
        if logprobs:
            body["logprobs"] = True
            if top_logprobs is not None:
                body["top_logprobs"] = top_logprobs
        disable_thinking = _is_truthy(
            os.environ.get("REFRACT_OPENAI_DISABLE_THINKING"),
            default=(reasoning == "off"),
        )
        if disable_thinking:
            body["chat_template_kwargs"] = {"enable_thinking": False}
        return body

    def run_completion(
        self,
        *,
        model: Path,
        prompt: str,
        kv_config_str: str,
        n_predict: int = 128,
        ctx: int = 512,
        n_gpu_layers: int = 99,
        seed: int = 42,
        temperature: float = 0.0,
        timeout: float = 300.0,
        apply_chat_template: bool = True,
        system: Optional[str] = None,
        reasoning: str = "off",
    ) -> CompletionResult:
        url = _resolve_url(kv_config_str)
        timeout_s = max(timeout, 1.0)
        if apply_chat_template:
            body = self._build_chat_body(
                url=url,
                model=model,
                prompt=prompt,
                n_predict=n_predict,
                temperature=temperature,
                seed=seed,
                system=system,
                reasoning=reasoning,
            )
            j = _request_json(url, "/v1/chat/completions", body, timeout_s=timeout_s)
            choice = (j.get("choices") or [{}])[0]
            text = (choice.get("message") or {}).get("content") or ""
            n_tok = int((j.get("usage") or {}).get("completion_tokens") or 0)
            return CompletionResult(text=text, n_tokens=n_tok, metadata={"url": url})

        raw_body: dict[str, Any] = {
            "model": self._model_id(url, model),
            "prompt": prompt,
            "max_tokens": n_predict,
            "temperature": temperature,
            "seed": seed,
        }
        try:
            j = _request_json(url, "/v1/completions", raw_body, timeout_s=timeout_s)
            choice = (j.get("choices") or [{}])[0]
            text = choice.get("text") or ""
            n_tok = int((j.get("usage") or {}).get("completion_tokens") or 0)
            return CompletionResult(text=text, n_tokens=n_tok, metadata={"url": url})
        except BackendCapabilityError:
            # Fallback to chat completions for chat-only OpenAI servers.
            body = self._build_chat_body(
                url=url,
                model=model,
                prompt=prompt,
                n_predict=n_predict,
                temperature=temperature,
                seed=seed,
                system=system,
                reasoning=reasoning,
            )
            j = _request_json(url, "/v1/chat/completions", body, timeout_s=timeout_s)
            choice = (j.get("choices") or [{}])[0]
            text = (choice.get("message") or {}).get("content") or ""
            n_tok = int((j.get("usage") or {}).get("completion_tokens") or 0)
            return CompletionResult(text=text, n_tokens=n_tok, metadata={"url": url})

    def run_completion_trajectory(
        self,
        *,
        model: Path,
        prompt: str,
        kv_config_str: str,
        n_predict: int = 128,
        ctx: int = 512,
        n_gpu_layers: int = 99,
        seed: int = 42,
        temperature: float = 0.0,
        timeout: float = 300.0,
        apply_chat_template: bool = True,
        system: Optional[str] = None,
    ) -> TrajectoryResult:
        url = _resolve_url(kv_config_str)
        body = self._build_chat_body(
            url=url,
            model=model,
            prompt=prompt,
            n_predict=n_predict,
            temperature=temperature,
            seed=seed,
            system=system,
            reasoning="off",
            logprobs=True,
            top_logprobs=1,
        )
        j = _request_json(url, "/v1/chat/completions", body, timeout_s=max(timeout, 1.0))
        choice = (j.get("choices") or [{}])[0]
        text = (choice.get("message") or {}).get("content") or ""
        lp_items = (choice.get("logprobs") or {}).get("content") or []

        token_ids: list[int] = []
        if lp_items:
            for item in lp_items:
                if item.get("id") is not None:
                    token_ids.append(int(item["id"]))
                elif item.get("token") is not None:
                    token_ids.append(self._piece_to_id(str(item["token"])))
        elif text:
            token_ids = self.tokenize_to_ids(model=model, text=text, timeout=timeout)

        return TrajectoryResult(
            token_ids=token_ids,
            metadata={"url": url, "text": text},
        )

    def run_kld(
        self,
        *,
        model: Path,
        corpus: Path,
        ref_kv_str: str,
        cand_kv_str: str,
        chunks: int = 32,
        ctx: int = 512,
        n_gpu_layers: int = 99,
    ) -> KLDResult:
        ref_url = os.environ.get("REFRACT_OPENAI_REF_URL", "").strip().rstrip("/")
        cand_url = os.environ.get("REFRACT_OPENAI_CAND_URL", "").strip().rstrip("/")
        if not ref_url or not cand_url:
            single = os.environ.get("REFRACT_OPENAI_URL", "").strip().rstrip("/")
            if single and _normalize_kv(ref_kv_str) == _normalize_kv(cand_kv_str):
                ref_url = single
                cand_url = single
            else:
                raise BackendCapabilityError(
                    "OpenAI HTTP run_kld requires two server URLs for different "
                    "configs: set REFRACT_OPENAI_REF_URL and "
                    "REFRACT_OPENAI_CAND_URL."
                )

        if not corpus.exists():
            raise BackendCapabilityError(f"Corpus file not found: {corpus}")

        raw_text = corpus.read_text(encoding="utf-8", errors="replace")
        # Slice into non-empty chunks sized proportionally to ctx (~4 chars/tok).
        chunk_chars = max(64, ctx * 4)
        slices: list[str] = []
        pos = 0
        while len(slices) < chunks and pos < len(raw_text):
            piece = raw_text[pos : pos + chunk_chars].strip()
            pos += chunk_chars
            if piece:
                slices.append(piece)

        if not slices:
            raise BackendCapabilityError(f"Corpus file {corpus} produced 0 chunks.")

        topk = _kld_topk()
        timeout_s = _default_timeout()
        kls: list[float] = []
        rms_list: list[float] = []
        same_top1_hits = 0

        for piece in slices:
            prompt = (
                "Continue the following text verbatim with the exact next token:\n\n"
                + piece
            )
            ref_body = self._build_chat_body(
                url=ref_url,
                model=model,
                prompt=prompt,
                n_predict=1,
                temperature=0.0,
                seed=42,
                system=None,
                reasoning="off",
                logprobs=True,
                top_logprobs=topk,
            )
            cand_body = self._build_chat_body(
                url=cand_url,
                model=model,
                prompt=prompt,
                n_predict=1,
                temperature=0.0,
                seed=42,
                system=None,
                reasoning="off",
                logprobs=True,
                top_logprobs=topk,
            )
            ref_j = _request_json(ref_url, "/v1/chat/completions", ref_body, timeout_s=timeout_s)
            cand_j = _request_json(cand_url, "/v1/chat/completions", cand_body, timeout_s=timeout_s)
            ref_top = _extract_top_logprobs((ref_j.get("choices") or [{}])[0])
            cand_top = _extract_top_logprobs((cand_j.get("choices") or [{}])[0])
            if not ref_top or not cand_top:
                raise BackendCapabilityError(
                    "OpenAI HTTP server did not return choice.logprobs.content "
                    "for logprobs=true, top_logprobs=K. Ensure the server supports "
                    "OpenAI chat completion logprobs."
                )
            kl, rms_dp, same1 = _kld_from_logprobs(ref_top, cand_top)
            kls.append(kl)
            rms_list.append(rms_dp)
            if same1:
                same_top1_hits += 1

        mean_kld = sum(kls) / len(kls)
        mean_rms_pct = (sum(rms_list) / len(rms_list)) * 100.0
        same_top1_pct = (same_top1_hits / len(kls)) * 100.0
        return KLDResult(
            mean_kld=mean_kld,
            ppl=None,
            rms_dp_pct=mean_rms_pct,
            same_topp_pct=same_top1_pct,
            chunks=len(kls),
            ctx=ctx,
            metadata={
                "ref_url": ref_url,
                "cand_url": cand_url,
                "topk": topk,
                "method": "chat_completions_top_logprobs",
            },
        )

    def tokenize_to_ids(
        self,
        *,
        model: Path,
        text: str,
        timeout: float = 120.0,
    ) -> list[int]:
        url = _resolve_url("ctk=f16,ctv=f16")
        try:
            j = _request_json(
                url,
                "/tokenize",
                {"content": text, "prompt": text, "model": self._model_id(url, model)},
                timeout_s=max(timeout, 1.0),
            )
            if isinstance(j, list) and j and isinstance(j[0], dict) and "tokens" in j[0]:
                return [int(t) for t in j[0]["tokens"]]
            if isinstance(j, dict):
                toks = j.get("tokens") or j.get("ids") or []
                if toks:
                    return [int(t) for t in toks]
        except Exception:
            pass
        # Deterministic stdlib fallback when the server does not expose /tokenize.
        pieces = re.findall(r"\S+|\s+", text)
        return [self._piece_to_id(p) for p in pieces]

    def model_metadata(self, *, model: Path) -> dict[str, Any]:
        ref_url = os.environ.get("REFRACT_OPENAI_REF_URL", "").strip().rstrip("/")
        cand_url = os.environ.get("REFRACT_OPENAI_CAND_URL", "").strip().rstrip("/")
        url = ref_url or cand_url or os.environ.get(
            "REFRACT_OPENAI_URL", "http://127.0.0.1:8000"
        ).strip().rstrip("/")
        meta: dict[str, Any] = {
            "backend": self.name,
            "model": str(model),
            "openai_url": url,
            "served_model_id": self._model_id(url, model),
        }
        if ref_url:
            meta["openai_ref_url"] = ref_url
        if cand_url:
            meta["openai_cand_url"] = cand_url
        return meta
