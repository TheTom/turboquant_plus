"""Unit tests for generic openai-http backend and Early Decode Collapse diagnosis."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from refract.axes.kld import KLDResult
from refract.axes.trajectory import TrajectoryResult as AxisTrajectoryResult
from refract.backends import BackendCapabilityError, get_backend
from refract.backends.openai_http import OpenAIHttpBackend, _kld_from_logprobs
from refract.report import json_report, text_report
from refract.report_html import html_report
from refract.score import composite_score, interpret_pattern


def _start_mock_server(handler_cls: type[BaseHTTPRequestHandler]):
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}"


def _make_handler(
    *,
    model_id: str,
    reply_text: str,
    top_logprobs: list[dict[str, Any]],
    support_tokenize: bool = True,
    recorded_bodies: list[dict[str, Any]] | None = None,
):
    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, code: int, payload: Any) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/v1/models":
                self._send_json(200, {"data": [{"id": model_id}]})
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            if recorded_bodies is not None:
                recorded_bodies.append(body)
            if self.path == "/v1/chat/completions":
                lp_content = [
                    {
                        "token": top_logprobs[0]["token"],
                        "logprob": top_logprobs[0]["logprob"],
                        "top_logprobs": top_logprobs,
                    },
                    {
                        "token": " world",
                        "logprob": -0.2,
                        "top_logprobs": [{"token": " world", "logprob": -0.2}],
                    },
                ]
                self._send_json(
                    200,
                    {
                        "choices": [
                            {
                                "message": {"role": "assistant", "content": reply_text},
                                "logprobs": {"content": lp_content},
                            }
                        ],
                        "usage": {"completion_tokens": len(lp_content)},
                    },
                )
            elif self.path == "/tokenize":
                if support_tokenize:
                    self._send_json(200, {"tokens": [101, 202, 303]})
                else:
                    self._send_json(404, {"error": "no tokenize endpoint"})
            else:
                self._send_json(404, {"error": "not found"})

    return _Handler


def test_openai_http_registration():
    assert isinstance(get_backend("openai-http"), OpenAIHttpBackend)
    assert isinstance(get_backend("openai"), OpenAIHttpBackend)


def test_kld_from_logprobs_bit_exact_zero():
    dist = {"a": -0.1, "b": -2.5}
    kl, rms, same1 = _kld_from_logprobs(dist, dict(dist))
    assert kl == 0.0
    assert rms == 0.0
    assert same1 is True


def test_kld_from_logprobs_positive_on_shift():
    ref = {"a": -0.05, "b": -3.0}
    cand = {"a": -1.5, "b": -0.25}
    kl, rms, same1 = _kld_from_logprobs(ref, cand)
    assert kl > 0.1
    assert rms > 0.1
    assert same1 is False


def test_openai_http_dual_server_routing_and_kld(monkeypatch, tmp_path):
    ref_bodies: list[dict[str, Any]] = []
    cand_bodies: list[dict[str, Any]] = []
    ref_srv, ref_url = _start_mock_server(
        _make_handler(
            model_id="mock-ref",
            reply_text="ref answer",
            top_logprobs=[
                {"token": "hello", "logprob": -0.05},
                {"token": "hi", "logprob": -3.0},
            ],
            recorded_bodies=ref_bodies,
        )
    )
    cand_srv, cand_url = _start_mock_server(
        _make_handler(
            model_id="mock-cand",
            reply_text="cand answer",
            top_logprobs=[
                {"token": "hello", "logprob": -1.4},
                {"token": "hi", "logprob": -0.28},
            ],
            recorded_bodies=cand_bodies,
        )
    )
    try:
        monkeypatch.setenv("REFRACT_OPENAI_REF_URL", ref_url)
        monkeypatch.setenv("REFRACT_OPENAI_CAND_URL", cand_url)
        monkeypatch.delenv("REFRACT_OPENAI_DISABLE_THINKING", raising=False)
        monkeypatch.delenv("REFRACT_OPENAI_MODEL", raising=False)

        be = OpenAIHttpBackend()
        ref_res = be.run_completion(
            model=Path("dummy"),
            prompt="Hi",
            kv_config_str="ctk=f16,ctv=f16",
            n_predict=16,
        )
        cand_res = be.run_completion(
            model=Path("dummy"),
            prompt="Hi",
            kv_config_str="ctk=q4_0,ctv=q4_0",
            n_predict=16,
        )
        assert ref_res.text == "ref answer"
        assert cand_res.text == "cand answer"
        assert ref_bodies[-1].get("chat_template_kwargs") == {"enable_thinking": False}

        # Trajectory returns deterministic integer IDs from logprobs.content
        traj = be.run_completion_trajectory(
            model=Path("dummy"),
            prompt="Hi",
            kv_config_str="ctk=f16,ctv=f16",
            n_predict=16,
        )
        assert len(traj.token_ids) == 2
        assert all(isinstance(t, int) for t in traj.token_ids)

        # KLD over a small corpus
        corpus = tmp_path / "corpus.txt"
        corpus.write_text("The quick brown fox jumps over the lazy dog. " * 40, encoding="utf-8")
        kld_res = be.run_kld(
            model=Path("dummy"),
            corpus=corpus,
            ref_kv_str="ctk=f16,ctv=f16",
            cand_kv_str="ctk=q4_0,ctv=q4_0",
            chunks=2,
            ctx=64,
        )
        assert kld_res.chunks == 2
        assert kld_res.mean_kld > 0.1
        assert kld_res.same_topp_pct == 0.0

        # Disable thinking toggle off omits chat_template_kwargs
        monkeypatch.setenv("REFRACT_OPENAI_DISABLE_THINKING", "0")
        be.run_completion(
            model=Path("dummy"),
            prompt="Hi",
            kv_config_str="ctk=f16,ctv=f16",
            n_predict=16,
        )
        assert "chat_template_kwargs" not in ref_bodies[-1]

        meta = be.model_metadata(model=Path("dummy"))
        assert meta["backend"] == "openai-http"
        assert meta["openai_ref_url"] == ref_url
        assert meta["openai_cand_url"] == cand_url
        assert meta["served_model_id"] == "mock-ref"
    finally:
        ref_srv.shutdown()
        cand_srv.shutdown()


def test_openai_http_tokenize_and_fallback(monkeypatch):
    srv_ok, url_ok = _start_mock_server(
        _make_handler(
            model_id="m1",
            reply_text="ok",
            top_logprobs=[{"token": "ok", "logprob": -0.01}],
            support_tokenize=True,
        )
    )
    srv_404, url_404 = _start_mock_server(
        _make_handler(
            model_id="m2",
            reply_text="ok",
            top_logprobs=[{"token": "ok", "logprob": -0.01}],
            support_tokenize=False,
        )
    )
    try:
        monkeypatch.delenv("REFRACT_OPENAI_REF_URL", raising=False)
        monkeypatch.delenv("REFRACT_OPENAI_CAND_URL", raising=False)

        monkeypatch.setenv("REFRACT_OPENAI_URL", url_ok)
        be = OpenAIHttpBackend()
        assert be.tokenize_to_ids(model=Path("dummy"), text="hello world") == [101, 202, 303]

        monkeypatch.setenv("REFRACT_OPENAI_URL", url_404)
        ids = be.tokenize_to_ids(model=Path("dummy"), text="hello world")
        assert len(ids) == 3  # ["hello", " ", "world"]
        assert ids == be.tokenize_to_ids(model=Path("dummy"), text="hello world")
    finally:
        srv_ok.shutdown()
        srv_404.shutdown()


def test_openai_http_run_kld_requires_dual_urls_for_different_configs(monkeypatch, tmp_path):
    monkeypatch.delenv("REFRACT_OPENAI_REF_URL", raising=False)
    monkeypatch.delenv("REFRACT_OPENAI_CAND_URL", raising=False)
    monkeypatch.setenv("REFRACT_OPENAI_URL", "http://127.0.0.1:8000")
    corpus = tmp_path / "c.txt"
    corpus.write_text("hello world", encoding="utf-8")

    be = OpenAIHttpBackend()
    with pytest.raises(BackendCapabilityError, match="REFRACT_OPENAI_REF_URL"):
        be.run_kld(
            model=Path("dummy"),
            corpus=corpus,
            ref_kv_str="ctk=f16,ctv=f16",
            cand_kv_str="ctk=q4_0,ctv=q4_0",
        )


def test_early_decode_collapse_diagnosis_prefill_ok():
    diag = interpret_pattern(
        gtm_score=57.69,
        kld_score=97.14,
        rniah_score=0.0,
        plad_score=64.76,
        mean_cand_length=4.3,
        mean_ref_length=65.5,
    )
    assert any("Early decode collapse (Prefill-OK / Decode-Collapse)" in d for d in diag)
    assert any("4.3 vs 65.5 tokens" in d for d in diag)


def test_early_decode_collapse_not_triggered_when_lengths_match():
    diag = interpret_pattern(
        gtm_score=95.0,
        kld_score=99.0,
        rniah_score=100.0,
        plad_score=95.0,
        mean_cand_length=64.0,
        mean_ref_length=65.5,
    )
    assert not any("Early decode" in d for d in diag)
    assert any("All axes intact" in d for d in diag)


def test_reports_surface_early_decode_collapse_and_openai_backend():
    gtm = AxisTrajectoryResult(
        n_prompts=30,
        n_tokens_each=64,
        full_match_rate=0.0,
        median_first_divergence=2,
        mean_prefix_agreement_length=2.1,
        mean_cand_length=4.3,
        mean_ref_length=65.5,
        per_prompt=[],
        score=57.69,
    )
    kld = KLDResult(
        mean_kld=0.029,
        ppl=None,
        rms_dp_pct=0.5,
        same_topp_pct=98.0,
        chunks=32,
        ctx=512,
        base_path="mock-ref",
        is_self_reference=False,
        score=97.14,
    )
    comp = composite_score(gtm_score=57.69, kld_score=97.14)

    txt = text_report(
        model="demo-model",
        reference_label="ctk=f16,ctv=f16",
        candidate_label="ctk=q4_0,ctv=q4_0",
        composite=comp,
        gtm=gtm,
        kld=kld,
    )
    assert "Early decode collapse (Prefill-OK / Decode-Collapse)" in txt

    js = json_report(
        model="demo-model",
        reference_label="ctk=f16,ctv=f16",
        candidate_label="ctk=q4_0,ctv=q4_0",
        composite=comp,
        gtm=gtm,
        kld=kld,
    )
    js["environment"] = {
        "backend": "openai-http",
        "openai_ref_url": "http://127.0.0.1:8000",
    }
    assert any("Early decode collapse" in d for d in js["diagnosis"])

    html = html_report(
        model="demo-model",
        reference_label="ctk=f16,ctv=f16",
        candidate_label="ctk=q4_0,ctv=q4_0",
        composite=comp,
        gtm=gtm,
        kld=kld,
        raw_json=js,
    )
    assert "Early decode collapse (Prefill-OK / Decode-Collapse)" in html
    assert "OpenAI-compatible HTTP" in html
