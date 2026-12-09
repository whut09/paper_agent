from types import SimpleNamespace

import httpx
import openai
import pytest

import paper_agent.paper_summary as ps


class Stream:
    def __init__(self, events):
        self.events = events
        self.closed = False

    def __iter__(self):
        return iter(self.events)

    def close(self):
        self.closed = True


def client_for(events):
    stream = Stream(events)
    requests = []

    def create(**request):
        requests.append(request)
        return stream

    client = SimpleNamespace(responses=SimpleNamespace(create=create))
    return client, stream, requests


def test_responses_is_default_and_requires_completed_event():
    client, stream, requests = client_for([
        SimpleNamespace(type="response.output_text.delta", delta="complete report"),
        SimpleNamespace(type="response.completed", response=SimpleNamespace(status="completed")),
    ])
    assert ps._chat(client, "test-model", "paper evidence", system_prompt="editor", max_tokens=5200) == "complete report"
    assert stream.closed
    assert requests[0]["stream"] is True
    assert requests[0]["instructions"] == "editor"
    assert requests[0]["input"] == [{"role": "user", "content": "paper evidence"}]
    assert requests[0]["max_output_tokens"] == 5200
    assert "temperature" not in requests[0]
    assert ps._model_call_count(client) >= 1


@pytest.mark.parametrize("ending", [None, "response.failed", "response.incomplete", "error"])
def test_responses_never_accepts_incomplete_report(ending):
    events = [SimpleNamespace(type="response.output_text.delta", delta="partial report" * 50)]
    if ending:
        events.append(SimpleNamespace(type=ending, message="failed"))
    client, stream, _ = client_for(events)
    with pytest.raises(RuntimeError):
        ps._chat(client, "test-model", "paper evidence", max_attempts=1)
    assert stream.closed


def test_sdk_error_frame_retries_responses_and_discards_partial_output(monkeypatch):
    requests = []

    def transport(request):
        requests.append(request.url.path)
        frames = ['data: {"type":"response.output_text.delta","delta":"partial"}\n\n']
        if len(requests) == 1:
            frames.append('data: {"error":{"code":"server_error"}}\n\n')
        else:
            frames = [
                'data: {"type":"response.output_text.delta","delta":"complete"}\n\n',
                'data: {"type":"response.completed","response":{"status":"completed"}}\n\n',
            ]
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, text="".join(frames))

    monkeypatch.setattr(ps.time, "sleep", lambda *_: None)
    with openai.OpenAI(
        base_url="https://example.test/v1",
        api_key="test-key",
        http_client=httpx.Client(transport=httpx.MockTransport(transport)),
        max_retries=0,
    ) as client:
        assert ps._chat(client, "test-model", "paper evidence", max_attempts=2) == "complete"
    assert requests == ["/v1/responses", "/v1/responses"]


def test_responses_output_limit_retries_with_more_tokens_and_requires_completion():
    requests = []
    streams = []

    def create(**request):
        requests.append(request)
        if len(requests) == 1:
            stream = Stream([
                SimpleNamespace(type="response.output_text.delta", delta="partial report"),
                SimpleNamespace(
                    type="response.incomplete",
                    response=SimpleNamespace(incomplete_details=SimpleNamespace(reason="max_output_tokens")),
                ),
            ])
        else:
            stream = Stream([
                SimpleNamespace(type="response.output_text.delta", delta="complete report"),
                SimpleNamespace(type="response.completed", response=SimpleNamespace(status="completed")),
            ])
        streams.append(stream)
        return stream

    client = SimpleNamespace(responses=SimpleNamespace(create=create))
    assert ps._chat(client, "test-model", "paper evidence", max_tokens=1400, max_attempts=2) == "complete report"
    assert [r["max_output_tokens"] for r in requests] == [1400, 4096]
    assert requests[0]["input"] == requests[1]["input"]
    assert all(stream.closed for stream in streams)


def test_responses_output_limit_does_not_retry_past_cap():
    client, _, requests = client_for([
        SimpleNamespace(
            type="response.incomplete",
            response=SimpleNamespace(incomplete_details=SimpleNamespace(reason="max_output_tokens")),
        ),
    ])
    with pytest.raises(RuntimeError, match="model_output_limit"):
        ps._chat(client, "test-model", "paper evidence", max_tokens=8192, max_attempts=4)
    assert [r["max_output_tokens"] for r in requests] == [8192, 16384]


@pytest.mark.parametrize("body,reason", [
    ({"code": "request_check_blocked", "request_id": "stream-403"}, "model_request_blocked"),
    ({"code": "invalid_api_key"}, "model_access_denied"),
    ({"type": "content_filter"}, "model_request_blocked"),
])
def test_terminal_sdk_stream_error_never_retries(monkeypatch, body, reason):
    calls = []

    def create(**request):
        calls.append(request)
        raise openai.APIError(
            "An error occurred during streaming",
            request=httpx.Request("POST", "https://example.test/v1/responses"), body=body,
        )

    client = SimpleNamespace(responses=SimpleNamespace(create=create))
    monkeypatch.setattr(ps.time, "sleep", lambda *_: pytest.fail("must not retry a gateway denial"))
    for _ in range(2):
        with pytest.raises(RuntimeError) as caught:
            ps._chat(client, "test-model", "paper evidence", max_attempts=4)
        assert ps.model_request_rejection_code(caught.value) == reason
        if "request_id" in body:
            assert body["request_id"] in str(caught.value)
    assert len(calls) == 1


def test_sdk_stream_failure_reaches_gui_with_request_id(monkeypatch):
    from paper_agent.gui import _format_summary_diagnostics
    from paper_agent.harness.context import PaperWorkflowContext

    def create(**request):
        raise openai.APIError(
            "An error occurred during streaming",
            request=httpx.Request("POST", "https://example.test/v1/responses"),
            body={"code": "server_error", "request_id": "stream-500"},
        )

    client = SimpleNamespace(responses=SimpleNamespace(create=create))
    monkeypatch.setattr(ps.time, "sleep", lambda *_: None)
    with pytest.raises(RuntimeError, match="实际请求 2 次.*server_error") as caught:
        ps._chat(client, "test-model", "paper evidence", max_attempts=2)
    context = PaperWorkflowContext(
        input_path="paper.pdf", output_dir=".", pages=None, summary_language="中文", codex_envs={}, max_assets=13,
    )
    context.current_stage = "SummarizeContribution"
    failure = RuntimeError(ps._chunk_summary_error_message(1, 9, caught.value))
    result = ps._summary_run_result(context, failure)
    assert result.reason_codes == ["model_stream_failure"]
    assert not result.downloadable
    markdown = _format_summary_diagnostics(result)
    assert "流式响应未完成" in markdown
    assert "请求 ID：stream-500" in markdown
    assert "最终检查" not in markdown


def test_non_sse_gateway_response_stops_chunk_batch_before_retrying_every_chunk(monkeypatch):
    requests = []

    def create(**request):
        requests.append(request)
        raise openai.APIError(
            "An error occurred during streaming",
            request=httpx.Request("POST", "https://example.test/v1/responses"),
            body="upstream returned non-SSE response",
        )

    client = SimpleNamespace(responses=SimpleNamespace(create=create))
    monkeypatch.setattr(ps, "_chunk_text", lambda *_: [f"chunk {i}" for i in range(9)])
    monkeypatch.setattr(ps, "_codex_summary_concurrency", lambda: 3)
    monkeypatch.setattr(ps, "_codex_chat_attempts", lambda: 4)
    monkeypatch.setattr(ps.time, "sleep", lambda *_: None)
    with pytest.raises(RuntimeError, match="model_stream_failure.*non-SSE response"):
        ps._summarize_chunks_with_codex(client, "test-model", "paper evidence", [], "中文")
    assert len(requests) == 6


def test_concurrency_limit_resumes_missing_chunks_serially(monkeypatch, tmp_path):
    import re
    import threading

    first_batch = threading.Barrier(3, timeout=5)
    lock = threading.Lock()
    calls = []
    notes_path = tmp_path / "notes.json"
    ps._write_chunk_notes_cache(notes_path, ["", "cached note", "", "", "", ""], 6)

    def create(**request):
        prompt = request["input"][0]["content"]
        idx = int(re.search(r"第 (\d+)/6 段", prompt).group(1))
        with lock:
            calls.append(idx)
            initial = len(calls) <= 3
        if initial:
            first_batch.wait()
            return Stream([SimpleNamespace(
                type="response.failed",
                response=SimpleNamespace(error=SimpleNamespace(code="gateway_concurrency_limit")),
            )])
        return Stream([
            SimpleNamespace(type="response.output_text.delta", delta=f"note {idx}"),
            SimpleNamespace(type="response.completed", response=SimpleNamespace(status="completed")),
        ])

    client = SimpleNamespace(responses=SimpleNamespace(create=create))
    monkeypatch.setattr(ps, "_chunk_text", lambda *_: ["chunk"] * 6)
    monkeypatch.setattr(ps, "_codex_summary_concurrency", lambda: 3)
    monkeypatch.setattr(ps, "_codex_chat_attempts", lambda: 4)
    monkeypatch.setattr(ps.time, "sleep", lambda *_: pytest.fail("must drain concurrent work before retrying"))

    notes = ps._summarize_chunks_with_codex(client, "test-model", "paper", [], "中文", cache_path=notes_path)

    assert set(calls[:3]) == {1, 3, 4}
    assert calls[3:] == [1, 3, 4, 5, 6]
    assert notes == ["note 1", "cached note", "note 3", "note 4", "note 5", "note 6"]
    assert ps._load_chunk_notes_cache(notes_path, 6) == notes


def test_responses_524_does_not_fall_back_to_nonstream_chat():
    response = httpx.Response(524, request=httpx.Request("POST", "https://example.test/v1/responses"))
    calls = []

    def create(**request):
        calls.append(request)
        raise openai.InternalServerError("upstream timeout", response=response, body={})

    client = SimpleNamespace(responses=SimpleNamespace(create=create))
    with pytest.raises(RuntimeError, match="524"):
        ps._chat(client, "test-model", "paper evidence", max_attempts=1)
    assert len(calls) == 1
    assert not hasattr(client, "_paper_wire_api")


def test_unsupported_responses_endpoint_uses_chat_stream(monkeypatch):
    response = httpx.Response(404, request=httpx.Request("POST", "https://example.test/v1/responses"))

    def create(**request):
        raise openai.NotFoundError("endpoint not found", response=response, body={})

    client = SimpleNamespace(responses=SimpleNamespace(create=create))
    calls = []
    monkeypatch.setattr(ps, "_chat_stream_content", lambda c, r: calls.append(r) or "streamed report")
    assert ps._chat(client, "test-model", "paper evidence") == "streamed report"
    assert client._paper_wire_api == "chat"
    assert len(calls) == 1


def test_unknown_model_never_falls_back(monkeypatch):
    response = httpx.Response(404, request=httpx.Request("POST", "https://example.test/v1/responses"))

    def create(**request):
        raise openai.NotFoundError("model_not_found", response=response, body={})

    client = SimpleNamespace(responses=SimpleNamespace(create=create))
    monkeypatch.setattr(ps, "_chat_stream_content", lambda *_: pytest.fail("must not fall back"))
    with pytest.raises(RuntimeError, match="model_configuration_error"):
        ps._chat(client, "test-model", "paper evidence", max_attempts=1)


def test_client_factory_preserves_wire_api():
    config = ps.CodexConfig("https://example.test/v1", "test-key", "test-model", wire_api="chat")
    client = ps._create_codex_client(config)
    try:
        assert client._paper_wire_api == "chat"
    finally:
        client.close()


@pytest.mark.parametrize("wire_api", ["responses", "chat", "legacy", "legacy_empty"])
def test_gateway_preflight_denial_is_terminal_and_reports_real_attempt_count(monkeypatch, wire_api):
    response = httpx.Response(403, request=httpx.Request("POST", "https://example.test/v1/responses"))
    error = openai.PermissionDeniedError(
        "request_check_blocked: Request rejected by preflight safety checks (request id: test-403)",
        response=response, body={"code": "request_check_blocked"},
    )
    calls = []

    def denied(*args, **kwargs):
        calls.append(1)
        raise error

    client = SimpleNamespace(_paper_wire_api="legacy" if wire_api == "legacy_empty" else wire_api)
    monkeypatch.setattr(ps, "_responses_stream_content", denied)
    monkeypatch.setattr(ps, "_chat_stream_content", denied)
    monkeypatch.setattr(ps, "_create_chat_completion", lambda *a: "" if wire_api == "legacy_empty" else denied())
    monkeypatch.setattr(ps.time, "sleep", lambda *_: pytest.fail("must not retry denial"))
    with pytest.raises(RuntimeError, match="model_request_blocked") as caught:
        ps._chat(client, "test-model", "paper evidence", max_attempts=4)
    assert len(calls) == 1
    assert "实际请求 1 次" in str(caught.value)
    assert "已重试 4 次" not in str(caught.value)
    assert caught.value.__cause__ is error


def test_nonretryable_status_reports_one_attempt_not_configured_maximum():
    response = httpx.Response(400, request=httpx.Request("POST", "https://example.test/v1/responses"))

    def create(**request):
        raise openai.BadRequestError("invalid input", response=response, body={})

    client = SimpleNamespace(responses=SimpleNamespace(create=create))
    with pytest.raises(RuntimeError, match="实际请求 1 次"):
        ps._chat(client, "test-model", "paper evidence", max_attempts=4)
