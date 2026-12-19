from solution.config import Settings
import json
import requests

from solution.llm import LLMAdvice, available_model, grounded_advice

def test_advice_schema_rejects_empty_summary():
    try:
        LLMAdvice.model_validate({"summary":""})
        assert False, "must reject invalid LLM output"
    except Exception:
        assert True

def test_offline_model_remains_available_without_provider_credentials():
    settings=Settings(llm_provider="offline",groq_api_key="")
    assert available_model(settings) == "offline-deterministic-rag"

def test_groq_json_response_is_validated_and_usage_is_retained(monkeypatch):
    sent = {}
    class Response:
        status_code=200
        def raise_for_status(self): pass
        def json(self): return {"choices":[{"message":{"content":"{\"summary\":\"Use the documented public setting.\",\"citation_ids\":[\"T-1\"]}"}}],"usage":{"prompt_tokens":10,"completion_tokens":4}}
    def post(*args, **kwargs):
        sent.update(kwargs["json"])
        return Response()
    monkeypatch.setattr("solution.llm.requests.post", post)
    settings=Settings(llm_provider="groq",groq_api_key="test-key",groq_model="test-model")
    result=grounded_advice(settings,"ticket",[{"id":"T-1","text":"evidence"}],{"T-1"})
    assert result.advice and result.advice.citation_ids == ["T-1"] and result.input_tokens == 10


def test_gpt_oss_request_uses_supported_reasoning_and_completion_budget(monkeypatch):
    sent = {}
    class Response:
        status_code=200
        def raise_for_status(self): pass
        def json(self): return {"choices":[{"message":{"content":"{\"summary\":\"Use the documented public setting.\"}"}}],"usage":{"prompt_tokens":10,"completion_tokens":40}}
    def post(*args, **kwargs):
        sent.update(kwargs["json"])
        return Response()
    monkeypatch.setattr("solution.llm.requests.post", post)
    result=grounded_advice(Settings(llm_provider="groq",groq_api_key="test-key",groq_model="openai/gpt-oss-20b"),"ticket",[{"id":"T-1","text":"evidence"}],{"T-1"})
    assert result.advice
    assert sent["model"] == "openai/gpt-oss-20b"
    assert sent["response_format"] == {"type":"json_object"}
    assert sent["reasoning_effort"] == "low"
    assert sent["max_completion_tokens"] == 2048
    assert "max_tokens" not in sent
    assert "temperature" not in sent


def test_http_error_logs_sanitized_api_error_fields(monkeypatch, caplog):
    class Response:
        status_code=400
        def json(self):
            return {"error":{"message":"bad request test-key Bearer secret-value\nsecond line","type":"invalid_request_error","code":"invalid_parameter"}}
        def raise_for_status(self):
            response=requests.Response()
            response.status_code=self.status_code
            response._content=json.dumps(self.json()).encode("utf-8")
            raise requests.HTTPError(response=response)
    monkeypatch.setattr("solution.llm.requests.post", lambda *args, **kwargs: Response())
    result=grounded_advice(Settings(llm_provider="groq",groq_api_key="test-key"),"ticket",[{"id":"T-1","text":"evidence"}],{"T-1"})
    assert result.fallback_reason == "http_400"
    assert "bad request [REDACTED] Bearer [REDACTED] second line" in caplog.text
    assert "invalid_request_error" in caplog.text and "invalid_parameter" in caplog.text
    assert "test-key" not in caplog.text and "secret-value" not in caplog.text


def test_invalid_groq_json_retains_provider_usage(monkeypatch):
    class Response:
        status_code=200
        def raise_for_status(self): pass
        def json(self):
            return {"choices":[{"message":{"content":"{\"summary\":\"\"}"}}],
                    "usage":{"prompt_tokens":12,"completion_tokens":9}}
    monkeypatch.setattr("solution.llm.requests.post", lambda *args, **kwargs: Response())
    result=grounded_advice(Settings(llm_provider="groq",groq_api_key="test-key"),"ticket",[{"id":"T-1","text":"evidence"}],{"T-1"})
    assert result.advice is None
    assert result.used_api and result.input_tokens == 12 and result.output_tokens == 9


def test_llm_hallucinated_citation_is_rejected(monkeypatch):
    class Response:
        status_code=200
        def raise_for_status(self): pass
        def json(self): return {"choices":[{"message":{"content":"{\"summary\":\"Unsupported.\",\"citation_ids\":[\"NOT-REAL\"]}"}}],"usage":{}}
    monkeypatch.setattr("solution.llm.requests.post", lambda *args, **kwargs: Response())
    result=grounded_advice(Settings(llm_provider="groq",groq_api_key="test-key"),"ticket",[{"id":"T-1","text":"evidence"}],{"T-1"})
    assert result.advice is None
