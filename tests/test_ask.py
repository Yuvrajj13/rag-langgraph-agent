import json
from types import SimpleNamespace

import pytest

import ask
import ingest
from request_log import LOG_FILE

CHUNK = {"source": "pricing.txt", "chunk_id": 2, "text": "Growth plan: 899 USD per month."}


class FakeGPT:
    """Stands in for client.chat.completions: records calls, returns a fixed answer."""

    def __init__(self):
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        message = SimpleNamespace(content="899 USD per month [pricing.txt #2]")
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], model="fake-model",
                               usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20))


def fake_search(score, tokens=5):
    def _search(question, top_k):
        return [(score, CHUNK)], tokens
    return _search


@pytest.fixture
def gpt(monkeypatch):
    fake = FakeGPT()
    monkeypatch.setattr(ask, "client", SimpleNamespace(chat=SimpleNamespace(completions=fake)))
    return fake


def last_log():
    return json.loads(LOG_FILE.read_text().splitlines()[-1])


def test_low_score_refuses_without_calling_gpt(monkeypatch, gpt):
    monkeypatch.setattr(ask, "search", fake_search(0.1))
    answer, results = ask.ask("What is the capital of France?")
    assert answer == ask.REFUSAL_ANSWER
    assert results == []
    assert gpt.calls == []           # the important part: no money spent


def test_relevant_chunk_is_sent_to_gpt(monkeypatch, gpt):
    monkeypatch.setattr(ask, "search", fake_search(0.7))
    answer, results = ask.ask("How much is Growth?")
    assert answer.startswith("899")
    assert len(gpt.calls) == 1
    user_msg = gpt.calls[0]["messages"][1]["content"]
    assert "Growth plan: 899 USD" in user_msg
    assert "[pricing.txt #2]" in user_msg


def test_every_request_is_logged(monkeypatch, gpt):
    monkeypatch.setattr(ask, "search", fake_search(0.7))
    ask.ask("How much is Growth?")
    log = last_log()
    assert log["question"] == "How much is Growth?"
    assert log["input_tokens"] == 100
    assert log["retrieved"][0]["source"] == "pricing.txt"
    assert "total_ms" in log


def test_missing_embedding_usage_is_handled(monkeypatch, gpt):
    monkeypatch.setattr(ask, "search", fake_search(0.7, tokens=None))
    answer, _ = ask.ask("How much is Growth?")
    assert answer.startswith("899")
    log = last_log()
    assert log["embed_tokens"] is None
    assert log["cost_usd"] is None


def test_embed_texts_requests_1536_dims_and_handles_missing_usage(monkeypatch):
    calls = []

    class FakeEmbeddings:
        def create(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(data=[SimpleNamespace(embedding=[0.0] * 1536)], usage=None)

    monkeypatch.setattr(ingest, "client", SimpleNamespace(embeddings=FakeEmbeddings()))
    vectors, tokens = ingest.embed_texts(["hello"])
    assert calls[0]["dimensions"] == 1536
    assert len(vectors[0]) == 1536
    assert tokens is None


def test_errors_are_logged_and_reraised(monkeypatch, gpt):
    def broken_search(question, top_k):
        raise RuntimeError("database down")

    monkeypatch.setattr(ask, "search", broken_search)
    with pytest.raises(RuntimeError):
        ask.ask("Anything")
    assert "database down" in last_log()["error"]
