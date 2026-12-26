import uuid

import openai
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

import agent_service
import api

client = TestClient(api.app)       # no `with`: lifespan (DB, OpenAI warm-up) doesn't run in tests
HEADERS = {"X-API-Key": "test-api-key"}


class FakeOpenAIError(openai.APIError):
    def __init__(self):
        Exception.__init__(self, "simulated outage")


def fake_run_agent(calls):
    def _run(message, thread_id):
        calls.append(thread_id)
        return "Your bill is $1,199.", [{"name": "calculate_bill", "args": {"plan": "growth", "extra_minutes": 900}}]
    return _run


def test_agent_requires_api_key():
    assert client.post("/agent", json={"message": "hi"}).status_code == 401


def test_empty_message_is_rejected():
    assert client.post("/agent", json={"message": ""}, headers=HEADERS).status_code == 422


def test_thread_id_must_be_a_uuid():
    r = client.post("/agent", json={"message": "hi", "thread_id": "customer-42"}, headers=HEADERS)
    assert r.status_code == 422


def test_new_conversation_gets_a_thread_id(monkeypatch):
    calls = []
    monkeypatch.setattr(api, "run_agent", fake_run_agent(calls))
    r = client.post("/agent", json={"message": "Growth with 900 extra minutes?"}, headers=HEADERS)
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == "Your bill is $1,199."
    assert body["tool_calls"][0]["name"] == "calculate_bill"
    uuid.UUID(body["thread_id"])                                   # a real UUID was generated


def test_thread_is_reused_and_scoped_to_the_api_key(monkeypatch):
    calls = []
    monkeypatch.setattr(api, "run_agent", fake_run_agent(calls))
    thread = str(uuid.uuid4())
    r = client.post("/agent", json={"message": "And Scale?", "thread_id": thread}, headers=HEADERS)
    assert r.json()["thread_id"] == thread
    assert calls == [f"{api.KEY_ID}:{thread}"]                     # stored under this key's namespace


def test_openai_outage_returns_503(monkeypatch):
    def failing(message, thread_id):
        raise FakeOpenAIError()
    monkeypatch.setattr(api, "run_agent", failing)
    assert client.post("/agent", json={"message": "hi"}, headers=HEADERS).status_code == 503


def test_calculate_bill_tool_reports_bad_input_to_the_model():
    assert agent_service.calculate_bill.invoke({"plan": "growth", "extra_minutes": -5}).startswith("ERROR:")
    assert '"total_usd_per_month": 1199' in agent_service.calculate_bill.invoke({"plan": "growth", "extra_minutes": 900})


def test_trim_history_keeps_current_turn_over_limit():
    older = [HumanMessage("old question"), AIMessage("old answer")]
    current = [HumanMessage("latest question")]
    for i in range(6):
        call_id = f"call-{i}"
        current.append(AIMessage("", tool_calls=[{"id": call_id, "name": "get_plan", "args": {"name": "growth"}}]))
        current.append(ToolMessage("{}", tool_call_id=call_id, name="get_plan"))

    kept = agent_service.trim_history(older + current, max_messages=12)
    assert len(current) == 13
    assert kept == current


def test_trim_history_trims_older_history_without_splitting_tool_calls():
    turn1 = [
        HumanMessage("q1"),
        AIMessage("", tool_calls=[
            {"id": "c1", "name": "get_plan", "args": {"name": "starter"}},
            {"id": "c2", "name": "get_plan", "args": {"name": "scale"}},
        ]),
        ToolMessage("{}", tool_call_id="c1", name="get_plan"),
        ToolMessage("{}", tool_call_id="c2", name="get_plan"),
        AIMessage("a1"),
    ]
    turn2 = [
        HumanMessage("q2"),
        AIMessage("", tool_calls=[{"id": "c3", "name": "get_plan", "args": {"name": "growth"}}]),
        ToolMessage("{}", tool_call_id="c3", name="get_plan"),
        AIMessage("a2"),
    ]
    current = [
        HumanMessage("q3"),
        AIMessage("", tool_calls=[{"id": "c4", "name": "get_plan", "args": {"name": "starter"}}]),
        ToolMessage("{}", tool_call_id="c4", name="get_plan"),
        AIMessage("", tool_calls=[{"id": "c5", "name": "get_plan", "args": {"name": "growth"}}]),
        ToolMessage("{}", tool_call_id="c5", name="get_plan"),
    ]

    kept = agent_service.trim_history(turn1 + turn2 + current, max_messages=12)
    assert kept == turn2 + current
    called_ids = {tc["id"] for m in kept if isinstance(m, AIMessage) for tc in m.tool_calls}
    result_ids = {m.tool_call_id for m in kept if isinstance(m, ToolMessage)}
    assert called_ids == result_ids


def test_build_graph_keeps_current_turn_when_tool_messages_exceed_limit(monkeypatch):
    seen_calls = []

    class FakeLLM:
        def __init__(self, **kwargs):
            pass

        def bind_tools(self, tools):
            return self

        def invoke(self, messages):
            seen_calls.append(messages)
            if len(seen_calls) == 1:
                tool_calls = [
                    {"id": f"c{i}", "name": "get_plan", "args": {"name": "growth"}}
                    for i in range(12)
                ]
                return AIMessage("", tool_calls=tool_calls)
            return AIMessage("done")

    monkeypatch.setattr(agent_service, "GeminiChatOpenAI", FakeLLM)
    graph = agent_service.build_graph(InMemorySaver())
    config = {"configurable": {"thread_id": "t-overflow"}, "recursion_limit": agent_service.RECURSION_LIMIT}
    result = graph.invoke({"messages": [HumanMessage("compare growth 12 times")]}, config)

    assert result["messages"][-1].content == "done"
    second_call = seen_calls[1]
    assert isinstance(second_call[0], SystemMessage)
    assert isinstance(second_call[1], HumanMessage)
    assert second_call[1].content == "compare growth 12 times"
    assert len(second_call) - 1 == 14   # 1 Human + 1 AIMessage + 12 ToolMessages (previously trimmed to 0!)
    called_ids = {tc["id"] for m in second_call if isinstance(m, AIMessage) for tc in m.tool_calls}
    result_ids = {m.tool_call_id for m in second_call if isinstance(m, ToolMessage)}
    assert called_ids == result_ids


def test_gemini_chat_openai_preserves_thought_signature():
    llm = agent_service.GeminiChatOpenAI(model="gemini-3.5-flash-lite", api_key="test")
    sig = {"google": {"thought_signature": "sig-abc"}}
    raw_response = {
        "id": "resp-1",
        "object": "chat.completion",
        "created": 0,
        "model": "gemini-3.5-flash-lite",
        "choices": [{
            "index": 0,
            "finish_reason": "tool_calls",
            "message": {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": "call-1",
                    "type": "function",
                    "function": {"name": "get_plan", "arguments": '{"name": "growth"}'},
                    "extra_content": sig,
                }],
            },
        }],
    }
    ai_msg = llm._create_chat_result(raw_response).generations[0].message
    assert ai_msg.additional_kwargs["tool_call_extra_content"] == {"call-1": sig}

    payload = llm._get_request_payload([
        HumanMessage("How much is Growth?"),
        ai_msg,
        ToolMessage("{}", tool_call_id="call-1", name="get_plan"),
    ])
    assert payload["messages"][1]["tool_calls"][0]["extra_content"] == sig
