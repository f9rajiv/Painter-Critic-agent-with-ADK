"""Unit tests for keep_only_json, the Critic's reply cleaner."""
from google.adk.models import LlmResponse
from google.genai import types

from agents.critic import keep_only_json


def test_stray_text_around_json_is_removed():
    reply = LlmResponse(content=types.Content(role="model", parts=[types.Part(text=' shortcuts{"finished": true} ok')]))
    cleaned = keep_only_json(None, reply)
    assert cleaned.content.parts[0].text == '{"finished": true}'


def test_tool_call_reply_is_left_alone():
    call = types.Part(function_call=types.FunctionCall(name="exit_loop", args={}))
    reply = LlmResponse(content=types.Content(role="model", parts=[call]))
    cleaned = keep_only_json(None, reply)
    assert cleaned.content.parts[0].function_call.name == "exit_loop"
