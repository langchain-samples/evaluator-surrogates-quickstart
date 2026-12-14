"""Turn one root trace into a row of measurements. None of them needs an LLM call.

The counts come from the message list on the root run, which for most chat agents holds
every AI message (with its tool calls) and every tool result. Agents that do not keep a
message list still get the token, latency, error, and question and answer features.
"""

from __future__ import annotations

import json
import re
from typing import Any

FEATURES = [
    "n_messages",
    "n_ai_messages",
    "n_tool_calls",
    "n_tool_results",
    "n_docs_retrieved",
    "no_tool_calls",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "latency_s",
    "question_chars",
    "answer_chars",
    "answer_empty",
    "q_has_code_kw",
    "a_has_code_block",
    "a_has_link",
    "a_has_list",
    "a_hedging",
    "a_refusal",
]

_ROLES = {"user": "human", "assistant": "ai", "AIMessageChunk": "ai", "function": "tool"}
_Q_CODE_KW = re.compile(r"import|error|install|version|traceback|exception|pip |npm |def |class ")
_A_LINK = re.compile(r"https?://")
_A_LIST = re.compile(r"(^|\n)\s*(-|\*|\d+\.)\s+")
_A_HEDGE = re.compile(r"might|maybe|possibly|not sure|i think|perhaps|it appears|could be")
_A_REFUSAL = re.compile(r"cannot|can't|couldn't find|don't have|do not have|unable|not able")
_QUESTION_KEYS = ("question", "input", "query", "prompt", "text")
_ANSWER_KEYS = ("answer", "output", "response", "content", "text", "result")


def _message(m: Any) -> dict | None:
    """One message as {type, content, tool_calls}, from LangChain, serialized, or OpenAI form."""
    if not isinstance(m, dict):
        return None
    if isinstance(m.get("kwargs"), dict):  # serialized LangChain message
        cls = (m.get("id") or [""])[-1]
        cls = cls.removesuffix("Chunk").removesuffix("Message")  # AIMessageChunk is an AI message
        m = {**m["kwargs"], "type": m["kwargs"].get("type") or cls.lower()}
    kind = m.get("type") or m.get("role") or ""
    kind = _ROLES.get(kind, kind)
    extra = m.get("additional_kwargs") or {}
    calls = m.get("tool_calls") or extra.get("tool_calls") or []
    if extra.get("function_call"):
        calls = [*calls, extra["function_call"]]
    return {"type": kind, "content": m.get("content"), "tool_calls": calls if isinstance(calls, list) else []}


def _messages(blob: Any) -> list[dict]:
    msgs = blob.get("messages") if isinstance(blob, dict) else None
    if isinstance(msgs, list) and msgs and isinstance(msgs[0], list):
        msgs = msgs[-1]  # some tracers wrap the list once more
    return [x for x in (_message(m) for m in msgs or []) if x]


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [p.get("text") if isinstance(p, dict) else p for p in content]
        return "\n".join(p for p in parts if isinstance(p, str))
    return ""


def _first_text(blob: Any, keys: tuple[str, ...]) -> str:
    """The most likely text field of a run's inputs or outputs, when there is no message list."""
    if isinstance(blob, str):
        return blob
    if not isinstance(blob, dict) or not blob:
        return ""
    for k in keys:
        if isinstance(blob.get(k), str):
            return blob[k]
    strings = [v for v in blob.values() if isinstance(v, str)]
    return strings[0] if strings else json.dumps(blob, default=str)[:2000]


def question_and_answer(inputs: Any, outputs: Any) -> tuple[str, str, list[dict]]:
    """The last human question, the last non-empty AI answer, and the output messages."""
    in_msgs, out_msgs = _messages(inputs), _messages(outputs)
    humans = [m for m in in_msgs + out_msgs if m["type"] == "human"]
    question = _text(humans[-1]["content"]) if humans else _first_text(inputs, _QUESTION_KEYS)
    answers = [m for m in out_msgs if m["type"] == "ai" and _text(m["content"]).strip()]
    if answers:
        answer = _text(answers[-1]["content"])
    elif out_msgs:
        answer = ""  # a message list with no AI text means the agent gave no answer
    else:
        answer = _first_text(outputs, _ANSWER_KEYS)
    return question, answer, out_msgs


def _docs(m: dict) -> int:
    """Documents in one tool result: list items if it is a list, else one if it has text."""
    if m["type"] != "tool":
        return 0
    if isinstance(m["content"], list):
        return max(len(m["content"]), 1)
    return int(bool(_text(m["content"]).strip()))


def _num(v: Any) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")  # the model handles missing values itself


def trace_features(run: Any) -> dict[str, float]:
    """The FEATURES row for one root run returned by ``client.runs.query``."""
    question, answer, out_msgs = question_and_answer(getattr(run, "inputs", None), getattr(run, "outputs", None))
    n_tool_calls = sum(len(m["tool_calls"]) for m in out_msgs)
    q, a = question.lower(), answer.lower()
    return {
        "n_messages": len(out_msgs),
        "n_ai_messages": sum(m["type"] == "ai" for m in out_msgs),
        "n_tool_calls": n_tool_calls,
        "n_tool_results": sum(m["type"] == "tool" for m in out_msgs),
        "n_docs_retrieved": sum(_docs(m) for m in out_msgs),
        "no_tool_calls": int(n_tool_calls == 0),
        "prompt_tokens": _num(getattr(run, "prompt_tokens", None)),
        "completion_tokens": _num(getattr(run, "completion_tokens", None)),
        "total_tokens": _num(getattr(run, "total_tokens", None)),
        "latency_s": _num(getattr(run, "latency_seconds", None)),
        "question_chars": len(question),
        "answer_chars": len(answer),
        "answer_empty": int(not answer.strip()),
        "q_has_code_kw": int(bool(_Q_CODE_KW.search(q))),
        "a_has_code_block": int("```" in answer),
        "a_has_link": int(bool(_A_LINK.search(a))),
        "a_has_list": int(bool(_A_LIST.search(answer))),
        "a_hedging": int(bool(_A_HEDGE.search(a))),
        "a_refusal": int(bool(_A_REFUSAL.search(a))),
    }
