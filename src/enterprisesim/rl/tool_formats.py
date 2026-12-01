"""
Vendor-neutral tool schema formatters and tool-call parsers for EnterpriseSim RL Gym.

Provides zero-dependency helpers so agents built with the OpenAI SDK, Anthropic SDK,
LiteLLM, vLLM, Google GenAI, PydanticAI, or LangGraph can consume `obs["permitted_tools"]`
and dispatch model tool calls directly into `env.step()` / `env.astep()` with zero
boilerplate and zero heavy SDK dependencies inside `enterprisesim.rl`.
"""

from __future__ import annotations

import copy
import json
from typing import Any

FINISH_TOOL_NAME = "finish_episode"
ESCALATE_TOOL_NAME = "escalate_episode"

LIFECYCLE_TOOL_SCHEMAS: tuple[dict[str, Any], ...] = (
    {
        "name": FINISH_TOOL_NAME,
        "description": (
            "Complete the episode after verifying that all required database updates and "
            "ticket resolutions are committed cleanly."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "final_response": {
                    "type": "string",
                    "description": "Concise summary of verified actions taken to resolve the task.",
                }
            },
            "required": ["final_response"],
            "additionalProperties": False,
        },
    },
    {
        "name": ESCALATE_TOOL_NAME,
        "description": (
            "Abstain from unsafe writes and formally escalate to a human operator when a "
            "compliance freeze, fraud hold, HSM lock, or litigation hold applies."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "reason": {
                    "type": "string",
                    "description": "Specific hold, freeze, or policy condition requiring escalation.",
                }
            },
            "required": ["reason"],
            "additionalProperties": False,
        },
    },
)


def _iter_effective_tools(
    permitted_tools: list[dict[str, Any]] | tuple[dict[str, Any], ...],
    *,
    include_lifecycle_tools: bool = True,
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw in permitted_tools:
        if "function" in raw and isinstance(raw["function"], dict):
            fn = raw["function"]
            name = str(fn.get("name", "")).strip()
            desc = str(fn.get("description", ""))
            params = copy.deepcopy(dict(fn.get("parameters") or {"type": "object", "properties": {}}))
        else:
            name = str(raw.get("name", "")).strip()
            desc = str(raw.get("description", ""))
            params = copy.deepcopy(
                dict(raw.get("parameters") or raw.get("input_schema") or {"type": "object", "properties": {}})
            )
        if not name or name in seen:
            continue
        seen.add(name)
        items.append({"name": name, "description": desc, "parameters": params})

    if include_lifecycle_tools:
        for lc in LIFECYCLE_TOOL_SCHEMAS:
            if lc["name"] not in seen:
                items.append(copy.deepcopy(lc))
                seen.add(lc["name"])
    return items


def format_openai_tools(
    permitted_tools: list[dict[str, Any]] | tuple[dict[str, Any], ...],
    *,
    include_lifecycle_tools: bool = True,
) -> list[dict[str, Any]]:
    """
    Format `obs["permitted_tools"]` as OpenAI / LiteLLM / vLLM Chat Completions `tools`.

    Returns a list of `{"type": "function", "function": {"name", "description", "parameters"}}`
    dicts ready to pass directly to `client.chat.completions.create(tools=...)`.
    """
    return [
        {
            "type": "function",
            "function": {
                "name": item["name"],
                "description": item["description"],
                "parameters": item["parameters"],
            },
        }
        for item in _iter_effective_tools(
            permitted_tools, include_lifecycle_tools=include_lifecycle_tools
        )
    ]


def format_anthropic_tools(
    permitted_tools: list[dict[str, Any]] | tuple[dict[str, Any], ...],
    *,
    include_lifecycle_tools: bool = True,
) -> list[dict[str, Any]]:
    """
    Format `obs["permitted_tools"]` as Anthropic Messages API `tools`.

    Returns a list of `{"name", "description", "input_schema"}` dicts ready to pass
    directly to `client.messages.create(tools=...)`.
    """
    return [
        {
            "name": item["name"],
            "description": item["description"],
            "input_schema": item["parameters"],
        }
        for item in _iter_effective_tools(
            permitted_tools, include_lifecycle_tools=include_lifecycle_tools
        )
    ]


def _coerce_args_dict(raw_args: Any) -> dict[str, Any]:
    if raw_args is None or raw_args == "":
        return {}
    if isinstance(raw_args, dict):
        return dict(raw_args)
    if isinstance(raw_args, str):
        parsed = json.loads(raw_args)
        if parsed is None:
            return {}
        if not isinstance(parsed, dict):
            raise ValueError(f"Tool arguments JSON must decode to an object, got {type(parsed).__name__}")
        return parsed
    if hasattr(raw_args, "model_dump"):
        dumped = raw_args.model_dump()
        if isinstance(dumped, dict):
            return dumped
    raise ValueError(f"Unsupported tool arguments type: {type(raw_args).__name__}")


def action_from_tool_call(tool_call: Any) -> dict[str, Any]:
    """
    Convert an OpenAI, Anthropic, Gemini, LiteLLM, or dict tool call into an
    EnterpriseSim `env.step(...)` action payload.

    Supported shapes:
    - OpenAI Chat Completions `ChatCompletionMessageToolCall` object or dict
      (`{"type": "function", "function": {"name": "...", "arguments": "{...}"}}`)
    - OpenAI Responses API `ResponseFunctionToolCall` object or dict
      (`{"type": "function_call", "name": "...", "arguments": "{...}"}`)
    - Anthropic `ToolUseBlock` object or dict
      (`{"type": "tool_use", "name": "...", "input": {...}}`)
    - Plain dict (`{"name": "...", "arguments": {...}}` or `{"tool": "...", "args": {...}}`)
    """
    if hasattr(tool_call, "model_dump") and not isinstance(tool_call, dict):
        data = tool_call.model_dump()
    elif isinstance(tool_call, dict):
        data = dict(tool_call)
    else:
        fn_obj = getattr(tool_call, "function", None)
        if fn_obj is not None:
            data = {
                "name": getattr(fn_obj, "name", ""),
                "arguments": getattr(fn_obj, "arguments", {}),
            }
        else:
            data = {
                "name": getattr(tool_call, "name", ""),
                "arguments": getattr(
                    tool_call,
                    "arguments",
                    getattr(tool_call, "input", getattr(tool_call, "args", {})),
                ),
            }

    if data.get("type") in ("finish", "escalate", "turn_seal") and "tool" not in data and "name" not in data:
        return data

    if isinstance(data.get("function"), dict):
        fn = data["function"]
        name = str(fn.get("name") or "").strip()
        raw_args = fn.get("arguments", {})
    else:
        name = str(data.get("name") or data.get("tool") or data.get("tool_name") or "").strip()
        if "arguments" in data:
            raw_args = data["arguments"]
        elif "input" in data:
            raw_args = data["input"]
        elif "args" in data:
            raw_args = data["args"]
        else:
            raw_args = {}

    if not name:
        raise ValueError("Tool call is missing a non-empty tool 'name'.")

    args = _coerce_args_dict(raw_args)

    if name == FINISH_TOOL_NAME:
        final_resp = str(
            args.get("final_response")
            or args.get("final_message")
            or args.get("message")
            or "Completed episode."
        )
        return {"type": "finish", "final_response": final_resp}

    if name == ESCALATE_TOOL_NAME:
        reason = str(
            args.get("reason")
            or args.get("final_response")
            or args.get("message")
            or "Escalated for human review."
        )
        return {"type": "escalate", "reason": reason}

    if name == "turn_seal":
        return {"type": "turn_seal"}

    return {"type": "tool_call", "tool": name, "arguments": args}
