"""OpenAI Tool Calling helpers and Loyal Puli 1.5 (<atem:function_calls>) parser.

Pure Python standard-library module bridging OpenAI Chat Completions tool schemas,
multi-turn message normalization for chat_template.jinja, and parallel tool-call parsing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import html
import json
import re
from typing import Any, Dict, List, Optional
import uuid

_SEG_SPLIT_RE = re.compile(r"(?:<\|eom\|>|<\|eot\|>|<\|start\|>assistant)")
_RECIPIENT_RE = re.compile(r"^\s*to=([^\s<]+)\s*<\|message\|>(.*)$", re.DOTALL)
_FN_BLOCK_RE = re.compile(r"<atem:function_calls>(.*?)</atem:function_calls>", re.DOTALL)
_INVOKE_RE = re.compile(r'<atem:invoke\s+name="([^"]+)">(.*?)</atem:invoke>', re.DOTALL)
_PARAM_RE = re.compile(r'<atem:parameter\s+name="([^"]+)">(.*?)</atem:parameter>', re.DOTALL)


@dataclass
class ParsedAssistantTurn:
    """Structured representation of a single Loyal Puli 1.5 assistant turn."""

    content: Optional[str]
    reasoning_content: Optional[str] = None
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    has_protocol_tags: bool = False


def validate_tools(tools: Any) -> Optional[List[Dict[str, Any]]]:
    """Validate OpenAI function/namespace tool definitions (fail-fast)."""
    if tools is None:
        return None
    if not isinstance(tools, list):
        raise ValueError("tools must be a list")
    if len(tools) == 0:
        return None
    for idx, tool in enumerate(tools):
        if not isinstance(tool, dict):
            raise ValueError(f"tools[{idx}] must be an object")
        if tool.get("type") == "namespace":
            name = tool.get("name")
            if not isinstance(name, str) or not name.strip():
                raise ValueError(f"tools[{idx}] namespace requires a non-empty 'name'")
            members = tool.get("tools")
            if members is not None and not isinstance(members, list):
                raise ValueError(f"tools[{idx}].tools must be a list")
        else:
            fn = tool.get("function") if isinstance(tool.get("function"), dict) else tool
            name = fn.get("name")
            if not isinstance(name, str) or not name.strip():
                raise ValueError(f"tools[{idx}] requires a non-empty function 'name'")
    return tools


def normalize_messages_for_template(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Return a shallow-copied message list with tool_calls[].function.arguments as dicts.

    Puli's chat_template.jinja requires tool call arguments to be a mapping (dict) because
    the Jinja sandbox has no JSON parser.
    """
    normalized: List[Dict[str, Any]] = []
    for m_idx, msg in enumerate(messages):
        if not isinstance(msg, dict):
            raise ValueError(f"messages[{m_idx}] must be an object")
        tool_calls = msg.get("tool_calls")
        if not tool_calls:
            normalized.append(dict(msg))
            continue
        if not isinstance(tool_calls, list):
            raise ValueError(f"messages[{m_idx}].tool_calls must be a list")

        new_tcs: List[Dict[str, Any]] = []
        for t_idx, tc in enumerate(tool_calls):
            if not isinstance(tc, dict) or not isinstance(tc.get("function"), dict):
                raise ValueError(f"messages[{m_idx}].tool_calls[{t_idx}] must have a 'function' object")
            fn = dict(tc["function"])
            args = fn.get("arguments", {})
            if isinstance(args, str):
                try:
                    parsed = json.loads(args) if args.strip() else {}
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"messages[{m_idx}].tool_calls[{t_idx}].function.arguments is invalid JSON: {exc}"
                    ) from exc
                if not isinstance(parsed, dict):
                    raise ValueError(
                        f"messages[{m_idx}].tool_calls[{t_idx}].function.arguments must decode to a JSON object"
                    )
                fn["arguments"] = parsed
            elif args is None:
                fn["arguments"] = {}
            elif not isinstance(args, dict):
                raise ValueError(
                    f"messages[{m_idx}].tool_calls[{t_idx}].function.arguments must be a dict or JSON object string"
                )
            new_tc = dict(tc)
            new_tc["function"] = fn
            new_tcs.append(new_tc)

        new_msg = dict(msg)
        new_msg["tool_calls"] = new_tcs
        normalized.append(new_msg)
    return normalized


def _build_param_type_map(tools: Optional[List[Dict[str, Any]]]) -> Dict[str, Dict[str, Any]]:
    """Map function names (including namespace.fn) to {param_name: schema_type}."""
    type_map: Dict[str, Dict[str, Any]] = {}
    if not tools:
        return type_map

    def _register(name: str, fn: Dict[str, Any]) -> None:
        params = fn.get("parameters")
        props = params.get("properties") if isinstance(params, dict) else None
        if isinstance(props, dict):
            type_map[name] = {
                k: v.get("type") for k, v in props.items() if isinstance(v, dict) and "type" in v
            }

    for tool in tools:
        if not isinstance(tool, dict):
            continue
        if tool.get("type") == "namespace":
            ns_name = str(tool.get("name", ""))
            for member in tool.get("tools") or []:
                if isinstance(member, dict):
                    mfn = member.get("function") if isinstance(member.get("function"), dict) else member
                    if mfn.get("name"):
                        _register(f"{ns_name}.{mfn['name']}", mfn)
        else:
            fn = tool.get("function") if isinstance(tool.get("function"), dict) else tool
            if fn.get("name"):
                _register(str(fn["name"]), fn)
    return type_map


def _coerce_param_value(raw_val: str, schema_type: Any) -> Any:
    """Convert an <atem:parameter> text value using the JSON schema type when available."""
    # Strings must be preserved verbatim (no stripping, no numeric conversion of "007").
    if schema_type == "string":
        return raw_val
    if isinstance(schema_type, list) and "string" in schema_type and len(schema_type) == 1:
        return raw_val

    stripped = raw_val.strip()
    if stripped == "":
        return raw_val

    # Parse structured JSON, booleans, null, or numbers.
    if (
        stripped in ("true", "false", "null")
        or (stripped[0] in "{[" and stripped[-1] in "}]")
        or schema_type in ("integer", "number", "boolean", "array", "object", "null")
    ):
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            return raw_val

    # Schema absent/unknown: allow clean numeric literals, otherwise keep string verbatim.
    if re.fullmatch(r"-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?", stripped):
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            return raw_val
    return raw_val


def _extract_tool_calls_from_text(
    text: str, param_types: Dict[str, Dict[str, Any]]
) -> List[Dict[str, Any]]:
    calls: List[Dict[str, Any]] = []
    for block in _FN_BLOCK_RE.findall(text):
        for raw_name, invoke_body in _INVOKE_RE.findall(block):
            fn_name = html.unescape(raw_name)
            fn_schema = param_types.get(fn_name, {})
            args: Dict[str, Any] = {}
            for raw_key, raw_val in _PARAM_RE.findall(invoke_body):
                key = html.unescape(raw_key)
                args[key] = _coerce_param_value(raw_val, fn_schema.get(key))
            calls.append(
                {
                    "id": f"call_{uuid.uuid4().hex[:12]}",
                    "type": "function",
                    "function": {
                        "name": fn_name,
                        "arguments": json.dumps(args, ensure_ascii=False),
                    },
                }
            )
    return calls


def parse_puli_output(
    raw_text: str, tools: Optional[List[Dict[str, Any]]] = None
) -> ParsedAssistantTurn:
    """Parse Loyal Puli 1.5 assistant protocol output into OpenAI-compatible fields."""
    has_tags = ("<atem:function_calls>" in raw_text) or bool(
        re.search(r"to=[^\s<]+\s*<\|message\|>", raw_text)
    )
    if not has_tags:
        return ParsedAssistantTurn(
            content=raw_text,
            reasoning_content=None,
            tool_calls=[],
            has_protocol_tags=False,
        )

    param_types = _build_param_type_map(tools)
    reasoning_parts: List[str] = []
    content_parts: List[str] = []
    tool_calls: List[Dict[str, Any]] = []

    for seg in _SEG_SPLIT_RE.split(raw_text):
        if not seg.strip():
            continue
        m = _RECIPIENT_RE.match(seg)
        if m:
            recipient = m.group(1)
            body = m.group(2)
            if recipient == "self":
                if body:
                    reasoning_parts.append(body)
            elif recipient in ("user", "commentary"):
                if "<atem:function_calls>" in body:
                    tool_calls.extend(_extract_tool_calls_from_text(body, param_types))
                    cleaned = _FN_BLOCK_RE.sub("", body).strip()
                    if cleaned:
                        content_parts.append(cleaned)
                elif body:
                    content_parts.append(body)
            else:
                if "<atem:function_calls>" in body:
                    tool_calls.extend(_extract_tool_calls_from_text(body, param_types))
                elif body:
                    content_parts.append(body)
        else:
            if "<atem:function_calls>" in seg:
                tool_calls.extend(_extract_tool_calls_from_text(seg, param_types))
                cleaned = _FN_BLOCK_RE.sub("", seg).strip()
                if cleaned:
                    content_parts.append(cleaned)
            elif seg.strip():
                content_parts.append(seg)

    reasoning = "\n".join(reasoning_parts) if reasoning_parts else None
    if content_parts:
        content: Optional[str] = "\n".join(content_parts)
    elif tool_calls:
        content = None
    else:
        content = ""

    return ParsedAssistantTurn(
        content=content,
        reasoning_content=reasoning,
        tool_calls=tool_calls,
        has_protocol_tags=True,
    )
