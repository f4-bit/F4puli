"""Zero-dependency OpenAI-compatible HTTP/SSE server for F4puli (stdlib ThreadingHTTPServer)."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import sys
import threading
import time
from typing import Any, Dict, Optional
import uuid

import torch

from f4puli.tools import parse_puli_output, validate_tools

MODEL_ID = "loyal-puli-1.5-30b"


def make_handler(session: Any, profile_name: str, gpu_lock: threading.Lock):
    class OpenAIHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/health":
                vram_gb = round(torch.cuda.memory_allocated() / 1e9, 3) if torch.cuda.is_available() else 0.0
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "model": MODEL_ID,
                        "profile": profile_name,
                        "cached_tokens": len(session.cached_ids),
                        "vram_alloc_gb": vram_gb,
                    },
                )
                return
            if self.path == "/v1/models":
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": MODEL_ID,
                                "object": "model",
                                "owned_by": "loyalai-f4puli",
                            }
                        ],
                    },
                )
                return
            self._send_json(404, {"error": {"message": f"Unknown path: {self.path}"}})

        def do_POST(self) -> None:
            if self.path != "/v1/chat/completions":
                self._send_json(404, {"error": {"message": f"Unknown path: {self.path}"}})
                return

            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(400, {"error": {"message": "Invalid Content-Length header"}})
                return
            if length < 0:
                self._send_json(400, {"error": {"message": "Content-Length must be non-negative"}})
                return
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                req = json.loads(raw.decode("utf-8"))
            except json.JSONDecodeError as exc:
                self._send_json(400, {"error": {"message": f"Invalid JSON: {exc}"}})
                return

            messages = req.get("messages") or []
            if not messages:
                self._send_json(400, {"error": {"message": "messages must be non-empty"}})
                return
            try:
                max_tokens = int(req.get("max_tokens", 256))
            except (TypeError, ValueError):
                self._send_json(400, {"error": {"message": "max_tokens must be a positive integer"}})
                return
            if max_tokens <= 0:
                self._send_json(400, {"error": {"message": "max_tokens must be a positive integer"}})
                return
            stream_mode = bool(req.get("stream", False))
            chat_template_kwargs = req.get("chat_template_kwargs")
            if chat_template_kwargs is None:
                chat_template_kwargs = {}
            elif not isinstance(chat_template_kwargs, dict):
                self._send_json(400, {"error": {"message": "chat_template_kwargs must be an object"}})
                return
            reasoning_effort = str(req.get("reasoning_effort") or chat_template_kwargs.get("reasoning_effort", "low"))

            try:
                validated_tools = validate_tools(req.get("tools"))
            except ValueError as exc:
                self._send_json(400, {"error": {"message": str(exc)}})
                return

            tool_choice = req.get("tool_choice")
            if tool_choice is not None and not isinstance(tool_choice, (str, dict)):
                self._send_json(400, {"error": {"message": "tool_choice must be a string or object"}})
                return
            active_tools = None if tool_choice == "none" else validated_tools

            response_format = req.get("response_format")
            if response_format is not None and not isinstance(response_format, dict):
                self._send_json(400, {"error": {"message": "response_format must be an object"}})
                return

            gen_kwargs: Dict[str, Any] = {
                "max_tokens": max_tokens,
                "reasoning_effort": reasoning_effort,
            }
            if active_tools is not None:
                gen_kwargs["tools"] = active_tools
            if response_format is not None:
                gen_kwargs["response_format"] = response_format

            req_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
            created = int(time.time())

            with gpu_lock:
                try:
                    if stream_mode:
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.send_header("Cache-Control", "no-cache")
                        self.send_header("Connection", "close")
                        self.end_headers()

                        last_stats: Optional[Dict[str, Any]] = None
                        if active_tools is None:
                            for ev in session.generate_stream(messages, **gen_kwargs):
                                if ev["finish_reason"] is None:
                                    chunk = {
                                        "id": req_id,
                                        "object": "chat.completion.chunk",
                                        "created": created,
                                        "model": MODEL_ID,
                                        "choices": [
                                            {
                                                "index": 0,
                                                "delta": {"content": ev["delta_text"]},
                                                "finish_reason": None,
                                            }
                                        ],
                                    }
                                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                                    self.wfile.flush()
                                else:
                                    last_stats = ev.get("stats")
                                    final_chunk = {
                                        "id": req_id,
                                        "object": "chat.completion.chunk",
                                        "created": created,
                                        "model": MODEL_ID,
                                        "choices": [
                                            {
                                                "index": 0,
                                                "delta": {},
                                                "finish_reason": ev["finish_reason"],
                                            }
                                        ],
                                        "f4puli_stats": last_stats,
                                    }
                                    self.wfile.write(f"data: {json.dumps(final_chunk)}\n\n".encode("utf-8"))
                                    self.wfile.write(b"data: [DONE]\n\n")
                                    self.wfile.flush()
                            return

                        # Tool-enabled SSE: parse complete assistant turn into OpenAI delta chunks.
                        parts: list[str] = []
                        finish_reason = "length"
                        for ev in session.generate_stream(messages, **gen_kwargs):
                            if ev["finish_reason"] is None:
                                parts.append(ev["delta_text"])
                            else:
                                finish_reason = ev["finish_reason"]
                                last_stats = ev.get("stats")
                        parsed = parse_puli_output("".join(parts), tools=active_tools)
                        if parsed.content:
                            content_chunk = {
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": MODEL_ID,
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": {"role": "assistant", "content": parsed.content},
                                        "finish_reason": None,
                                    }
                                ],
                            }
                            self.wfile.write(f"data: {json.dumps(content_chunk)}\n\n".encode("utf-8"))
                        for idx, tc in enumerate(parsed.tool_calls):
                            tc_chunk = {
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": MODEL_ID,
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": {
                                            "tool_calls": [
                                                {
                                                    "index": idx,
                                                    "id": tc["id"],
                                                    "type": "function",
                                                    "function": tc["function"],
                                                }
                                            ]
                                        },
                                        "finish_reason": None,
                                    }
                                ],
                            }
                            self.wfile.write(f"data: {json.dumps(tc_chunk)}\n\n".encode("utf-8"))
                        final_chunk = {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": MODEL_ID,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {},
                                    "finish_reason": "tool_calls" if parsed.tool_calls else finish_reason,
                                }
                            ],
                            "f4puli_stats": last_stats,
                        }
                        self.wfile.write(f"data: {json.dumps(final_chunk)}\n\n".encode("utf-8"))
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                        return

                    parts = []
                    finish_reason = "length"
                    last_stats = None
                    for ev in session.generate_stream(messages, **gen_kwargs):
                        if ev["finish_reason"] is None:
                            parts.append(ev["delta_text"])
                        else:
                            finish_reason = ev["finish_reason"]
                            last_stats = ev.get("stats")

                    parsed = parse_puli_output("".join(parts), tools=active_tools)
                    message: Dict[str, Any] = {"role": "assistant", "content": parsed.content}
                    if parsed.reasoning_content:
                        message["reasoning_content"] = parsed.reasoning_content
                    if parsed.tool_calls:
                        message["tool_calls"] = parsed.tool_calls
                        finish_reason = "tool_calls"
                    stats = last_stats or {}
                    self._send_json(
                        200,
                        {
                            "id": req_id,
                            "object": "chat.completion",
                            "created": created,
                            "model": MODEL_ID,
                            "choices": [
                                {
                                    "index": 0,
                                    "message": message,
                                    "finish_reason": finish_reason,
                                }
                            ],
                            "usage": {
                                "prompt_tokens": stats.get("prompt_tokens", 0),
                                "completion_tokens": stats.get("completion_tokens", 0),
                                "total_tokens": stats.get("prompt_tokens", 0) + stats.get("completion_tokens", 0),
                            },
                            "f4puli_stats": stats,
                        },
                    )
                except Exception as exc:
                    print(f"[f4puli.server] request error: {exc}", file=sys.stderr, flush=True)
                    if not stream_mode:
                        self._send_json(500, {"error": {"message": str(exc)}})

    return OpenAIHandler


def create_server(session: Any, profile_name: str, host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    lock = threading.Lock()
    handler = make_handler(session, profile_name, lock)
    return ThreadingHTTPServer((host, port), handler)
