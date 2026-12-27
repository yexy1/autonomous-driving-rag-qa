"""Entry point for the v0.1 autonomous-driving Q&A prototype (SSE Web + CLI)."""

from __future__ import annotations

import argparse
import json
import os
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from llm_client import BASELINE_PROMPTS, ask_llm, stream_llm
from rag_store import get_rag

BASE_DIR = Path(__file__).resolve().parent
INDEX_HTML_PATH = BASE_DIR / "index.html"


class PrototypeHandler(BaseHTTPRequestHandler):
    """HTTP handler serving the web page, blocking /api/chat, and SSE /api/chat/stream."""

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _send_html(self, status: int, html: str) -> None:
        raw = html.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _parse_chat_body(self) -> dict[str, Any] | None:
        try:
            content_length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(content_length).decode("utf-8")
            body = json.loads(raw_body or "{}")
        except (ValueError, UnicodeDecodeError):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "请求体不是合法的 JSON 格式。"})
            return None
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "messages 不能为空。"})
            return None
        return body

    def do_GET(self) -> None:  # noqa: N802
        if self.path in {"/", "/index.html"}:
            if not INDEX_HTML_PATH.exists():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "index.html not found"})
                return
            self._send_html(HTTPStatus.OK, INDEX_HTML_PATH.read_text(encoding="utf-8"))
            return

        if self.path == "/api/health":
            rag = get_rag()
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "version": "0.1.5-final",
                    "modes": list(BASELINE_PROMPTS.keys()),
                    "chunks": rag.doc_count,
                    "structured_tables": rag.structured_tables_count,
                    "has_lsa": rag.has_lsa,
                    "has_env_key": bool(os.environ.get("LLM_API_KEY")),
                },
            )
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

    def do_POST(self) -> None:  # noqa: N802
        if self.path == "/api/chat":
            body = self._parse_chat_body()
            if body is None:
                return
            try:
                result = ask_llm(
                    messages=body["messages"],
                    mode=str(body.get("mode", "general")),
                    api_base=str(body.get("api_base", "")),
                    api_key=str(body.get("api_key", "")),
                    model=str(body.get("model", "")),
                    temperature=float(body.get("temperature", 0.2)),
                    use_rag=bool(body.get("use_rag", False)),
                    gate_threshold=float(body.get("gate_threshold", 4.5)),
                    fallback_to_llm=bool(body.get("fallback_to_llm", True)),
                )
            except Exception as exc:  # noqa: BLE001
                self._send_json(HTTPStatus.BAD_GATEWAY, {"error": str(exc)})
                return
            self._send_json(HTTPStatus.OK, result)
            return

        if self.path == "/api/chat/stream":
            body = self._parse_chat_body()
            if body is None:
                return
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

            try:
                for event in stream_llm(
                    messages=body["messages"],
                    mode=str(body.get("mode", "general")),
                    api_base=str(body.get("api_base", "")),
                    api_key=str(body.get("api_key", "")),
                    model=str(body.get("model", "")),
                    temperature=float(body.get("temperature", 0.2)),
                    use_rag=bool(body.get("use_rag", False)),
                    gate_threshold=float(body.get("gate_threshold", 4.5)),
                    fallback_to_llm=bool(body.get("fallback_to_llm", True)),
                ):
                    chunk = f"data: {json.dumps(event, ensure_ascii=False)}\n\n".encode("utf-8")
                    self.wfile.write(chunk)
                    self.wfile.flush()
            except Exception as exc:  # noqa: BLE001
                err_chunk = f"data: {json.dumps({'type': 'error', 'error': str(exc)}, ensure_ascii=False)}\n\n".encode("utf-8")
                self.wfile.write(err_chunk)
                self.wfile.flush()
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})


def create_server(host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), PrototypeHandler)


def run_cli() -> None:
    mode = "general"
    use_rag = True
    fallback_to_llm = True
    history: list[dict[str, str]] = []
    print("=== 自动驾驶路径规划与世界模型问答原型 (v0.1.4 Hybrid+Export CLI) ===")
    print("指令：/mode planning|world_model|general | /rag on|off | /fallback on|off | /export | /clear | /exit\n")
    session_logs: list[dict[str, Any]] = []

    while True:
        try:
            user_input = input(f"[{mode}|RAG={'ON' if use_rag else 'OFF'}|FB={'ON' if fallback_to_llm else 'OFF'}] 你：").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已退出。")
            break

        if not user_input:
            continue
        if user_input == "/exit":
            break
        if user_input == "/clear":
            history.clear()
            session_logs.clear()
            print("已清空当前对话历史。\n")
            continue
        if user_input == "/export":
            out_json = BASE_DIR / "cli_session_export.json"
            out_md = BASE_DIR / "cli_session_export.md"
            out_json.write_text(json.dumps(session_logs, ensure_ascii=False, indent=2), encoding="utf-8")
            md_lines = ["# 路途与推演 CLI 会话记录\n"]
            for i, rec in enumerate(session_logs, 1):
                md_lines.append(f"## 第 {i} 轮\n- **问题**：{rec['question']}\n- **模式**：{rec['mode']} (RAG={rec['use_rag']}, TopScore={rec.get('top_score')})\n- **回答**：\n{rec['reply']}\n")
            out_md.write_text("\n".join(md_lines), encoding="utf-8")
            print(f"已导出会话至：{out_md} 与 {out_json}\n")
            continue
        if user_input.startswith("/rag "):
            flag = user_input.split(maxsplit=1)[1].strip().lower()
            use_rag = flag == "on"
            print(f"RAG 检索已{'开启' if use_rag else '关闭'}。\n")
            continue
        if user_input.startswith("/fallback "):
            flag = user_input.split(maxsplit=1)[1].strip().lower()
            fallback_to_llm = flag == "on"
            print(f"库外自动调用云端模型已{'开启' if fallback_to_llm else '关闭'}。\n")
            continue
        if user_input.startswith("/mode "):
            target = user_input.split(maxsplit=1)[1].strip()
            if target in BASELINE_PROMPTS:
                mode = target
                print(f"已切换问答方向为：{mode}\n")
            continue

        history.append({"role": "user", "content": user_input})
        print("\n助手：", end="", flush=True)
        full_reply = []
        meta: dict[str, Any] = {}
        try:
            for ev in stream_llm(messages=history, mode=mode, use_rag=use_rag, fallback_to_llm=fallback_to_llm):
                if ev["type"] == "delta":
                    print(ev["content"], end="", flush=True)
                    full_reply.append(ev["content"])
                elif ev["type"] == "done":
                    meta = ev
                elif ev["type"] == "error":
                    raise RuntimeError(ev["error"])
        except Exception as exc:  # noqa: BLE001
            history.pop()
            print(f"\n[错误] {exc}\n")
            continue

        reply_str = "".join(full_reply)
        history.append({"role": "assistant", "content": reply_str})
        session_logs.append(
            {
                "question": user_input,
                "reply": reply_str,
                "mode": mode,
                "use_rag": use_rag,
                "top_score": meta.get("top_score"),
                "rag_sources": meta.get("rag_sources", []),
            }
        )
        print(
            f"\n—— 首字 {meta.get('ttft_ms')} ms · 总耗时 {meta.get('latency_ms')} ms"
            f" · 重试 {meta.get('retries', 0)} 次 · 裁剪 {meta.get('trimmed_count', 0)} 条\n"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="自动驾驶路径规划与世界模型智能问答 v0.1")
    parser.add_argument("--cli", action="store_true", help="以命令行流式模式运行")
    parser.add_argument("--open", action="store_true", help="启动后自动打开浏览器")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址")
    parser.add_argument("--port", type=int, default=8000, help="监听端口")
    args = parser.parse_args()

    if args.cli:
        run_cli()
        return

    get_rag()
    server = create_server(args.host, args.port)
    url = f"http://{args.host}:{args.port}"
    print(f"服务已启动：{url}")
    print("使用网页期间请保持本窗口开启；按 Ctrl+C 可停止服务。")
    if args.open:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n服务已关闭。")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
