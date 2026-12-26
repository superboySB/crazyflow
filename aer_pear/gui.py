"""Serve the local PEAR simulator console over a loopback-only SSH forward."""

from __future__ import annotations

import argparse
import json
import re
import time
from http.client import HTTPConnection, HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

BIND = "127.0.0.1"
MAX_REQUEST = 8192
MAX_REPLY = 16 * 1024 * 1024


def endpoint(value: str) -> int:
    """Only a port is configurable. Never forward a URL supplied by a browser."""
    match = re.fullmatch(r"http://127\.0\.0\.1:([1-9][0-9]{0,4})/?", value)
    if match is None or int(match[1]) > 65535:
        raise ValueError("上游地址必须为 http://127.0.0.1:端口")
    return int(match[1])


def payload(path: str, data: bytes) -> bytes:
    """Forward only the two exact simulator commands."""
    body = json.loads(data)
    fields = {"id"} if path == "/reset" else {"session", "action"}
    if not isinstance(body, dict) or set(body) != fields:
        raise ValueError
    key = body.get("id", body.get("session"))
    if not isinstance(key, str) or not key.strip():
        raise ValueError
    action = body.get("action")
    if action is not None and (type(action) is not int or not 0 <= action <= 9):
        raise ValueError
    return json.dumps(body).encode()


class Console(ThreadingHTTPServer):
    def __init__(self, port: int, upstream: str):
        self.upstream_port = endpoint(upstream)
        if self.upstream_port == port:
            raise ValueError("本地界面和 SSH 隧道需要不同的端口")
        self.page = Path(__file__).with_name("gui.html").read_bytes()
        super().__init__((BIND, port), Handler)


class Handler(BaseHTTPRequestHandler):
    server: Console

    def reply(self, status: int, data: bytes, mime: str = "application/json") -> None:
        self.send_response(status)
        self.send_header("Content-Type", f"{mime}; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; img-src data:; style-src 'unsafe-inline'; "
            "script-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'; "
            "base-uri 'none'; form-action 'none'",
        )
        self.end_headers()
        self.wfile.write(data)

    def error(self, status: int, message: str) -> None:
        self.reply(status, json.dumps({"error": message}).encode())

    def allowed(self) -> bool:
        host = self.headers.get("Host", "")
        port = self.server.server_port
        if host in {f"{BIND}:{port}", f"localhost:{port}"} and self.headers.get("Origin") in {
            None,
            f"http://{host}",
        }:
            return True
        self.error(403, "只接受本地页面请求")
        return False

    def do_GET(self) -> None:
        if not self.allowed():
            return
        if self.path == "/":
            self.reply(200, self.server.page, "text/html")
        elif self.path == "/tasks":
            self.forward()
        else:
            self.error(404, "未知路径")

    def do_POST(self) -> None:
        if not self.allowed():
            return
        if self.path not in {"/reset", "/step"}:
            self.error(404, "未知路径")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if (
                not 0 < length <= MAX_REQUEST
                or self.headers.get_content_type() != "application/json"
                or "Transfer-Encoding" in self.headers
            ):
                raise ValueError
            data = payload(self.path, self.rfile.read(length))
        except (ValueError, RecursionError):
            self.error(400, "请求参数有误")
            return
        self.forward(data)

    def forward(self, data: bytes | None = None) -> None:
        # No redirects, cookies, proxy environment, or implicit retries of actions.
        remote = HTTPConnection(BIND, self.server.upstream_port, timeout=600)
        try:
            headers = {"Content-Type": "application/json"} if data else {}
            remote.request(self.command, self.path, data, headers)
            result = remote.getresponse()
            raw = result.read(MAX_REPLY + 1)
            if (
                result.status not in (200, 400)
                or len(raw) > MAX_REPLY
                or not isinstance(json.loads(raw), dict)
            ):
                raise ValueError
        except (OSError, HTTPException, ValueError, RecursionError):
            self.error(502, "云端服务无响应或格式异常，请检查 SSH 隧道和模拟器进程")
            return
        finally:
            remote.close()
        self.reply(result.status, raw)


def measure(port: int, tasks: list[str]) -> dict:
    """Measure complete GUI replies over the actual loopback tunnel. Never retry a step."""

    def post(path, data):
        conn = HTTPConnection(BIND, port, timeout=610)
        try:
            start = time.perf_counter()
            conn.request(
                "POST",
                path,
                payload(path, json.dumps(data).encode()),
                {"Content-Type": "application/json"},
            )
            reply = conn.getresponse()
            raw = reply.read(MAX_REPLY + 1)
            ms = round((time.perf_counter() - start) * 1000, 2)
            if reply.status != 200 or len(raw) > MAX_REPLY:
                raise RuntimeError(f"{path} failed, HTTP {reply.status}")
            return json.loads(raw), ms
        finally:
            conn.close()

    flights, model = [], None
    for key in tasks:
        row, reset_ms = post("/reset", {"id": key})
        model = model or row["model"]
        steps = []
        for _ in range(20):
            row, ms = post("/step", {"session": row["session"], "action": None})
            if row["id"] != key or row["model"] != model:
                raise ValueError("Task or actor changed during the measurement")
            steps.append(
                {
                    "action": row["action"],
                    "flight_s": row["t"],
                    "model_ms": round(row["latency_ms"], 2),
                    "reply_ms": ms,
                    "frames": len(row["samples"]),
                }
            )
            if row["done"]:
                break
        else:
            raise RuntimeError("Simulator did not terminate within 20 turns")
        flights.append(
            {
                "id": key,
                "reset_ms": reset_ms,
                "steps": steps,
                "end": row["reason"],
                "success": row["success"],
            }
        )
    summary = {}
    for field in ("model_ms", "reply_ms"):
        values = sorted(s[field] for f in flights for s in f["steps"])
        summary[field] = {f"p{p}": values[(len(values) * p - 1) // 100] for p in (50, 95)}
    return {
        "model": model,
        "turns": sum(len(f["steps"]) for f in flights),
        "nearest_rank": summary,
        "flights": flights,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8790)
    parser.add_argument("--upstream", default="http://127.0.0.1:8791")
    parser.add_argument(
        "--measure", nargs="+", metavar="ID", help="Measure an existing local console"
    )
    args = parser.parse_args()
    if not 0 < args.port <= 65535:
        parser.error("本地端口应为 1 至 65535")
    if args.measure:
        print(json.dumps(measure(args.port, args.measure), indent=2, allow_nan=False))
        return
    try:
        server = Console(args.port, args.upstream)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    with server:
        print(f"PEAR GUI  http://{BIND}:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
