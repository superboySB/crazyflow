"""Small loopback transport: JSON only, no arbitrary methods, file names or pickle."""

from __future__ import annotations

import http.client
import json
import traceback
from http.server import BaseHTTPRequestHandler, HTTPServer


def request(port, path, body=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
    try:
        conn.request(
            "GET" if body is None else "POST",
            path,
            body=None if body is None else json.dumps(body, allow_nan=False),
            headers={"Content-Type": "application/json"},
        )
        r = conn.getresponse()
        result = json.loads(r.read())
        if r.status != 200:
            raise RuntimeError(result.get("error", r.status))
        return result
    finally:
        conn.close()


def serve(port, routes):
    """Use a single writer for JAX data and inference cache ownership."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def handle_call(self):
            try:
                if self.headers.get("Host") != f"127.0.0.1:{port}" or self.headers.get("Origin"):
                    raise ValueError("Local server only")
                route = routes[self.command, self.path]
                if self.command == "POST":
                    length = int(self.headers["Content-Length"])
                    if not 0 < length <= 1_000_000:
                        raise ValueError("Invalid request size")
                    result = route(json.loads(self.rfile.read(length)))
                else:
                    result = route()
                data = json.dumps(result, allow_nan=False, separators=(",", ":")).encode()
                status = 200
            except Exception as ex:  # noqa: BLE001 - RPC boundary, keep the server alive
                traceback.print_exc()
                data = json.dumps({"error": str(ex)[:300]}).encode()
                status = 400
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        do_GET = do_POST = handle_call

    with HTTPServer(("127.0.0.1", port), Handler) as server:
        print("Serving", port, flush=True)
        server.serve_forever()
