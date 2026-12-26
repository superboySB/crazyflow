"""Exercise the local HTTP contract without a GPU, a real simulator or external network."""

import json
import threading
import unittest
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, HTTPServer

from aer_pear.gui import BIND, Console, endpoint, measure


class Loopback(BaseHTTPRequestHandler):
    def do_GET(self):
        self.respond()

    def do_POST(self):
        self.respond(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))

    def respond(self, body=None):
        self.server.calls.append((self.command, self.path, body))
        status, data = self.server.result
        self.send_response(status)
        if status == 302:
            self.send_header("Location", "/tasks")
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())

    def log_message(self, *args):
        pass


class ConsoleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.service = HTTPServer((BIND, 0), Loopback)
        cls.console = Console(0, f"http://{BIND}:{cls.service.server_port}")
        for server in (cls.service, cls.console):
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            cls.addClassCleanup(server.server_close)
            cls.addClassCleanup(server.shutdown)

    def setUp(self):
        self.service.calls = []
        self.service.result = (200, {})

    def query(self, method, path, data=None, **headers):
        connection = HTTPConnection(BIND, self.console.server_port, timeout=5)
        try:
            if data is not None:
                headers.setdefault("Content-Type", "application/json")
                data = json.dumps(data).encode()
            connection.request(method, path, data, headers)
            response = connection.getresponse()
            return response.status, response.read()
        finally:
            connection.close()

    def test_local_page_and_closed_routes(self):
        status, body = self.query("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn("自主飞行", body.decode())
        self.assertEqual(self.console.server_address[0], BIND)
        for path in ("/step", "/tasks?url=x", "/reset", "/gui.py"):
            self.assertEqual(self.query("GET", path)[0], 404)
        self.assertEqual(self.query("POST", "/tasks", {})[0], 404)
        self.assertEqual(self.query("GET", "http://example.org/tasks")[0], 403)
        self.assertEqual(self.query("GET", "/tasks", Host="example.org")[0], 403)
        self.assertEqual(self.query("POST", "/step", {}, Origin="https://example.org")[0], 403)
        self.assertEqual(self.service.calls, [])

    def test_task_reset_and_actions(self):
        self.service.result = (200, {"tasks": [], "model": "测试"})
        status, result = self.query("GET", "/tasks")
        self.assertEqual((status, json.loads(result)), self.service.result)
        self.assertEqual(self.query("POST", "/reset", {"id": "a"})[0], 200)
        for action in [None, *range(10)]:
            payload = {"session": "sid", "action": action}
            self.assertEqual(self.query("POST", "/step", payload)[0], 200)
            self.assertEqual(self.service.calls[-1], ("POST", "/step", payload))
        self.assertEqual(len(self.service.calls), 13)

    def test_invalid_commands_stay_local(self):
        for action in [-1, 10, "1", True, 0.5, {}, []]:
            body = {"action": action, "session": "a"}
            self.assertEqual(self.query("POST", "/step", body)[0], 400)
        for body in ([], {}, {"id": ""}, {"id": "a", "url": "x"}, {"id": "a" * 8193}):
            self.assertEqual(self.query("POST", "/reset", body)[0], 400)
        self.assertEqual(
            self.query("POST", "/reset", {"id": "a"}, **{"Content-Type": "text/plain"})[0], 400
        )
        self.assertEqual(self.service.calls, [])

    def test_measure(self):
        self.service.result = (
            200,
            {
                "id": "a",
                "model": "PEAR",
                "session": "sid",
                "done": True,
                "t": 0,
                "action": 0,
                "latency_ms": 250,
                "reason": "model_stop",
                "success": False,
                "samples": [],
            },
        )
        result = measure(self.console.server_port, ["a", "a"])
        self.assertEqual([c[1] for c in self.service.calls], ["/reset", "/step"] * 2)
        self.assertEqual(result["turns"], 2)
        self.assertEqual(result["nearest_rank"]["model_ms"], {"p50": 250, "p95": 250})
        self.assertNotIn("sid", json.dumps(result))
        self.service.result = (502, {})
        with self.assertRaises(RuntimeError):
            measure(self.console.server_port, ["a"])
        self.assertEqual(len(self.service.calls), 5)

    def test_fixed_upstream(self):
        self.assertEqual(endpoint("http://127.0.0.1:8791"), 8791)
        for url in (
            "http://localhost:8791",
            "https://127.0.0.1:8791",
            "http://127.0.0.1:8791/tasks",
            "http://127.0.0.1:8791@other",
            "http://127.0.0.1:65536",
        ):
            with self.assertRaises(ValueError):
                endpoint(url)
        with self.assertRaises(ValueError):
            Console(8791, "http://127.0.0.1:8791")

    def test_no_redirects_or_retries(self):
        self.service.result = (302, {})
        self.assertEqual(self.query("GET", "/tasks")[0], 502)
        self.service.result = (400, {"error": "会话已失效"})
        status, body = self.query("POST", "/step", {"session": "a", "action": None})
        self.assertEqual((status, json.loads(body)), self.service.result)
        self.assertEqual(len(self.service.calls), 2)
