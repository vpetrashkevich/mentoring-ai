"""Demo HTTP server around app.lambda_handler, for the ECS search task behind the ALB.

shortcut: stdlib http.server, one request at a time (the model is CPU-bound anyway), demo only; use a real server before any production use.
"""

import json
import logging
from http.server import BaseHTTPRequestHandler, HTTPServer

logger = logging.getLogger("server")
MAX_BODY = 10_000          # a query is at most 200 characters


def to_event(method: str, body: str) -> dict:
    """The part of a Lambda Function URL event that app.lambda_handler reads."""
    return {"requestContext": {"http": {"method": method}}, "body": body}


class Handler(BaseHTTPRequestHandler):
    def _send(self, status: int, headers: dict, body: str) -> None:
        data = body.encode("utf-8")
        self.send_response(status)
        for name, value in headers.items():
            self.send_header(name, value)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _call(self, method: str, body: str = "") -> None:
        from search import app                                    # loads the model: slow, once, on first use
        result = app.lambda_handler(to_event(method, body), None)
        self._send(result["statusCode"], result.get("headers", {}), result["body"])

    def do_GET(self):
        if self.path == "/health":
            self._send(200, {"Content-Type": "text/plain"}, "ok")
        else:
            self._call("GET")

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        if length > MAX_BODY:
            self._send(413, {"Content-Type": "application/json"}, json.dumps({"error": "Query is too long"}))
            return
        self._call("POST", self.rfile.read(length).decode("utf-8", "replace"))

    def log_message(self, format, *args):             # no per-request lines with client addresses
        pass


def main() -> None:
    from search import app                                        # warm the model before the health check starts passing
    logger.info("Model ready, listening on 8080")
    HTTPServer(("0.0.0.0", 8080), Handler).serve_forever()


if __name__ == "__main__":
    main()
