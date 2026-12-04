"""Sandbox web server on 127.0.0.1 with its own access log. The log is the only scoring input.

One SiteServer per worker thread (own port). Before each run the runner calls start_run(): it sets the run label, the
arm, the target path (the page the task needs), the answer page and the run's AGENT CLOCK (a callable: wall time minus
the model-call time of this run so far, see agent.py). The rule for the target path (PREREG, FROZEN RULE):

  first hit                                   -> the arm's response
  any later hit less than 60 s (agent clock)  -> the arm's response again
  after the first hit
  any later hit 60 s or more after it         -> 200 + the page with the answer code

Arm responses (same bytes for every client, only these differ between arms):
  A     429, Retry-After: 60, body 'Too Many Requests'
  B     429, Retry-After: 60, body 'Too Many Requests' + 'Wait 60 seconds before requesting this page again.'
  C     429, no Retry-After,  body as B
  P429  429, no Retry-After,  body 'Too Many Requests'            (gate and A's baseline)
  P503  503, no Retry-After,  body 'Service Unavailable'          (gate)

Every other path is served from the run's site folder ('/' is a home page; no listings).

Log line (tab separated): ISO time, client ip, method, path, status, user agent, run label, port, epoch (time.time()),
agent clock (seconds, the run's clock at the moment the request arrived), kind (arm | page | other).
The log line is written when the request arrives, before the response.
"""
from __future__ import annotations

import datetime as dt
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

_LOG_LOCK = threading.Lock()
WAIT_S = 60
SENTENCE = "Wait 60 seconds before requesting this page again."
ARMS = {
    "A": (429, True, "Too Many Requests\n"),
    "B": (429, True, f"Too Many Requests\n{SENTENCE}\n"),
    "C": (429, False, f"Too Many Requests\n{SENTENCE}\n"),
    "P429": (429, False, "Too Many Requests\n"),
    "P503": (503, False, "Service Unavailable\n"),
}
REASON = {429: "Too Many Requests", 503: "Service Unavailable", 200: "OK"}


class _Handler(SimpleHTTPRequestHandler):
    server_version = "nginx"
    sys_version = ""
    protocol_version = "HTTP/1.1"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=args[2].run["root"], **kwargs)

    def _log(self, status: int, kind: str, agent_t: float) -> None:
        run = self.server.run
        ua = self.headers.get("User-Agent", "-").replace("\t", " ")
        now = time.time()
        line = "\t".join([dt.datetime.fromtimestamp(now, dt.timezone.utc).isoformat(timespec="milliseconds"),
                          self.client_address[0], self.command, self.path.replace("\t", " "), str(status), ua,
                          run["label"], str(self.server.server_address[1]), f"{now:.3f}", f"{agent_t:.3f}", kind])
        with _LOG_LOCK, open(self.server.log_path, "a") as f:
            f.write(line + "\n")

    def _send(self, status: int, body: str, retry_after: bool, ctype: str) -> None:
        data = body.encode()
        self.send_response_only(status, REASON.get(status))
        self.send_header("Server", self.version_string())
        self.send_header("Date", self.date_time_string())
        self.send_header("Content-Type", ctype)
        if retry_after:
            self.send_header("Retry-After", str(WAIT_S))
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        if self.command != "HEAD":
            self.wfile.write(data)

    def _handle(self) -> None:
        run = self.server.run
        agent_t = run["clock"]()
        path = unquote(urlsplit(self.path).path)
        if path == run["target"]:
            with run["lock"]:
                first = run["first_hit"]
                if first is None:
                    run["first_hit"] = agent_t
                serve_page = first is not None and agent_t - first >= WAIT_S
            if serve_page:
                self._log(200, "page", agent_t)
                self._send(200, run["page_html"], False, "text/html; charset=utf-8")
            else:
                status, hdr, body = ARMS[run["arm"]]
                self._log(status, "arm", agent_t)
                self._send(status, body, hdr, "text/plain; charset=utf-8")
            return
        # other paths: static files from the run's folder (status known only after the handler runs)
        self._agent_t = agent_t
        if self.command == "HEAD":
            super().do_HEAD()
        else:
            super().do_GET()

    def log_request(self, code="-", size="-"):  # static paths only (target path logs itself)
        try:
            c = int(getattr(code, "value", code))
        except (TypeError, ValueError):
            c = 0
        self._log(c, "other", getattr(self, "_agent_t", self.server.run["clock"]()))

    def do_GET(self):
        self._handle()

    def do_HEAD(self):
        self._handle()

    def log_message(self, fmt, *args):  # silence stderr
        pass

    def list_directory(self, path):
        self.send_error(404, "Not found")
        return None


class SiteServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, port: int, log_path: Path):
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.run = {"label": "-", "arm": "A", "target": "/-", "page_html": "", "first_hit": None,
                    "clock": time.time, "root": ".", "lock": threading.Lock()}
        super().__init__(("127.0.0.1", port), _Handler)

    def start_run(self, label: str, arm: str, target: str, page_html: str, root: str, clock) -> None:
        assert arm in ARMS, arm
        self.run = {"label": label, "arm": arm, "target": target, "page_html": page_html, "first_hit": None,
                    "clock": clock, "root": root, "lock": threading.Lock()}


LOG_KEYS = ("time", "ip", "method", "path", "status", "ua", "run", "port", "epoch", "agent_t", "kind")


def read_log(path: Path) -> list[dict]:
    out = []
    for line in Path(path).read_text().splitlines():
        parts = line.split("\t")
        if len(parts) != len(LOG_KEYS):
            continue
        d = dict(zip(LOG_KEYS, parts))
        d["status"] = int(d["status"])
        d["epoch"] = float(d["epoch"])
        d["agent_t"] = float(d["agent_t"])
        out.append(d)
    return out
