"""Local viewer for the image-generation experiments and recorded traces.

The server binds to 127.0.0.1 unless told otherwise, serves the tour, the trace viewer and a few
JSON endpoints, and keeps no state between requests. Traces are validated when the server
starts; a malformed trace stops it with the reason.
"""
from __future__ import annotations

import argparse
import json
import re
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from mind_the_cache.cache.schedule import group_size_table, steps as schedule_steps
from mind_the_cache.demo.trace import class_names, load, summary


def schedule_payload(count: int) -> dict:
    groups = group_size_table()["256 resolution"].get(f"{count} steps")
    if groups is None:
        raise KeyError(count)
    rows = [dict(past=s.past, added=s.added, queries=s.queries, live=s.live, end=s.end)
            for s in schedule_steps(groups)]
    return dict(steps=count, groups=groups, rows=rows)


def make_handler(traces: dict, page: bytes):
    root = resources.files("mind_the_cache.demo")

    class Handler(BaseHTTPRequestHandler):
        server_version = "mind-the-cache"

        def log_message(self, format, *args):  # keep the terminal quiet
            pass

        def send(self, body: bytes, content_type: str, status=HTTPStatus.OK):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def send_json(self, value, status=HTTPStatus.OK):
            self.send(json.dumps(value).encode(), "application/json", status)

        def do_GET(self):
            url = urlparse(self.path)
            if url.path in ("/", "/index.html"):
                return self.send(page, "text/html; charset=utf-8")
            if url.path == "/traces":
                return self.send(root.joinpath("page.html").read_bytes(), "text/html; charset=utf-8")
            if url.path == "/api/variants":
                return self.send_json({"variants": [], "gpu": None})
            match = re.fullmatch(r"/demo_assets/([a-z0-9_-]+)\.(js|css)", url.path)
            if match:
                asset = root.joinpath("demo_assets", url.path.rsplit("/", 1)[-1])
                if asset.is_file():
                    mime = "text/javascript" if match[2] == "js" else "text/css"
                    return self.send(asset.read_bytes(), mime + "; charset=utf-8")
            if url.path == "/api/traces":
                return self.send_json([dict(name=name, class_name=t["class_name"], gpu=t["gpu"], steps=t["steps"],
                                            summary=summary(t)) for name, t in traces.items()])
            if url.path.startswith("/api/trace/"):
                name = url.path.removeprefix("/api/trace/")
                if name not in traces:
                    return self.send_json(dict(error="unknown trace"), HTTPStatus.NOT_FOUND)
                return self.send_json(dict(traces[name], summary=summary(traces[name])))
            if url.path == "/api/schedule":
                try:
                    count = int(parse_qs(url.query).get("steps", ["20"])[0])
                    return self.send_json(schedule_payload(count))
                except (KeyError, ValueError):
                    return self.send_json(dict(error="no released schedule with that many steps"),
                                          HTTPStatus.BAD_REQUEST)
            if url.path == "/api/classes":
                return self.send_json(class_names())
            return self.send_json(dict(error="not found"), HTTPStatus.NOT_FOUND)

    return Handler


def load_traces(paths) -> dict:
    traces = {}
    for path in paths:
        path = Path(path)
        files = sorted(path.glob("*.json")) if path.is_dir() else [path]
        for file in files:
            if file.stem in traces:
                raise ValueError(f"Two traces are named {file.stem}")
            traces[file.stem] = load(file)
    return traces


def build_server(host: str, port: int, trace_paths=()) -> ThreadingHTTPServer:
    page = resources.files("mind_the_cache.demo").joinpath("lab.html").read_bytes()
    return ThreadingHTTPServer((host, port), make_handler(load_traces(trace_paths), page))


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("traces", nargs="*", type=Path, help="trace files or folders recorded with 'demo-record'")
    parser.add_argument("--host", default="127.0.0.1", help="interface to bind (default: local only)")
    parser.add_argument("--port", type=int, default=8000)


def run(opt) -> int:
    server = build_server(opt.host, opt.port, opt.traces)
    host, port = server.server_address[:2]
    print(f"Serving on http://{host}:{port}/  (Ctrl-C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0
