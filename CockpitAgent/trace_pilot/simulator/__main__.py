"""Start the offline cockpit dashboard and its optional local Qwen3 backend."""

import argparse
from contextlib import contextmanager
import gzip
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
import re
from pathlib import Path
import subprocess
import traceback
from threading import Thread
from urllib.parse import parse_qs, urlsplit
from urllib.request import ProxyHandler, Request, build_opener

from .catalog import ToolError
from .city import City
from .prefix import POLICIES, compare
from .profiles import functions
from .replay import BUILTINS, read_cases, replay
from .scenarios import SCENARIOS
from .service import Lab


HOST = "127.0.0.1"
SERVICE = "cockpit-simulator-v2"
urlopen = build_opener(ProxyHandler({})).open
UI = Path(__file__).with_name("ui")
PILOT = UI.parents[1]
DEFAULT_LLAMA = Path.home() / "Desktop/car-bench-main/external/minicpm-v4.7/b11719/llama-server.exe"
STATIC = {"/": (UI / "index.html", "text/html; charset=utf-8"),
          "/app.js": (UI / "app.js", "text/javascript; charset=utf-8"),
          "/media.js": (UI / "media.js", "text/javascript; charset=utf-8"),
          "/testing.js": (UI / "testing.js", "text/javascript; charset=utf-8"),
          "/map.js": (UI / "map.js", "text/javascript; charset=utf-8"),
          "/icons.js": (UI / "icons.js", "text/javascript; charset=utf-8"),
          "/styles.css": (UI / "styles.css", "text/css; charset=utf-8"),
          "/vehicle.png": (PILOT / "cockpit_ui/vehicle.png", "image/png")}


def encode_json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")


def valid_json(value, depth=0):
    if depth > 48:
        return False
    if isinstance(value, dict):
        return all(valid_json(k, depth+1) and valid_json(v, depth+1) for k, v in value.items())
    if isinstance(value, list):
        return all(valid_json(v, depth+1) for v in value)
    if isinstance(value, str):
        value.encode("utf-8")
    if isinstance(value, float):
        return math.isfinite(value)
    return True


class Server(ThreadingHTTPServer):
    request_queue_size = 128
    allow_reuse_address = os.name != "nt"

    def __init__(self, address, lab):
        self.lab = lab
        self.map_bytes = encode_json(lab.map)
        self.map_gzip = gzip.compress(self.map_bytes, compresslevel=4)
        super().__init__(address, Handler)


class Handler(BaseHTTPRequestHandler):
    timeout = 20

    def handle(self):
        try:
            super().handle()
        except (ConnectionError, TimeoutError):
            self.close_connection = True

    def send_bytes(self, payload, content_type, status=200, compressed=False):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        if compressed:
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Vary", "Accept-Encoding")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if self.command == "HEAD":
            return
        try:
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def send_json(self, value, status=200):
        payload = encode_json(value)
        compressed = len(payload) > 16384 and "gzip" in self.headers.get("Accept-Encoding", "")
        self.send_bytes(gzip.compress(payload, compresslevel=3) if compressed else payload,
                        "application/json; charset=utf-8", status, compressed)

    def do_GET(self):
        self.dispatch(self.read_resource)

    do_HEAD = do_GET

    def read_resource(self, path):
        if path == "/api/health":
            self.send_json({"status": "ready", "service": SERVICE, "pid": os.getpid(),
                            "managed": getattr(self.server, "managed", False),
                            "model_available": bool(self.server.lab.model_port), "media_available": True})
        elif path == "/api/places":
            query = parse_qs(urlsplit(self.path).query)
            try:
                offset = int(query.get("offset", ["0"])[0])
                limit = int(query.get("limit", ["100"])[0])
                if offset < 0 or not 1 <= limit <= 5000:
                    raise ValueError
            except ValueError as exc:
                raise ToolError("invalid_page", "offset 不能为负数，limit 需要 1 至 5000。") from exc
            category = query.get("category", ["all"])[0]
            city = self.server.lab.city
            keys = [k for k, p in city.places.items() if category == "all" or p["category"] == category]
            self.send_json({"total": len(keys), "offset": offset,
                            "places": [city.places[k] for k in keys[offset:offset+limit]]})
        elif path == "/api/bootstrap":
            self.send_json(self.server.lab.bootstrap())
        elif path == "/api/tools":
            profile = parse_qs(urlsplit(self.path).query).get("profile", ["beijing"])[0]
            self.send_json(functions(profile))
        elif path == "/api/map":
            compressed = "gzip" in self.headers.get("Accept-Encoding", "")
            self.send_bytes(self.server.map_gzip if compressed else self.server.map_bytes,
                            "application/json; charset=utf-8", compressed=compressed)
        elif tile := re.fullmatch(r"/api/map/([012])/(\d{1,5})/(\d{1,5})", path):
            compressed = "gzip" in self.headers.get("Accept-Encoding", "")
            data = self.server.lab.city.tile(*map(int, tile.groups()))
            self.send_bytes(data if compressed else gzip.decompress(data),
                            "application/json; charset=utf-8", compressed=compressed)
        elif path in STATIC and STATIC[path][0].is_file():
            file, kind = STATIC[path]
            self.send_bytes(file.read_bytes(), kind)
        else:
            self.send_json({"error": "not_found"}, 404)

    def do_POST(self):
        self.dispatch(self.write_resource)

    def write_resource(self, path):
        limit = 16 * 1024 * 1024 if path == "/api/replay" else 262144
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length > limit:
                self.send_json({"error": "too_large", "message": "请求过大，请拆分数据集或使用命令行。"}, 413)
                return
            if length < 1:
                raise ValueError
            body = json.loads(self.rfile.read(length))
            if not (isinstance(body, dict) or path == "/api/replay" and isinstance(body, list)) or not valid_json(body):
                raise ValueError
        except (UnicodeError, ValueError, RecursionError):
            self.send_json({"error": "invalid_json", "message": "请求需要有效的 JSON 对象。"}, 400)
            return
        self.send_json(self.server.lab.handle(path, body))

    def dispatch(self, operation):
        try:
            host = self.headers.get("Host", "")
            if host and host.split(":")[0] not in (HOST, "localhost"):
                self.send_json({"error": "invalid_host"}, 403)
                return
            origin = self.headers.get("Origin")
            if self.command == "POST" and origin and origin != f"http://{host}":
                self.send_json({"error": "invalid_origin"}, 403)
                return
            operation(urlsplit(self.path).path)
        except ToolError as error:
            status = {"not_found": 404, "unknown_session": 410, "replay_busy": 409,
                      "profile_unavailable": 503}.get(error.code, 422)
            self.send_json({"error": error.code, "message": str(error)}, status)
        except (ConnectionError, TimeoutError):
            self.close_connection = True
        except Exception:
            self.log_error("Simulator request failed: %s", traceback.format_exc())
            self.send_json({"error": "request_failed", "message": "仿真请求失败，请检查服务端日志。"}, 500)

    def log_request(self, code="-", size="-"):
        if self.path != "/api/health":
            super().log_request(code, size)


@contextmanager
def model_backend(args):
    if not args.with_model:
        yield args.model_port
        return
    from trace_pilot.cockpit_ui.server import available_port, wait_for_model
    from trace_pilot.engine import DEFAULT_MODEL

    executable = args.llama_server.resolve()
    if not executable.is_file():
        raise SystemExit(f"找不到 llama-server：{executable}")
    port = available_port()
    runtime = PILOT / "runtime" / f"simulator-model-{port}"
    slots = runtime / "slots"
    slots.mkdir(parents=True, exist_ok=True)
    command = [str(executable), "-m", str(DEFAULT_MODEL), "-ngl", str(args.gpu_layers), "-c", "1024",
               "-np", "1", "-b", "128", "-ub", "128", "--cache-ram", "0", "--no-context-shift", "--no-ui", "--slots",
               "--slot-save-path", str(slots), "--host", HOST, "--port", str(port), "-lv", "3"]
    logfile = runtime / "llama.log"
    with logfile.open("wb") as log:
        process = subprocess.Popen(command, cwd=executable.parent, stdout=log, stderr=subprocess.STDOUT,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        wait_for_model(process, port, logfile)
        yield port
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def smoke(server):
    worker = Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        address = f"http://{HOST}:{server.server_port}"
        with urlopen(f"{address}/api/health", timeout=5) as response:
            assert json.load(response)["status"] == "ready"
        with urlopen(f"{address}/api/bootstrap", timeout=5) as response:
            assert json.load(response)["benchmark_tool_count"] == 58
        with urlopen(f"{address}/", timeout=5) as response:
            assert b'id="map"' in response.read()
        with urlopen(Request(f"{address}/api/session", data=b'{"scenario":"meeting"}',
                             headers={"Content-Type": "application/json"}), timeout=5) as response:
            session = json.load(response)
            assert session["state"]["soc"] == 28 and session["preview"]["routes"]
        print("HTTP health, dashboard, catalog and session smoke passed", flush=True)
    finally:
        server.shutdown()
        worker.join()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18767)
    parser.add_argument("--managed", action="store_true", help="Allow the local launcher to request a clean shutdown")
    model_args = parser.add_mutually_exclusive_group()
    model_args.add_argument("--model-port", type=int, help="Port of an existing local single-slot llama-server")
    model_args.add_argument("--with-model", action="store_true", help="Launch a local model backend with Qwen3-1.7B")
    parser.add_argument("--llama-server", type=Path, default=DEFAULT_LLAMA)
    parser.add_argument("--gpu-layers", type=int, default=99)
    parser.add_argument("--compare", choices=SCENARIOS)
    parser.add_argument("--replay", metavar="DATASET", help="tools, media, zh500, dialogues or a JSON/JSONL file")
    parser.add_argument("--policy", choices=tuple(POLICIES)[1:], default="both")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    try:
        if args.replay:
            payload = ({"dataset": args.replay} if args.replay in ("tools", *BUILTINS)
                       else read_cases(Path(args.replay)))
            result = replay(City.load(), payload)
            if args.out:
                args.out.parent.mkdir(exist_ok=True, parents=True)
                args.out.write_bytes(encode_json(result) + b"\n")
            print(json.dumps({k: v for k, v in result.items() if k not in ("cases", "tools")}, ensure_ascii=False))
            if not result["ok"]:
                for case in (case for case in result["cases"] if not case["ok"]):
                    print(case["id"], case.get("message") or [t["errors"] for t in case["turns"] if t["errors"]])
                raise SystemExit(1)
            return
        with model_backend(args) as model_port:
            if args.compare:
                result = compare(City.load(), args.compare, args.policy, model_port=model_port)
                if args.out:
                    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                summary = {key: value for key, value in result.items() if key not in ("baseline_requests", "candidate_requests", "scenarios")}
                print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
                return
            with Server((HOST, 0 if args.smoke else args.port), Lab(model_port)) as server:
                server.managed = args.managed
                if args.smoke:
                    smoke(server)
                    return
                print(f"座舱仿真 http://{HOST}:{server.server_port}/", flush=True)
                if args.managed:
                    stop = PILOT / "runtime" / "simulator-dashboard" / f"stop-{os.getpid()}"
                    server.timeout = 0.5
                    while not stop.exists():
                        server.handle_request()
                    stop.unlink(missing_ok=True)
                else:
                    server.serve_forever()
    except KeyboardInterrupt:
        pass
    except (ToolError, OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
