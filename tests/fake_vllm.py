"""GPU-free Linux subprocess fixture; never used by the deployed launcher."""

import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time


def run_test_manager(args):
    """Real Uvicorn signal handling around the real manager and fake child."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import uvicorn
    from hpc.profiles import served_model_name
    from hpc.server_manager import Manager, create_app

    profiles = {"stage1": {
        "model": "test/stage1", "revision": "a" * 40,
        "engine": {"tensor_parallel_size": 1},
        "sampling": {"temperature": 0, "top_p": 1, "seed": 42},
        "chat_template_kwargs": {},
    }}

    def command(name, profile, host, port):
        return [sys.executable, __file__, "--host", host, "--port", str(port),
                "--model", served_model_name(name, profile),
                "--worker-pid-file", str(args.worker_pid_file)]

    manager = Manager(profiles, "test-inference-secret", args.host, args.inference_port,
                      args.worker_pid_file.parent / "signal-child-logs", load_timeout=5,
                      stop_timeout=0.15, kill_timeout=1, command_builder=command)
    uvicorn.run(create_app(manager, "test-management-secret"), host=args.host,
                port=args.port, workers=1, access_log=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manager", action="store_true")
    parser.add_argument("--inference-port", type=int)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--worker-pid-file", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int)
    parser.add_argument("--model")
    parser.add_argument("--behavior", default="good")
    args = parser.parse_args()
    if args.manager:
        run_test_manager(args)
        return
    if args.worker:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        args.worker_pid_file.write_text(str(os.getpid()))
        while True:
            signal.pause()
    subprocess.Popen([sys.executable, __file__, "--worker", "--worker-pid-file", str(args.worker_pid_file)])
    deadline = time.monotonic() + 5
    while not args.worker_pid_file.exists():
        if time.monotonic() > deadline:
            raise RuntimeError("Fake worker did not start")
        time.sleep(0.01)
    if args.behavior == "orphan":
        return 7
    started = time.monotonic()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def respond(self, status, value):
            body = json.dumps(value).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/crash":
                self.respond(200, {})
                threading.Timer(0.05, lambda: os._exit(7)).start()
                return
            if self.path == "/health":
                status = 503 if args.behavior == "slow" and time.monotonic() - started < 0.8 else 200
                self.respond(status, {})
                return
            if self.headers.get("Authorization") != "Bearer " + os.environ["VLLM_API_KEY"]:
                self.respond(401, {})
                return
            model = "unexpected-model" if args.behavior == "wrong-model" else args.model
            self.respond(200, {"data": [{"id": model}]})

        def do_POST(self):
            if self.headers.get("Authorization") != "Bearer " + os.environ["VLLM_API_KEY"]:
                self.respond(401, {})
                return
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.respond(200, {"model": payload["model"], "choices": [{"message": {"content": "OK"}}]})

    HTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    raise SystemExit(main())
