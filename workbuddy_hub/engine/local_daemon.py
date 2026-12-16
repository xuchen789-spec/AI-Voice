"""Local-only lightweight HTTP daemon (127.0.0.1:17865) keeping DubbingEngine warm in VRAM.

Auto-started on demand by voice_cli.py so repeated WorkBuddy CLI calls reuse loaded GPU
weights (1-2s per line) and auto-unload VRAM after 5 minutes of inactivity.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ENGINE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ENGINE_DIR))

from dubbing_engine import DubbingEngine


def make_handler(engine: DubbingEngine):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def _send(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            n = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(n) if n > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            try:
                if self.path == "/health":
                    self._send(200, {"ok": True, "pid": os.getpid()})
                elif self.path == "/check":
                    self._send(200, engine.check_environment())
                elif self.path.startswith("/voices"):
                    self._send(200, engine.list_local_voices())
                else:
                    self._send(404, {"ok": False, "error": "Not found"})
            except Exception as exc:
                traceback.print_exc(file=sys.stderr)
                self._send(500, {"ok": False, "error": str(exc)})

        def do_POST(self) -> None:
            try:
                data = self._read_json()
                if self.path == "/sync":
                    res = engine.sync_voice_models(
                        project=data.get("project"),
                        force=bool(data.get("force", False)),
                    )
                    self._send(200, res)
                elif self.path == "/voices":
                    res = engine.list_local_voices(project=data.get("project"))
                    self._send(200, res)
                elif self.path == "/diff":
                    res = engine.diff_dubbing_plan(
                        records=data.get("records") or [],
                        output_dir=data["output_dir"],
                        naming_template=data.get("naming_template"),
                        project=data.get("project"),
                    )
                    self._send(200, res)
                elif self.path == "/synth":
                    res = engine.batch_synthesize(
                        tasks=data.get("tasks") or data.get("records") or [],
                        output_dir=data["output_dir"],
                        naming_template=data.get("naming_template"),
                        project=data.get("project"),
                        skip_unchanged=bool(data.get("skip_unchanged", True)),
                        rerun_model_updated=bool(data.get("rerun_model_updated", False)),
                    )
                    self._send(200, res)
                elif self.path == "/rvc":
                    res = engine.batch_rvc_convert(
                        tasks=data.get("tasks") or [],
                        output_dir=data["output_dir"],
                        project=data.get("project"),
                    )
                    self._send(200, res)
                elif self.path == "/unload":
                    res = engine.unload_vram()
                    self._send(200, res)
                elif self.path == "/shutdown":
                    engine.unload_vram()
                    self._send(200, {"ok": True, "message": "daemon stopped"})
                    threading.Thread(target=self.server.shutdown, daemon=True).start()
                else:
                    self._send(404, {"ok": False, "error": "Not found"})
            except Exception as exc:
                traceback.print_exc(file=sys.stderr)
                self._send(500, {"ok": False, "error": str(exc)})

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=17865)
    args = parser.parse_args()

    engine = DubbingEngine()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(engine))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        engine.unload_vram()
        server.server_close()


if __name__ == "__main__":
    main()
