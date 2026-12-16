"""WorkBuddy-friendly local CLI for AI Voice Dubbing (zero external dependencies).

Talks to the warm local daemon (127.0.0.1:17865, auto-started on demand) so GPU weights
stay resident across consecutive commands and auto-unload after idle timeout.

Commands:
  check                     Inspect local GPU, installed engines, NAS status & voice count
  sync [--project P]        Incrementally sync latest models from NAS
  voices [--project P]      List all local projects, roles, aliases & emotion refs
  diff --plan <file.json>   Compare table records against local manifest & disk files
  synth --plan <file.json>  Batch synthesize full lines using local GPU (GPT-SoVITS)
  rvc --plan <file.json>    Batch convert voice timbre using local GPU (Applio RVC)
  unload                    Immediately free local GPU VRAM
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ENGINE_DIR = Path(__file__).resolve().parent
BASE_DIR = Path(os.environ.get("AI_VOICE_BASE") or ENGINE_DIR.parent)
DAEMON_PORT = int(os.environ.get("AI_VOICE_DAEMON_PORT") or "17865")
DAEMON_URL = f"http://127.0.0.1:{DAEMON_PORT}"


def _no_win() -> dict[str, Any]:
    if os.name != "nt":
        return {}
    si = subprocess.STARTUPINFO()
    si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    si.wShowWindow = subprocess.SW_HIDE
    return {
        "startupinfo": si,
        "creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)
        | getattr(subprocess, "DETACHED_PROCESS", 0),
    }


def _http(path: str, payload: dict[str, Any] | None = None, timeout: float = 1800.0) -> dict[str, Any]:
    url = DAEMON_URL + path
    if payload is None:
        req = urllib.request.Request(url, method="GET")
    else:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json; charset=utf-8"},
            method="POST",
        )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        try:
            return json.loads(body)
        except Exception:
            return {"ok": False, "error": f"HTTP {exc.code}: {body}"}


def ensure_daemon() -> None:
    try:
        _http("/health", timeout=1.5)
        return
    except Exception:
        pass

    env = os.environ.copy()
    env["AI_VOICE_BASE"] = str(BASE_DIR)
    env["PYTHONUTF8"] = "1"
    log_dir = BASE_DIR / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_f = open(log_dir / "local_daemon.log", "a", encoding="utf-8", errors="replace")
    subprocess.Popen(
        [sys.executable, "-u", str(ENGINE_DIR / "local_daemon.py"), "--port", str(DAEMON_PORT)],
        cwd=str(ENGINE_DIR),
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=log_f,
        stderr=log_f,
        **_no_win(),
    )
    deadline = time.time() + 15.0
    while time.time() < deadline:
        time.sleep(0.25)
        try:
            _http("/health", timeout=1.5)
            return
        except Exception:
            continue
    raise RuntimeError("本地配音守护进程启动超时，请查看 logs/local_daemon.log")


def load_plan_file(path: str) -> dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"找不到任务 JSON 文件: {path}")
    return json.loads(p.read_text(encoding="utf-8-sig"))


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    parser = argparse.ArgumentParser(description="Local GPU AI Voice Dubbing CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("check", help="Check local GPU, engines, NAS and voice count")

    p_sync = sub.add_parser("sync", help="Incremental sync models from NAS")
    p_sync.add_argument("--project", default=None)
    p_sync.add_argument("--force", action="store_true")

    p_voices = sub.add_parser("voices", help="List local voice models and emotion refs")
    p_voices.add_argument("--project", default=None)

    p_diff = sub.add_parser("diff", help="Diff records JSON against local manifest")
    p_diff.add_argument("--plan", required=True, help="JSON file with records, output_dir, naming_template")

    p_synth = sub.add_parser("synth", help="Batch synthesize lines on local GPU")
    p_synth.add_argument("--plan", required=True, help="JSON file with tasks/records, output_dir, naming_template")

    p_rvc = sub.add_parser("rvc", help="Batch RVC convert audio files on local GPU")
    p_rvc.add_argument("--plan", required=True, help="JSON file with tasks, output_dir")

    sub.add_parser("unload", help="Unload GPU VRAM")
    sub.add_parser("stop", help="Stop local daemon")

    args = parser.parse_args()
    try:
        ensure_daemon()
        if args.cmd == "check":
            res = _http("/check", timeout=30.0)
        elif args.cmd == "sync":
            res = _http("/sync", {"project": args.project, "force": args.force}, timeout=600.0)
        elif args.cmd == "voices":
            res = _http("/voices", {"project": args.project}, timeout=30.0)
        elif args.cmd == "diff":
            res = _http("/diff", load_plan_file(args.plan), timeout=60.0)
        elif args.cmd == "synth":
            res = _http("/synth", load_plan_file(args.plan), timeout=3600.0)
        elif args.cmd == "rvc":
            res = _http("/rvc", load_plan_file(args.plan), timeout=3600.0)
        elif args.cmd == "unload":
            res = _http("/unload", {}, timeout=30.0)
        elif args.cmd == "stop":
            res = _http("/shutdown", {}, timeout=15.0)
        else:
            res = {"ok": False, "error": f"Unknown command: {args.cmd}"}
        print(json.dumps(res, ensure_ascii=False, indent=2))
        if not res.get("ok", True):
            sys.exit(1)
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False, indent=2))
        sys.exit(1)


if __name__ == "__main__":
    main()
