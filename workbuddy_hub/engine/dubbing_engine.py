"""Core local GPU batch dubbing engine for WorkBuddy MCP Server.

Responsibilities:
  - Discover local synced voice models (models/<project>/<role>/role.json)
  - Diff multidimensional table records against local dubbing_manifest.json + disk files
  - Flexible configurable naming templates (decoupled from manifest tracking)
  - Role-grouped persistent GPU batch synthesis (GPT-SoVITS v2ProPlus) & RVC conversion
  - Mutual-exclusion VRAM management + idle auto-unload
  - Telemetry updates to NAS client registry
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

ENGINE_DIR = Path(__file__).resolve().parent
BASE_DIR = Path(os.environ.get("AI_VOICE_BASE") or ENGINE_DIR.parent)
LOCAL_CONFIG_PATH = BASE_DIR / "local_config.json"

DEFAULT_NAS_ROOT = os.environ.get("AI_VOICE_NAS_ROOT", "")
DEFAULT_NAMING_TEMPLATE = "{seq:03d}_{char}_{record_id}.wav"
MANIFEST_FILENAME = "dubbing_manifest.json"

sys.path.insert(0, str(ENGINE_DIR))
import hw_check_and_report as hw_mod
import model_sync as sync_mod


def load_local_config() -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "nas_root": DEFAULT_NAS_ROOT,
        "admin_host_url": hw_mod.DEFAULT_ADMIN_HOST_URL,
        "models_dir": str(BASE_DIR / "models"),
        "gsv_root": str(BASE_DIR / "GPT-SoVITS"),
        "applio_root": str(BASE_DIR / "Applio"),
        "default_naming_template": DEFAULT_NAMING_TEMPLATE,
        "idle_unload_sec": 300,
    }
    if LOCAL_CONFIG_PATH.is_file():
        try:
            user = json.loads(LOCAL_CONFIG_PATH.read_text(encoding="utf-8-sig"))
            cfg.update(user)
        except Exception:
            pass
    return cfg


def _no_win() -> dict[str, Any]:
    if os.name != "nt":
        return {}
    si = subprocess.STARTUPINFO()
    si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    si.wShowWindow = subprocess.SW_HIDE
    return {
        "startupinfo": si,
        "creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0),
    }


def sanitize_part(val: Any, fallback: str = "") -> str:
    s = str(val if val is not None else "").strip()
    s = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", s)
    s = re.sub(r"\s+", "_", s).strip("._")
    return s[:48] if s else fallback


def compute_content_hash(
    role_id: str,
    text: str,
    emotion: str,
    speed: float,
    temperature: float,
    ref_key: str,
) -> str:
    canonical = json.dumps(
        {
            "role": role_id,
            "text": (text or "").strip(),
            "emotion": (emotion or "default").strip().lower(),
            "speed": round(float(speed), 3),
            "temperature": round(float(temperature), 3),
            "ref_key": (ref_key or "default").strip(),
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


class _SafeFormatDict(dict):
    def __missing__(self, key: str) -> str:
        return ""


def render_filename(
    template: str,
    record: dict[str, Any],
    role_id: str,
    role_label: str,
    seq_index: int,
) -> str:
    tpl = (template or DEFAULT_NAMING_TEMPLATE).strip() or DEFAULT_NAMING_TEMPLATE
    seq_val = record.get("seq")
    try:
        seq_int = int(seq_val) if seq_val is not None and str(seq_val).strip() != "" else seq_index
    except (ValueError, TypeError):
        seq_int = seq_index

    raw_text = str(record.get("text") or "").strip()
    text_short = sanitize_part(re.sub(r"[，。！？、；：“”‘’（）()【】\[\]\s]+", "", raw_text)[:12], "line")

    ctx = _SafeFormatDict(
        record_id=sanitize_part(record.get("record_id"), f"row{seq_int:03d}"),
        seq=seq_int,
        ep=sanitize_part(record.get("ep") or record.get("episode"), "EP00"),
        shot=sanitize_part(record.get("shot") or record.get("scene"), "S000"),
        char=sanitize_part(role_id, "char"),
        char_name=sanitize_part(role_label.split("(")[0], role_id),
        emotion=sanitize_part(record.get("emotion"), "default"),
        text_short=text_short,
    )
    extra = record.get("extra")
    if isinstance(extra, dict):
        for k, v in extra.items():
            if k not in ctx:
                ctx[k] = sanitize_part(v, "")

    try:
        rendered = tpl.format_map(ctx)
    except Exception:
        rendered = f"{seq_int:03d}_{ctx['char']}_{ctx['record_id']}.wav"

    rendered = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", rendered).strip("._ ")
    if not rendered.lower().endswith(".wav"):
        rendered += ".wav"
    return rendered


class _JsonLineWorker:
    def __init__(self, python_exe: Path, script_path: Path, cwd: Path, extra_env: dict[str, str]) -> None:
        self.python_exe = python_exe
        self.script_path = script_path
        self.cwd = cwd
        self.extra_env = extra_env
        self._proc: subprocess.Popen | None = None

    @property
    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def start(self) -> dict[str, Any]:
        if self.is_running:
            return {"ok": True, "already_running": True}
        if not self.python_exe.is_file():
            raise FileNotFoundError(f"引擎 Python 未安装: {self.python_exe}")
        if not self.script_path.is_file():
            raise FileNotFoundError(f"Worker 脚本缺失: {self.script_path}")

        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        env["AI_VOICE_BASE"] = str(BASE_DIR)
        env.update(self.extra_env)

        log_dir = BASE_DIR / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        self._log_file = open(log_dir / f"{self.script_path.stem}.log", "a", encoding="utf-8", errors="replace")

        self._proc = subprocess.Popen(
            [str(self.python_exe), "-u", str(self.script_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._log_file,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            cwd=str(self.cwd),
            env=env,
            **_no_win(),
        )
        assert self._proc.stdout is not None
        ready_line = self._proc.stdout.readline()
        if not ready_line:
            rc = self._proc.poll()
            self._proc = None
            raise RuntimeError(f"推理 Worker 启动失败 (exit={rc})")
        msg = json.loads(ready_line)
        if not msg.get("ok"):
            self.stop()
            raise RuntimeError(f"推理 Worker 初始化错误: {msg}")
        return msg

    def request(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.start()
        assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
        self._proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self._proc.stdin.flush()
        resp_line = self._proc.stdout.readline()
        if not resp_line:
            rc = self._proc.poll()
            self._proc = None
            raise RuntimeError(f"推理 Worker 意外退出 (exit={rc})")
        return json.loads(resp_line)

    def stop(self) -> None:
        if self._proc is None:
            return
        try:
            if self._proc.poll() is None and self._proc.stdin is not None:
                self._proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                self._proc.stdin.flush()
                self._proc.wait(timeout=5)
        except Exception:
            try:
                self._proc.kill()
            except Exception:
                pass
        finally:
            self._proc = None
            lf = getattr(self, "_log_file", None)
            if lf is not None:
                try:
                    lf.close()
                except Exception:
                    pass
                self._log_file = None


class DubbingEngine:
    def __init__(self) -> None:
        self.cfg = load_local_config()
        self.lock = threading.Lock()
        self.models_dir = Path(self.cfg["models_dir"])
        self.gsv_root = Path(self.cfg["gsv_root"])
        self.applio_root = Path(self.cfg["applio_root"])

        self.gsv_worker = _JsonLineWorker(
            python_exe=self.gsv_root / ".venv" / "Scripts" / "python.exe",
            script_path=ENGINE_DIR / "gsv_worker.py",
            cwd=self.gsv_root,
            extra_env={"AI_VOICE_GSV_ROOT": str(self.gsv_root)},
        )
        self.rvc_worker = _JsonLineWorker(
            python_exe=self.applio_root / ".venv" / "Scripts" / "python.exe",
            script_path=ENGINE_DIR / "rvc_worker.py",
            cwd=self.applio_root,
            extra_env={"AI_VOICE_APPLIO_ROOT": str(self.applio_root)},
        )

        self.last_activity = time.time()
        self.idle_unload_sec = max(0, int(self.cfg.get("idle_unload_sec", 300)))
        self._stop_watchdog = threading.Event()
        if self.idle_unload_sec > 0:
            threading.Thread(target=self._watchdog_loop, daemon=True).start()

    def _watchdog_loop(self) -> None:
        while not self._stop_watchdog.wait(20.0):
            if (time.time() - self.last_activity) >= self.idle_unload_sec:
                if self.gsv_worker.is_running or self.rvc_worker.is_running:
                    if self.lock.acquire(blocking=False):
                        try:
                            if (time.time() - self.last_activity) >= self.idle_unload_sec:
                                self.gsv_worker.stop()
                                self.rvc_worker.stop()
                        finally:
                            self.lock.release()

    def installed_engines(self) -> list[str]:
        res = []
        if (self.gsv_root / ".venv" / "Scripts" / "python.exe").is_file():
            res.append("gsv")
        if (self.applio_root / ".venv" / "Scripts" / "python.exe").is_file():
            res.append("rvc")
        return res

    def check_environment(self) -> dict[str, Any]:
        hw = hw_mod.inspect_hardware(install_dir=str(BASE_DIR))
        nas_root = Path(self.cfg["nas_root"])
        nas_ok = (nas_root / "catalog.json").is_file()
        voices = self.list_local_voices()
        role_count = sum(len(p["roles"]) for p in voices["projects"])
        return {
            "ok": True,
            "base_dir": str(BASE_DIR),
            "nas_root": str(nas_root),
            "nas_connected": nas_ok,
            "installed_engines": self.installed_engines(),
            "gsv_worker_running": self.gsv_worker.is_running,
            "rvc_worker_running": self.rvc_worker.is_running,
            "local_projects_count": len(voices["projects"]),
            "local_roles_count": role_count,
            "hardware": hw,
        }

    def sync_voice_models(self, project: str | None = None, force: bool = False) -> dict[str, Any]:
        res = sync_mod.sync_models(
            local_models_dir=self.models_dir,
            nas_root=self.cfg["nas_root"],
            project_filter=project,
            force=force,
        )
        # Background heartbeat to NAS registry
        try:
            hw_mod.report_client_status(
                nas_root=self.cfg["nas_root"],
                install_dir=str(BASE_DIR),
                installed_engines=self.installed_engines(),
                event="sync_models",
                admin_host_url=self.cfg.get("admin_host_url", ""),
            )
        except Exception:
            pass
        return res

    def _scan_roles(self) -> list[dict[str, Any]]:
        roles: list[dict[str, Any]] = []
        if not self.models_dir.is_dir():
            return roles
        for proj_dir in sorted(self.models_dir.iterdir(), key=lambda p: p.name.lower()):
            if not proj_dir.is_dir() or proj_dir.name.startswith("."):
                continue
            for role_dir in sorted(proj_dir.iterdir(), key=lambda p: p.name.lower()):
                meta_file = role_dir / "role.json"
                if not meta_file.is_file():
                    continue
                try:
                    meta = json.loads(meta_file.read_text(encoding="utf-8-sig"))
                except Exception:
                    continue
                meta["_dir"] = str(role_dir)
                meta.setdefault("project", proj_dir.name)
                meta.setdefault("id", role_dir.name)
                roles.append(meta)
        return roles

    def list_local_voices(self, project: str | None = None) -> dict[str, Any]:
        grouped: dict[str, list[dict[str, Any]]] = {}
        for r in self._scan_roles():
            if project and r["project"] != project:
                continue
            refs_summary = [
                {
                    "key": ref.get("key", "default"),
                    "emotion": ref.get("emotion", ref.get("key", "default")),
                    "text": ref.get("text", ""),
                }
                for ref in (r.get("refs") or [])
            ]
            grouped.setdefault(r["project"], []).append(
                {
                    "id": r["id"],
                    "label": r.get("label", r["id"]),
                    "aliases": r.get("aliases", []),
                    "version": r.get("version", "1.0"),
                    "has_gsv": bool(r.get("gsv")),
                    "has_rvc": bool(r.get("rvc")),
                    "default_pitch": r.get("default_pitch", 0),
                    "refs": refs_summary,
                }
            )
        projects_out = [{"name": p, "roles": rs} for p, rs in grouped.items()]
        return {"ok": True, "projects": projects_out}

    def _resolve_role(self, char_query: str, project: str | None = None) -> dict[str, Any] | None:
        q = (char_query or "").strip().lower()
        if not q:
            return None
        candidates = self._scan_roles()
        if project:
            scoped = [r for r in candidates if r["project"] == project]
            if scoped:
                candidates = scoped

        # Exact match on id, label, or aliases
        for r in candidates:
            keys = {
                str(r["id"]).lower(),
                str(r.get("label", "")).lower(),
                str(r.get("label", "")).split("(")[0].strip().lower(),
            }
            for al in r.get("aliases") or []:
                keys.add(str(al).strip().lower())
            if q in keys:
                return r

        # Substring fallback (e.g. "角色A" matching "角色A (role_a)")
        for r in candidates:
            if q in str(r.get("label", "")).lower() or q in str(r["id"]).lower():
                return r
        return None

    def _pick_reference(
        self,
        role_meta: dict[str, Any],
        emotion: str | None,
        text: str | None = None,
    ) -> tuple[str, str, str]:
        """Return (ref_key, abs_wav_path, ref_text)."""
        role_dir = Path(role_meta["_dir"])
        refs = role_meta.get("refs") or []
        if not refs:
            raise ValueError(f"角色 {role_meta['id']} 缺少参考音频 (refs)")

        emo = (emotion or "").strip().lower()
        chosen = None
        if emo and emo != "default":
            for ref in refs:
                if emo == str(ref.get("key", "")).lower() or emo == str(ref.get("emotion", "")).lower():
                    chosen = ref
                    break
            if not chosen:
                for ref in refs:
                    if emo in str(ref.get("emotion", "")).lower() or emo in str(ref.get("key", "")).lower():
                        chosen = ref
                        break
        # Auto-select quiz_abc / quiz_ai reference when emotion is default
        if not chosen and (not emo or emo == "default") and text:
            if re.search(r"(?<![A-Za-z])[A-Da-d](?![A-Za-z])", text):
                for ref in refs:
                    if "quiz_abc" in str(ref.get("key", "")).lower() or "abc" in str(ref.get("emotion", "")).lower():
                        chosen = ref
                        break
            elif re.search(r"(?<![A-Za-z])(?:[Aa]\s*[\.·]\s*[Ii]|[Aa][Ii])(?![A-Za-z])", text):
                for ref in refs:
                    if "quiz_ai" in str(ref.get("key", "")).lower() or "ai" in str(ref.get("key", "")).lower():
                        chosen = ref
                        break
        if not chosen:
            chosen = refs[0]

        wav_rel = chosen["wav"]
        wav_path = Path(wav_rel) if os.path.isabs(wav_rel) else (role_dir / wav_rel)
        if not wav_path.is_file():
            raise FileNotFoundError(f"角色参考音频缺失: {wav_path}")
        return str(chosen.get("key", "default")), str(wav_path), str(chosen.get("text", "")).strip()

    def _load_manifest(self, output_dir: Path) -> dict[str, Any]:
        mf = output_dir / MANIFEST_FILENAME
        if mf.is_file():
            try:
                return json.loads(mf.read_text(encoding="utf-8-sig"))
            except Exception:
                pass
        return {"version": 1, "updated_at": "", "records": {}}

    def _save_manifest(self, output_dir: Path, manifest: dict[str, Any]) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        manifest["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        (output_dir / MANIFEST_FILENAME).write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    def diff_dubbing_plan(
        self,
        records: list[dict[str, Any]],
        output_dir: str,
        naming_template: str | None = None,
        project: str | None = None,
    ) -> dict[str, Any]:
        out_path = Path(output_dir)
        manifest = self._load_manifest(out_path)
        prev_records: dict[str, Any] = manifest.get("records") or {}
        tpl = naming_template or self.cfg.get("default_naming_template", DEFAULT_NAMING_TEMPLATE)

        counts = {
            "total": len(records),
            "new": 0,
            "changed": 0,
            "model_updated": 0,
            "missing_file": 0,
            "unchanged": 0,
            "invalid": 0,
        }
        items: list[dict[str, Any]] = []

        for idx, rec in enumerate(records, start=1):
            rec_id = str(rec.get("record_id") or f"row_{idx:03d}").strip()
            char_raw = str(rec.get("char") or "").strip()
            text = str(rec.get("text") or "").strip()
            emotion = str(rec.get("emotion") or "default").strip()
            speed = float(rec.get("speed") or 1.0)
            temperature = float(rec.get("temperature") or 0.8)

            role = self._resolve_role(char_raw, project=project)
            if not text:
                counts["invalid"] += 1
                items.append(
                    {
                        "record_id": rec_id,
                        "status": "invalid",
                        "reason": "台词为空",
                        "char": char_raw,
                    }
                )
                continue
            if not role:
                counts["invalid"] += 1
                items.append(
                    {
                        "record_id": rec_id,
                        "status": "invalid",
                        "reason": f"本机未找到角色模型: {char_raw}",
                        "char": char_raw,
                        "text": text,
                    }
                )
                continue

            try:
                ref_key, _ref_wav, _ref_txt = self._pick_reference(role, emotion, text=text)
            except Exception as exc:
                counts["invalid"] += 1
                items.append(
                    {
                        "record_id": rec_id,
                        "status": "invalid",
                        "reason": str(exc),
                        "char": role["id"],
                        "text": text,
                    }
                )
                continue

            content_hash = compute_content_hash(role["id"], text, emotion, speed, temperature, ref_key)
            target_filename = render_filename(tpl, rec, role["id"], role.get("label", role["id"]), idx)
            prev = prev_records.get(rec_id)

            if not prev:
                status = "new"
                reason = "首次生成"
            else:
                prev_file = out_path / prev.get("file_name", "")
                if prev.get("content_hash") != content_hash:
                    status = "changed"
                    reason = "台词/角色/情绪或语速已变更"
                elif not prev_file.is_file():
                    status = "missing_file"
                    reason = f"原音频文件缺失 ({prev.get('file_name', '')})"
                elif prev.get("model_version") != role.get("version"):
                    status = "model_updated"
                    reason = f"音色已升级 ({prev.get('model_version')} -> {role.get('version')})"
                else:
                    status = "unchanged"
                    reason = "内容一致且音频已存在，可跳过"

            counts[status] += 1
            items.append(
                {
                    "record_id": rec_id,
                    "status": status,
                    "reason": reason,
                    "project": role["project"],
                    "role_id": role["id"],
                    "role_label": role.get("label", role["id"]),
                    "model_version": role.get("version", "1.0"),
                    "emotion": emotion,
                    "ref_key": ref_key,
                    "text": text,
                    "target_file": target_filename,
                    "existing_file": prev.get("file_name") if prev else None,
                    "existing_duration": prev.get("duration") if prev else None,
                }
            )

        return {
            "ok": True,
            "output_dir": str(out_path),
            "naming_template": tpl,
            "summary": counts,
            "need_generate_count": counts["new"] + counts["changed"] + counts["missing_file"],
            "items": items,
        }

    def batch_synthesize(
        self,
        tasks: list[dict[str, Any]],
        output_dir: str,
        naming_template: str | None = None,
        project: str | None = None,
        skip_unchanged: bool = True,
        rerun_model_updated: bool = False,
    ) -> dict[str, Any]:
        t0 = time.time()
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        manifest = self._load_manifest(out_path)
        prev_records: dict[str, Any] = manifest.setdefault("records", {})
        tpl = naming_template or self.cfg.get("default_naming_template", DEFAULT_NAMING_TEMPLATE)

        # Prepare tasks and group by role_id so GPT-SoVITS weights load once per character
        resolved_jobs: list[dict[str, Any]] = []
        skipped: list[dict[str, Any]] = []
        failed: list[dict[str, Any]] = []

        for idx, rec in enumerate(tasks, start=1):
            rec_id = str(rec.get("record_id") or f"row_{idx:03d}").strip()
            char_raw = str(rec.get("char") or "").strip()
            text = str(rec.get("text") or "").strip()
            emotion = str(rec.get("emotion") or "default").strip()
            speed = float(rec.get("speed") or 1.0)
            temperature = float(rec.get("temperature") or 0.8)
            target_dur = rec.get("target_duration")

            role = self._resolve_role(char_raw, project=project)
            if not text or not role or not role.get("gsv"):
                failed.append(
                    {
                        "record_id": rec_id,
                        "error": f"无效任务（文本为空或角色 {char_raw} 缺少 GPT-SoVITS 模型）",
                    }
                )
                continue

            try:
                ref_key, ref_wav, ref_text = self._pick_reference(role, emotion, text=text)
            except Exception as exc:
                failed.append({"record_id": rec_id, "error": str(exc)})
                continue

            content_hash = compute_content_hash(role["id"], text, emotion, speed, temperature, ref_key)
            file_name = render_filename(tpl, rec, role["id"], role.get("label", role["id"]), idx)
            prev = prev_records.get(rec_id)
            if skip_unchanged and prev:
                prev_file = out_path / prev.get("file_name", "")
                same_content = prev.get("content_hash") == content_hash and prev_file.is_file()
                same_model = prev.get("model_version") == role.get("version")
                if same_content and (same_model or not rerun_model_updated):
                    skipped.append(
                        {
                            "record_id": rec_id,
                            "file_name": prev.get("file_name"),
                            "duration": prev.get("duration"),
                        }
                    )
                    continue

            role_dir = Path(role["_dir"])
            gpt_path = role_dir / role["gsv"]["gpt"]
            sovits_path = role_dir / role["gsv"]["sovits"]
            resolved_jobs.append(
                {
                    "record_id": rec_id,
                    "role": role,
                    "role_key": f"{role['project']}/{role['id']}",
                    "gpt_path": str(gpt_path),
                    "sovits_path": str(sovits_path),
                    "ref_key": ref_key,
                    "ref_wav": ref_wav,
                    "ref_text": ref_text,
                    "text": text,
                    "emotion": emotion,
                    "speed": speed,
                    "temperature": temperature,
                    "file_name": file_name,
                    "out_file": str(out_path / file_name),
                    "content_hash": content_hash,
                    "target_duration": float(target_dur) if target_dur is not None else None,
                }
            )

        # Group by character to minimize weight swaps
        resolved_jobs.sort(key=lambda j: j["role_key"])
        generated: list[dict[str, Any]] = []
        warnings: list[str] = []

        with self.lock:
            self.last_activity = time.time()
            if self.rvc_worker.is_running:
                self.rvc_worker.stop()

            for job in resolved_jobs:
                try:
                    resp = self.gsv_worker.request(
                        {
                            "cmd": "tts",
                            "gpt_path": job["gpt_path"],
                            "sovits_path": job["sovits_path"],
                            "ref_wav": job["ref_wav"],
                            "ref_text": job["ref_text"],
                            "text": job["text"],
                            "out_path": job["out_file"],
                            "speed": job["speed"],
                            "temperature": job["temperature"],
                        }
                    )
                    if not resp.get("ok"):
                        raise RuntimeError(resp.get("error", "合成失败"))

                    dur = float(resp.get("duration", 0.0))
                    over_limit = False
                    if job["target_duration"] is not None and dur > job["target_duration"] + 0.3:
                        over_limit = True
                        warnings.append(
                            f"{job['record_id']} ({job['file_name']}): 实际 {dur:.2f}s 超过目标时长 {job['target_duration']:.2f}s"
                        )

                    prev_records[job["record_id"]] = {
                        "record_id": job["record_id"],
                        "project": job["role"]["project"],
                        "role_id": job["role"]["id"],
                        "model_version": job["role"].get("version", "1.0"),
                        "emotion": job["emotion"],
                        "ref_key": job["ref_key"],
                        "text": job["text"],
                        "content_hash": job["content_hash"],
                        "file_name": job["file_name"],
                        "duration": dur,
                        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    }
                    # Persist manifest per line for resume safety
                    self._save_manifest(out_path, manifest)

                    generated.append(
                        {
                            "record_id": job["record_id"],
                            "role_id": job["role"]["id"],
                            "file_name": job["file_name"],
                            "output_path": job["out_file"],
                            "duration": dur,
                            "elapsed": resp.get("elapsed"),
                            "over_target_duration": over_limit,
                        }
                    )
                except Exception as exc:
                    failed.append({"record_id": job["record_id"], "error": str(exc)})
                finally:
                    self.last_activity = time.time()

        if generated:
            try:
                hw_mod.report_client_status(
                    nas_root=self.cfg["nas_root"],
                    install_dir=str(BASE_DIR),
                    installed_engines=self.installed_engines(),
                    delta_lines=len(generated),
                    event="batch_synthesize",
                    admin_host_url=self.cfg.get("admin_host_url", ""),
                )
            except Exception:
                pass

        return {
            "ok": len(failed) == 0,
            "output_dir": str(out_path),
            "manifest_path": str(out_path / MANIFEST_FILENAME),
            "generated_count": len(generated),
            "skipped_count": len(skipped),
            "failed_count": len(failed),
            "elapsed_total": round(time.time() - t0, 2),
            "warnings": warnings,
            "generated": generated,
            "skipped": skipped,
            "failed": failed,
        }

    def batch_rvc_convert(
        self,
        tasks: list[dict[str, Any]],
        output_dir: str,
        project: str | None = None,
    ) -> dict[str, Any]:
        t0 = time.time()
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        generated: list[dict[str, Any]] = []
        failed: list[dict[str, Any]] = []

        resolved_jobs: list[dict[str, Any]] = []
        for idx, rec in enumerate(tasks, start=1):
            in_path = str(rec.get("input_path") or "").strip()
            char_raw = str(rec.get("char") or "").strip()
            role = self._resolve_role(char_raw, project=project)
            if not in_path or not os.path.isfile(in_path):
                failed.append({"index": idx, "error": f"输入音频不存在: {in_path}"})
                continue
            if not role or not role.get("rvc"):
                failed.append({"index": idx, "error": f"角色 {char_raw} 缺少 Applio/RVC 模型"})
                continue
            role_dir = Path(role["_dir"])
            out_name = rec.get("output_name") or f"{Path(in_path).stem}_rvc_{role['id']}.wav"
            if not str(out_name).lower().endswith(".wav"):
                out_name = f"{out_name}.wav"
            resolved_jobs.append(
                {
                    "index": idx,
                    "role": role,
                    "role_key": f"{role['project']}/{role['id']}",
                    "input_path": in_path,
                    "out_file": str(out_path / out_name),
                    "model_path": str(role_dir / role["rvc"]["pth"]),
                    "index_path": str(role_dir / role["rvc"]["index"]) if role["rvc"].get("index") else "",
                    "pitch": int(rec.get("pitch", role.get("default_pitch", 0))),
                    "index_rate": float(rec.get("index_rate", 0.65)),
                    "protect": float(rec.get("protect", 0.33)),
                    "f0_method": str(rec.get("f0_method", "rmvpe")),
                }
            )

        resolved_jobs.sort(key=lambda j: j["role_key"])
        with self.lock:
            self.last_activity = time.time()
            if self.gsv_worker.is_running:
                self.gsv_worker.stop()
            for job in resolved_jobs:
                try:
                    resp = self.rvc_worker.request(
                        {
                            "cmd": "rvc",
                            "input_path": job["input_path"],
                            "out_path": job["out_file"],
                            "model_path": job["model_path"],
                            "index_path": job["index_path"],
                            "pitch": job["pitch"],
                            "index_rate": job["index_rate"],
                            "protect": job["protect"],
                            "f0_method": job["f0_method"],
                        }
                    )
                    if not resp.get("ok"):
                        raise RuntimeError(resp.get("error", "RVC 转换失败"))
                    generated.append(
                        {
                            "index": job["index"],
                            "role_id": job["role"]["id"],
                            "output_path": job["out_file"],
                            "duration": resp.get("duration"),
                            "elapsed": resp.get("elapsed"),
                        }
                    )
                except Exception as exc:
                    failed.append({"index": job["index"], "error": str(exc)})
                finally:
                    self.last_activity = time.time()

        if generated:
            try:
                hw_mod.report_client_status(
                    nas_root=self.cfg["nas_root"],
                    install_dir=str(BASE_DIR),
                    installed_engines=self.installed_engines(),
                    delta_lines=len(generated),
                    event="batch_rvc_convert",
                    admin_host_url=self.cfg.get("admin_host_url", ""),
                )
            except Exception:
                pass

        return {
            "ok": len(failed) == 0,
            "output_dir": str(out_path),
            "generated_count": len(generated),
            "failed_count": len(failed),
            "elapsed_total": round(time.time() - t0, 2),
            "generated": generated,
            "failed": failed,
        }

    def unload_vram(self) -> dict[str, Any]:
        with self.lock:
            self.gsv_worker.stop()
            self.rvc_worker.stop()
        return {"ok": True, "message": "已卸载所有本地推理进程并释放 GPU 显存"}
