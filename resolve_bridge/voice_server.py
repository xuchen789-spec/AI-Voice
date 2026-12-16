"""Local/LAN persistent HTTP bridge server for DaVinci Resolve <-> E:\\AI_Voice.

Runs inside E:\\AI_Voice\\Applio\\.venv\\Scripts\\python.exe on 0.0.0.0:7865.
Supports both local (127.0.0.1) and LAN client machines via base64 WAV upload/download,
multi-project model repository (E:\\AI_Voice\\projects\\<project>\\<role>\\) with automatic
fallback to legacy E:\\AI_Voice\\Applio\\logs and E:\\AI_Voice\\GPT-SoVITS weights,
and automatic idle VRAM unloading so it never competes with DaVinci Resolve.

Endpoints:
  - GET  /health
  - GET  /models
  - POST /rvc/convert
  - POST /gsv/tts
  - POST /unload
  - POST /shutdown
"""

from __future__ import annotations

import argparse
import base64
import gc
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

BRIDGE_DIR = Path(__file__).resolve().parent
AI_VOICE_ROOT = Path(os.environ.get("AI_VOICE_BASE") or BRIDGE_DIR.parent)
APPLIO_ROOT = AI_VOICE_ROOT / "Applio"
GSV_ROOT = AI_VOICE_ROOT / "GPT-SoVITS"
PROJECTS_ROOT = AI_VOICE_ROOT / "projects"
GSV_PYTHON = GSV_ROOT / ".venv" / "Scripts" / "python.exe"
FFMPEG_BIN = AI_VOICE_ROOT / "tools" / "ffmpeg" / "bin" / "ffmpeg.exe"
FFPROBE_BIN = AI_VOICE_ROOT / "tools" / "ffmpeg" / "bin" / "ffprobe.exe"
OUTPUT_ROOT = AI_VOICE_ROOT / "outputs" / "resolve_bridge"
GSV_WORKER_SCRIPT = BRIDGE_DIR / "gsv_worker.py"

os.environ.setdefault("HF_HOME", str(AI_VOICE_ROOT / "cache" / "hf"))
os.environ.setdefault("MODELSCOPE_CACHE", str(AI_VOICE_ROOT / "cache" / "modelscope"))
_ffmpeg_dir = str(FFMPEG_BIN.parent)
if _ffmpeg_dir.lower() not in os.environ.get("PATH", "").lower():
    os.environ["PATH"] = f"{_ffmpeg_dir};{os.environ.get('PATH', '')}"

if sys.platform == "win32":
    scripts_dir = os.path.dirname(sys.executable)
    venv_base = os.path.dirname(scripts_dir)
    torch_lib = os.path.join(venv_base, "Lib", "site-packages", "torch", "lib")
    for dll_dir in (scripts_dir, torch_lib):
        if os.path.isdir(dll_dir) and hasattr(os, "add_dll_directory"):
            try:
                os.add_dll_directory(dll_dir)
            except Exception:
                pass

sys.path.insert(0, str(APPLIO_ROOT))
os.chdir(str(APPLIO_ROOT))

import numpy as np
import soundfile as sf
import torch

LEGACY_PROJECT_NAME = os.environ.get("AI_VOICE_DEFAULT_PROJECT", "DefaultProject")

# Optional fallback reference audio mapping for legacy flat weight folders:
# {"<role_id>": {"wav": "<path_to_ref.wav>", "text": "<ref transcript>"}}
DEFAULT_GSV_REFS: dict[str, dict[str, str]] = {}

# Optional display label overrides: {"<role_id>": "<Display Label>"}
ROLE_DISPLAY_NAMES: dict[str, str] = {}


def sanitize_filename(name: str, fallback: str = "clip") -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", (name or "").strip())
    cleaned = re.sub(r"\s+", "_", cleaned).strip("._")
    return cleaned[:60] if cleaned else fallback


def _subprocess_no_window_kwargs() -> dict[str, Any]:
    if os.name != "nt":
        return {}
    si = subprocess.STARTUPINFO()
    si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    si.wShowWindow = subprocess.SW_HIDE
    return {
        "startupinfo": si,
        "creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0),
    }


def probe_media_duration(media_path: str) -> float | None:
    cmd = [
        str(FFPROBE_BIN),
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        media_path,
    ]
    res = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        **_subprocess_no_window_kwargs(),
    )
    if res.returncode == 0:
        try:
            val = float(res.stdout.strip())
            if val > 0:
                return val
        except ValueError:
            pass
    return None


def extract_audio_segment(
    source_path: str,
    out_wav: str,
    start_sec: float | None = None,
    end_sec: float | None = None,
    pad_sec: float = 0.0,
    sample_rate: int = 48000,
    channels: int = 1,
) -> tuple[float, float, float]:
    """Extract [start_sec, end_sec] with optional symmetric padding into a PCM WAV.

    Returns (actual_left_pad_sec, target_duration_sec, actual_extracted_duration_sec).
    """
    if not os.path.isfile(source_path):
        raise FileNotFoundError(f"源文件不存在: {source_path}")

    media_dur = probe_media_duration(source_path)

    s = 0.0 if start_sec is None else max(0.0, float(start_sec))
    if end_sec is not None and float(end_sec) > s:
        e = float(end_sec)
        if media_dur is not None:
            e = min(e, media_dur)
    else:
        e = media_dur if media_dur is not None else 0.0

    target_dur = max(0.0, e - s) if e > s else 0.0
    pad = max(0.0, float(pad_sec))

    ext_start = max(0.0, s - pad)
    left_pad = s - ext_start
    ext_end = (e + pad) if e > s else 0.0
    if media_dur is not None and ext_end > 0:
        ext_end = min(media_dur, ext_end)

    cmd = [str(FFMPEG_BIN), "-y", "-hide_banner", "-loglevel", "error"]
    if ext_start > 0:
        cmd += ["-ss", f"{ext_start:.6f}"]
    cmd += ["-i", source_path]
    if ext_end > ext_start:
        cmd += ["-t", f"{ext_end - ext_start:.6f}"]
    cmd += [
        "-vn",
        "-ac",
        str(channels),
        "-ar",
        str(sample_rate),
        "-c:a",
        "pcm_f32le",
        out_wav,
    ]

    res = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        **_subprocess_no_window_kwargs(),
    )
    if res.returncode != 0 or not os.path.isfile(out_wav):
        raise RuntimeError(f"ffmpeg 抽音失败: {res.stderr.strip()}")

    info = sf.info(out_wav)
    extracted_dur = info.frames / float(info.samplerate) if info.samplerate else 0.0
    if target_dur <= 0:
        target_dur = extracted_dur
    return left_pad, target_dur, extracted_dur


def _pick_latest_rvc_files(folder: Path) -> tuple[Path | None, Path | None]:
    pths = [
        p
        for p in folder.glob("*.pth")
        if not re.match(r"^[DG]_\d+", p.name, re.IGNORECASE)
    ]
    if not pths:
        return None, None
    pths.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    indexes = sorted(folder.glob("*.index"), key=lambda p: p.stat().st_mtime, reverse=True)
    return pths[0], (indexes[0] if indexes else None)


def discover_project_catalog() -> dict[str, dict[str, Any]]:
    """Discover models grouped by project -> role.

    1) Scans standardized <AI_VOICE_BASE>/projects/<project>/<role>/ folders:
       - role.json (optional metadata: label, default_pitch, default_ref_wav, default_ref_text)
       - rvc/*.pth + rvc/*.index  (or directly in role folder)
       - gsv/*.ckpt + gsv/*.pth
       - refs/*.wav (+ optional same-name .txt)
    2) Merges legacy Applio/logs + GPT-SoVITS weights under LEGACY_PROJECT_NAME
       so existing models work out of the box without moving files.
    """
    catalog: dict[str, dict[str, Any]] = {}

    def ensure_role(project: str, role_id: str) -> dict[str, Any]:
        proj_roles = catalog.setdefault(project, {})
        if role_id not in proj_roles:
            proj_roles[role_id] = {
                "project": project,
                "id": role_id,
                "label": ROLE_DISPLAY_NAMES.get(role_id, role_id),
                "default_pitch": 0,
                "rvc": None,
                "gsv": None,
            }
        return proj_roles[role_id]

    # 1. Standardized multi-project directory: <AI_VOICE_BASE>/projects/<project>/<role>/
    if PROJECTS_ROOT.is_dir():
        for proj_dir in sorted(PROJECTS_ROOT.iterdir(), key=lambda p: p.name.lower()):
            if not proj_dir.is_dir() or proj_dir.name.startswith("."):
                continue
            project_name = proj_dir.name
            for role_dir in sorted(proj_dir.iterdir(), key=lambda p: p.name.lower()):
                if not role_dir.is_dir() or role_dir.name.startswith("."):
                    continue
                role_id = role_dir.name
                meta: dict[str, Any] = {}
                meta_file = role_dir / "role.json"
                if meta_file.is_file():
                    try:
                        meta = json.loads(meta_file.read_text(encoding="utf-8"))
                    except Exception:
                        meta = {}

                # RVC weights
                rvc_dir = role_dir / "rvc" if (role_dir / "rvc").is_dir() else role_dir
                pth_path, index_path = _pick_latest_rvc_files(rvc_dir)

                # GPT-SoVITS weights
                gsv_dir = role_dir / "gsv" if (role_dir / "gsv").is_dir() else role_dir
                ckpts = sorted(gsv_dir.glob("*.ckpt"), key=lambda p: p.stat().st_mtime, reverse=True)
                gsv_pths = sorted(
                    [p for p in gsv_dir.glob("*.pth") if p != pth_path],
                    key=lambda p: p.stat().st_mtime,
                    reverse=True,
                )

                if not pth_path and not (ckpts and gsv_pths):
                    continue

                entry = ensure_role(project_name, role_id)
                if meta.get("label"):
                    entry["label"] = str(meta["label"])
                if "default_pitch" in meta:
                    entry["default_pitch"] = int(meta["default_pitch"])

                if pth_path:
                    entry["rvc"] = {
                        "pth_path": str(pth_path),
                        "pth_name": pth_path.name,
                        "index_path": str(index_path) if index_path else "",
                        "index_name": index_path.name if index_path else "",
                    }

                if ckpts and gsv_pths:
                    ref_wav = str(meta.get("default_ref_wav") or "")
                    ref_text = str(meta.get("default_ref_text") or "")
                    if ref_wav and not os.path.isabs(ref_wav):
                        ref_wav = str((role_dir / ref_wav).resolve())
                    if not ref_wav or not os.path.isfile(ref_wav):
                        refs_dir = role_dir / "refs"
                        if refs_dir.is_dir():
                            wavs = sorted(refs_dir.glob("*.wav"))
                            if wavs:
                                ref_wav = str(wavs[0])
                                txt_file = wavs[0].with_suffix(".txt")
                                if not ref_text and txt_file.is_file():
                                    ref_text = txt_file.read_text(encoding="utf-8").strip()
                    entry["gsv"] = {
                        "gpt_path": str(ckpts[0]),
                        "gpt_name": ckpts[0].name,
                        "sovits_path": str(gsv_pths[0]),
                        "sovits_name": gsv_pths[0].name,
                        "default_ref_wav": ref_wav,
                        "default_ref_text": ref_text,
                    }

    # 2. Legacy Applio/logs under LEGACY_PROJECT_NAME (only if not already defined in projects/)
    logs_dir = APPLIO_ROOT / "logs"
    if logs_dir.is_dir():
        for sub in sorted(logs_dir.iterdir(), key=lambda p: p.name.lower()):
            if not sub.is_dir():
                continue
            role_id = sub.name
            if role_id.lower() in {"reference", "mute", "mute_spin", "mute_spin-v2"}:
                continue
            pth_path, index_path = _pick_latest_rvc_files(sub)
            if not pth_path:
                continue
            entry = ensure_role(LEGACY_PROJECT_NAME, role_id)
            if entry["rvc"] is None:
                entry["rvc"] = {
                    "pth_path": str(pth_path),
                    "pth_name": pth_path.name,
                    "index_path": str(index_path) if index_path else "",
                    "index_name": index_path.name if index_path else "",
                }

    # 3. Legacy GPT-SoVITS v2ProPlus weights under LEGACY_PROJECT_NAME
    gpt_dir = GSV_ROOT / "GPT_weights_v2ProPlus"
    sovits_dir = GSV_ROOT / "SoVITS_weights_v2ProPlus"
    if gpt_dir.is_dir() and sovits_dir.is_dir():
        gpt_by_role: dict[str, list[Path]] = {}
        for p in gpt_dir.glob("*.ckpt"):
            r = re.split(r"[-_]", p.stem)[0]
            gpt_by_role.setdefault(r, []).append(p)
        sovits_by_role: dict[str, list[Path]] = {}
        for p in sovits_dir.glob("*.pth"):
            r = re.split(r"[-_]", p.stem)[0]
            sovits_by_role.setdefault(r, []).append(p)

        for role_id in sorted(set(gpt_by_role) & set(sovits_by_role)):
            gpt_path = sorted(gpt_by_role[role_id], key=lambda p: p.stat().st_mtime, reverse=True)[0]
            sovits_path = sorted(sovits_by_role[role_id], key=lambda p: p.stat().st_mtime, reverse=True)[0]
            entry = ensure_role(LEGACY_PROJECT_NAME, role_id)
            if entry["gsv"] is None:
                default_ref = DEFAULT_GSV_REFS.get(role_id, {})
                ref_wav = default_ref.get("wav", "")
                ref_text = default_ref.get("text", "")
                if not ref_wav or not os.path.isfile(ref_wav):
                    wav_dir = AI_VOICE_ROOT / "datasets" / "gptsovits" / role_id / "wavs"
                    if wav_dir.is_dir():
                        wavs = sorted(wav_dir.glob("*.wav"))
                        if wavs:
                            ref_wav = str(wavs[0])
                entry["gsv"] = {
                    "gpt_path": str(gpt_path),
                    "gpt_name": gpt_path.name,
                    "sovits_path": str(sovits_path),
                    "sovits_name": sovits_path.name,
                    "default_ref_wav": ref_wav,
                    "default_ref_text": ref_text,
                }

    return catalog


class PersistentRVC:
    """Wraps Applio VoiceConverter while keeping HuBERT + RVC weights resident in VRAM."""

    def __init__(self) -> None:
        self._vc = None
        self.loaded_model_path: str | None = None

    def _ensure_vc(self):
        if self._vc is None:
            from rvc.infer.infer import VoiceConverter

            class _ResidentVoiceConverter(VoiceConverter):
                def cleanup_model(self):
                    pass

                def force_cleanup(self):
                    super().cleanup_model()

            self._vc = _ResidentVoiceConverter()
        return self._vc

    def convert(
        self,
        input_wav: str,
        output_wav: str,
        model_path: str,
        index_path: str,
        pitch: int = 0,
        index_rate: float = 0.65,
        volume_envelope: float = 1.0,
        protect: float = 0.33,
        f0_method: str = "rmvpe",
        embedder_model: str = "contentvec",
    ) -> None:
        vc = self._ensure_vc()
        vc.convert_audio(
            audio_input_path=input_wav,
            audio_output_path=output_wav,
            model_path=model_path,
            index_path=index_path or "",
            pitch=int(pitch),
            f0_method=f0_method,
            index_rate=float(index_rate),
            volume_envelope=float(volume_envelope),
            protect=float(protect),
            embedder_model=embedder_model,
            export_format="WAV",
            resample_sr=48000,
        )
        self.loaded_model_path = model_path

    def unload(self) -> None:
        if self._vc is not None:
            try:
                self._vc.force_cleanup()
            except Exception:
                pass
            self._vc = None
        self.loaded_model_path = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()


class PersistentGSVClient:
    """Lazy-started persistent subprocess running gsv_worker.py inside GPT-SoVITS/.venv."""

    def __init__(self) -> None:
        self._proc: subprocess.Popen | None = None

    @property
    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def _ensure_started(self) -> None:
        if self.is_running:
            return
        if not GSV_PYTHON.is_file():
            raise FileNotFoundError(f"找不到 GPT-SoVITS Python: {GSV_PYTHON}")
        if not GSV_WORKER_SCRIPT.is_file():
            raise FileNotFoundError(f"找不到 GSV worker 脚本: {GSV_WORKER_SCRIPT}")

        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        self._proc = subprocess.Popen(
            [str(GSV_PYTHON), "-u", str(GSV_WORKER_SCRIPT)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            cwd=str(GSV_ROOT),
            env=env,
            **_subprocess_no_window_kwargs(),
        )
        assert self._proc.stdout is not None
        ready_line = self._proc.stdout.readline()
        if not ready_line:
            rc = self._proc.poll()
            self._proc = None
            raise RuntimeError(f"GPT-SoVITS worker 启动失败 (exit={rc})")
        msg = json.loads(ready_line)
        if not msg.get("ok"):
            self.stop()
            raise RuntimeError(f"GPT-SoVITS worker 初始化错误: {msg}")

    def request(self, payload: dict[str, Any]) -> dict[str, Any]:
        self._ensure_started()
        assert self._proc is not None
        assert self._proc.stdin is not None
        assert self._proc.stdout is not None

        self._proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self._proc.stdin.flush()
        resp_line = self._proc.stdout.readline()
        if not resp_line:
            rc = self._proc.poll()
            self._proc = None
            raise RuntimeError(f"GPT-SoVITS worker 意外退出 (exit={rc})")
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


class BridgeState:
    def __init__(self, idle_unload_sec: int = 300) -> None:
        self.lock = threading.Lock()
        self.rvc = PersistentRVC()
        self.gsv = PersistentGSVClient()
        self.idle_unload_sec = max(0, int(idle_unload_sec))
        self.last_activity = time.time()
        self._stop_watchdog = threading.Event()
        if self.idle_unload_sec > 0:
            self._watchdog = threading.Thread(target=self._idle_watchdog_loop, daemon=True)
            self._watchdog.start()

    def _idle_watchdog_loop(self) -> None:
        while not self._stop_watchdog.wait(15.0):
            if self.idle_unload_sec <= 0:
                continue
            idle = time.time() - self.last_activity
            if idle >= self.idle_unload_sec:
                if self.rvc.loaded_model_path is not None or self.gsv.is_running:
                    if self.lock.acquire(blocking=False):
                        try:
                            if (time.time() - self.last_activity) >= self.idle_unload_sec:
                                print(
                                    f"[AI_Voice Bridge] Idle {int(idle)}s >= {self.idle_unload_sec}s, "
                                    "auto-unloading VRAM...",
                                    flush=True,
                                )
                                self.rvc.unload()
                                self.gsv.stop()
                        finally:
                            self.lock.release()

    def touch(self) -> None:
        self.last_activity = time.time()

    def stop_watchdog(self) -> None:
        self._stop_watchdog.set()

    def _resolve_role(self, project: str, role_id: str) -> dict[str, Any]:
        catalog = discover_project_catalog()
        if project and project in catalog and role_id in catalog[project]:
            return catalog[project][role_id]
        # Fallback: search across all projects if project omitted
        for proj_roles in catalog.values():
            if role_id in proj_roles:
                return proj_roles[role_id]
        raise ValueError(f"未找到角色模型: project={project!r}, role={role_id!r}")

    def build_server_output_path(
        self,
        project_name: str,
        timeline_name: str,
        clip_name: str,
        suffix: str,
    ) -> Path:
        proj = sanitize_filename(project_name, "Project")
        tl = sanitize_filename(timeline_name, "Timeline")
        clip = sanitize_filename(clip_name, "Clip")
        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:18]
        out_dir = OUTPUT_ROOT / proj / tl
        out_dir.mkdir(parents=True, exist_ok=True)
        return out_dir / f"{clip}_{suffix}_{ts}.wav"

    def handle_rvc_convert(self, data: dict[str, Any]) -> dict[str, Any]:
        t0 = time.time()
        audio_b64 = data.get("audio_b64")
        source_path = str(data.get("source_path") or "").strip()
        if not audio_b64 and not source_path:
            raise ValueError("缺少音频输入（需要 audio_b64 或 source_path）")

        model_project = str(data.get("model_project") or "").strip()
        role_id = str(data.get("role") or "").strip()
        role_info = self._resolve_role(model_project, role_id)
        rvc_info = role_info.get("rvc")
        if not rvc_info:
            raise ValueError(f"角色 {role_id} 未配置 RVC 音色模型")

        pitch = int(data.get("pitch", 0))
        index_rate = float(data.get("index_rate", 0.65))
        volume_envelope = float(data.get("volume_envelope", 1.0))
        protect = float(data.get("protect", 0.33))
        f0_method = str(data.get("f0_method", "rmvpe"))
        pad_sec = float(data.get("pad_sec", 0.15))

        return_audio = bool(data.get("return_audio", bool(audio_b64)))
        save_on_server = bool(data.get("save_on_server", not return_audio))

        project_name = str(data.get("project_name") or model_project or "Resolve")
        timeline_name = str(data.get("timeline_name") or "Timeline")
        clip_name = str(data.get("clip_name") or (Path(source_path).stem if source_path else "clip"))

        pitch_tag = f"p{pitch:+d}".replace("+", "pos").replace("-", "neg")

        with self.lock:
            self.touch()
            if self.gsv.is_running:
                self.gsv.stop()

            with tempfile.TemporaryDirectory(prefix="resolve_rvc_") as tmpdir:
                seg_in = os.path.join(tmpdir, "segment_in.wav")
                seg_out = os.path.join(tmpdir, "segment_out.wav")
                trimmed_out = os.path.join(tmpdir, "trimmed_out.wav")

                if audio_b64:
                    raw_bytes = base64.b64decode(audio_b64)
                    with open(seg_in, "wb") as f:
                        f.write(raw_bytes)
                    left_pad = float(data.get("left_pad_sec", 0.0))
                    target_dur = float(data.get("target_duration_sec", 0.0))
                else:
                    left_pad, target_dur, _ = extract_audio_segment(
                        source_path=source_path,
                        out_wav=seg_in,
                        start_sec=data.get("start_sec"),
                        end_sec=data.get("end_sec"),
                        pad_sec=pad_sec,
                        sample_rate=48000,
                        channels=1,
                    )

                self.rvc.convert(
                    input_wav=seg_in,
                    output_wav=seg_out,
                    model_path=rvc_info["pth_path"],
                    index_path=rvc_info["index_path"],
                    pitch=pitch,
                    index_rate=index_rate,
                    volume_envelope=volume_envelope,
                    protect=protect,
                    f0_method=f0_method,
                )

                audio, sr = sf.read(seg_out, dtype="float32")
                if audio.ndim == 2:
                    audio = audio.mean(axis=1)

                start_sample = int(round(left_pad * sr))
                target_samples = int(round(target_dur * sr))
                if target_samples > 0:
                    trimmed = audio[start_sample : start_sample + target_samples]
                    if len(trimmed) < target_samples:
                        trimmed = np.pad(
                            trimmed, (0, target_samples - len(trimmed)), mode="constant"
                        )
                else:
                    trimmed = audio

                final_path_str = ""
                if save_on_server:
                    final_out = self.build_server_output_path(
                        project_name, timeline_name, clip_name, f"rvc_{role_id}_{pitch_tag}"
                    )
                    sf.write(str(final_out), trimmed, sr, subtype="PCM_24")
                    final_path_str = str(final_out)
                    read_back_path = str(final_out)
                else:
                    sf.write(trimmed_out, trimmed, sr, subtype="PCM_24")
                    read_back_path = trimmed_out

                out_b64 = ""
                if return_audio:
                    with open(read_back_path, "rb") as f:
                        out_b64 = base64.b64encode(f.read()).decode("ascii")

            self.touch()

        elapsed = time.time() - t0
        resp: dict[str, Any] = {
            "ok": True,
            "duration": round(len(trimmed) / float(sr), 4),
            "sample_rate": int(sr),
            "elapsed": round(elapsed, 2),
        }
        if final_path_str:
            resp["output_path"] = final_path_str
        if return_audio:
            resp["audio_b64"] = out_b64
        return resp

    def handle_gsv_tts(self, data: dict[str, Any]) -> dict[str, Any]:
        model_project = str(data.get("model_project") or "").strip()
        role_id = str(data.get("role") or "").strip()
        text = str(data.get("text") or "").strip()
        if not text:
            raise ValueError("请输入要合成/修音的目标台词文本")

        role_info = self._resolve_role(model_project, role_id)
        gsv_info = role_info.get("gsv")
        if not gsv_info:
            raise ValueError(f"角色 {role_id} 未配置完整的 GPT-SoVITS (.ckpt + .pth) 模型")

        ref_audio_b64 = data.get("ref_audio_b64")
        ref_wav = str(data.get("ref_wav") or "").strip()
        ref_text = str(data.get("ref_text") or "").strip()
        ref_source_path = str(data.get("ref_source_path") or "").strip()
        ref_start_sec = data.get("ref_start_sec")
        ref_end_sec = data.get("ref_end_sec")

        speed = float(data.get("speed", 1.0))
        temperature = float(data.get("temperature", 0.8))
        return_audio = bool(data.get("return_audio", True))
        save_on_server = bool(data.get("save_on_server", not return_audio))

        project_name = str(data.get("project_name") or model_project or "Resolve")
        timeline_name = str(data.get("timeline_name") or "Timeline")
        clip_name = str(data.get("clip_name") or "patch")

        with self.lock:
            self.touch()
            if self.rvc.loaded_model_path is not None:
                self.rvc.unload()

            with tempfile.TemporaryDirectory(prefix="resolve_gsv_") as tmpdir:
                if ref_audio_b64:
                    tmp_ref = os.path.join(tmpdir, "ref_upload.wav")
                    with open(tmp_ref, "wb") as f:
                        f.write(base64.b64decode(ref_audio_b64))
                    ref_wav = tmp_ref
                elif ref_source_path:
                    s = 0.0 if ref_start_sec is None else max(0.0, float(ref_start_sec))
                    e = float(ref_end_sec) if ref_end_sec is not None else None
                    if e is not None and (e - s) > 10.0:
                        e = s + 10.0
                    tmp_ref = os.path.join(tmpdir, "ref_clip.wav")
                    extract_audio_segment(
                        source_path=ref_source_path,
                        out_wav=tmp_ref,
                        start_sec=s,
                        end_sec=e,
                        pad_sec=0.0,
                        sample_rate=48000,
                        channels=1,
                    )
                    ref_wav = tmp_ref
                elif not ref_wav:
                    ref_wav = gsv_info["default_ref_wav"]
                    ref_text = ref_text or gsv_info["default_ref_text"]

                if not ref_wav or not os.path.isfile(ref_wav):
                    raise FileNotFoundError(f"参考音频不可用: {ref_wav}")
                if not ref_text:
                    raise ValueError("使用参考音频时必须填写对应的参考文本 (ref_text)")

                if save_on_server:
                    out_file = self.build_server_output_path(
                        project_name, timeline_name, clip_name, f"gsv_{role_id}"
                    )
                else:
                    out_file = Path(tmpdir) / "gsv_out.wav"

                resp = self.gsv.request(
                    {
                        "cmd": "tts",
                        "gpt_path": gsv_info["gpt_path"],
                        "sovits_path": gsv_info["sovits_path"],
                        "ref_wav": ref_wav,
                        "ref_text": ref_text,
                        "text": text,
                        "out_path": str(out_file),
                        "speed": speed,
                        "temperature": temperature,
                    }
                )
                if not resp.get("ok"):
                    raise RuntimeError(resp.get("error", "GPT-SoVITS 合成失败"))

                result = {
                    "ok": True,
                    "duration": resp.get("duration"),
                    "sample_rate": resp.get("sample_rate", 48000),
                    "elapsed": resp.get("elapsed"),
                }
                if save_on_server:
                    result["output_path"] = str(out_file)
                if return_audio:
                    with open(out_file, "rb") as f:
                        result["audio_b64"] = base64.b64encode(f.read()).decode("ascii")

            self.touch()
            return result

    def unload_all(self) -> dict[str, Any]:
        with self.lock:
            self.rvc.unload()
            self.gsv.stop()
        return {"ok": True, "message": "已释放所有模型显存"}


def make_handler(state: BridgeState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            ts = datetime.now().strftime("%H:%M:%S")
            print(f"[{ts}] {self.address_string()} {fmt % args}", flush=True)

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            try:
                if self.path == "/health":
                    self._send_json(
                        200,
                        {
                            "ok": True,
                            "pid": os.getpid(),
                            "cuda": bool(torch.cuda.is_available()),
                            "device": (
                                torch.cuda.get_device_name(0)
                                if torch.cuda.is_available()
                                else "cpu"
                            ),
                            "rvc_loaded": (
                                Path(state.rvc.loaded_model_path).name
                                if state.rvc.loaded_model_path
                                else None
                            ),
                            "gsv_worker_running": state.gsv.is_running,
                            "idle_unload_sec": state.idle_unload_sec,
                        },
                    )
                elif self.path == "/models":
                    catalog = discover_project_catalog()
                    projects_list = []
                    for proj_name, roles_dict in catalog.items():
                        roles_out = []
                        for role in roles_dict.values():
                            roles_out.append(
                                {
                                    "id": role["id"],
                                    "label": role["label"],
                                    "default_pitch": role["default_pitch"],
                                    "has_rvc": role["rvc"] is not None,
                                    "has_gsv": role["gsv"] is not None,
                                    "rvc_name": role["rvc"]["pth_name"] if role["rvc"] else "",
                                    "gsv_name": role["gsv"]["gpt_name"] if role["gsv"] else "",
                                    "default_ref_text": (
                                        role["gsv"]["default_ref_text"] if role["gsv"] else ""
                                    ),
                                }
                            )
                        projects_list.append({"name": proj_name, "roles": roles_out})
                    self._send_json(200, {"ok": True, "projects": projects_list})
                else:
                    self._send_json(404, {"ok": False, "error": "Not found"})
            except Exception as exc:
                traceback.print_exc()
                self._send_json(500, {"ok": False, "error": str(exc)})

        def do_POST(self) -> None:
            try:
                data = self._read_json()
                if self.path == "/rvc/convert":
                    res = state.handle_rvc_convert(data)
                    self._send_json(200, res)
                elif self.path == "/gsv/tts":
                    res = state.handle_gsv_tts(data)
                    self._send_json(200, res)
                elif self.path == "/unload":
                    res = state.unload_all()
                    self._send_json(200, res)
                elif self.path == "/client/report":
                    log_file = AI_VOICE_ROOT / "hub_admin" / "host_client_events.jsonl"
                    log_file.parent.mkdir(parents=True, exist_ok=True)
                    with open(log_file, "a", encoding="utf-8") as f:
                        f.write(json.dumps(data, ensure_ascii=False) + "\n")
                    hw = data.get("hardware", {})
                    print(
                        f"[Client Report] {hw.get('hostname')} ({hw.get('ip')}) "
                        f"event={data.get('last_event')} grade={hw.get('grade')} "
                        f"gpu={hw.get('gpu_name')}",
                        flush=True,
                    )
                    self._send_json(200, {"ok": True})
                elif self.path == "/shutdown":
                    state.stop_watchdog()
                    state.unload_all()
                    self._send_json(200, {"ok": True, "message": "shutting down"})
                    threading.Thread(target=self.server.shutdown, daemon=True).start()
                else:
                    self._send_json(404, {"ok": False, "error": "Not found"})
            except Exception as exc:
                traceback.print_exc()
                self._send_json(500, {"ok": False, "error": str(exc)})

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="DaVinci Resolve <-> AI_Voice C/S bridge server")
    parser.add_argument("--host", default="0.0.0.0", help="Bind address (0.0.0.0 for LAN)")
    parser.add_argument("--port", type=int, default=7865)
    parser.add_argument(
        "--idle-unload",
        type=int,
        default=300,
        help="Auto-unload VRAM after N seconds of inactivity (0 to disable)",
    )
    args = parser.parse_args()

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    PROJECTS_ROOT.mkdir(parents=True, exist_ok=True)
    state = BridgeState(idle_unload_sec=args.idle_unload)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))

    catalog = discover_project_catalog()
    summary = {p: list(r.keys()) for p, r in catalog.items()}
    print(
        f"[AI_Voice Bridge] Listening on http://{args.host}:{args.port} "
        f"(CUDA={torch.cuda.is_available()}, idle_unload={args.idle_unload}s)",
        flush=True,
    )
    print(f"[AI_Voice Bridge] Projects & roles: {summary}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        state.stop_watchdog()
        state.unload_all()
        server.server_close()


if __name__ == "__main__":
    main()
