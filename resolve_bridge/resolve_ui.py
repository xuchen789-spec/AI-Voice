"""DaVinci Resolve native Fusion UI client for AI Voice Bridge (Applio RVC + GPT-SoVITS).

Features:
  - Standard C/S architecture (HTTP JSON + base64 WAV), zero third-party deps inside Resolve.
  - Non-blocking background worker + UITimer (150ms) for live server startup progress,
    inference progress bar, elapsed timer, and thread-safe Resolve timeline write-back.
  - Native directory browser (`fu.RequestDir`) + Explorer shortcut for output folder.
  - Multi-project model catalog, batch RVC voice conversion, and GPT-SoVITS text patching.
  - Subframe-exact placement into dedicated 'AI_Voice' track with auto-mute, color, and fades.
"""

import base64
import json
import os
import queue
import re
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

BRIDGE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BRIDGE_DIR / "client_config.json"

DEFAULT_CONFIG: Dict[str, Any] = {
    "server_url": "http://127.0.0.1:7865",
    "output_dir": str(Path.home() / "Documents" / "AI_Voice_Outputs"),
    "ffmpeg_path": "",
    "ffprobe_path": "",
    "target_track_name": "AI_Voice",
    "media_pool_bin_name": "AI_Voice",
    "auto_start_local_server": False,
    "local_server_python": str(BRIDGE_DIR.parent / "Applio" / ".venv" / "Scripts" / "python.exe"),
    "local_server_script": str(BRIDGE_DIR / "voice_server.py"),
    "default_mute_original": True,
    "default_add_fades": True,
    "default_fade_frames": 1,
    "default_clip_color": "Purple",
}

PITCH_PRESETS = [
    ("自定义 / 保持上方数值", None),
    ("原调 (0)", 0),
    ("女声 → 童声 (+3)", 3),
    ("男声 → 童声 (+8)", 8),
    ("男声 → 女声 (+10)", 10),
    ("女声 → 男声 (-8)", -8),
]


def load_config() -> dict:
    cfg = dict(DEFAULT_CONFIG)
    if CONFIG_PATH.is_file():
        try:
            user_cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8-sig"))
            cfg.update(user_cfg)
        except Exception:
            pass
    return cfg


def save_config(cfg: Dict[str, Any]) -> None:
    try:
        CONFIG_PATH.write_text(
            json.dumps(cfg, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    except Exception:
        pass


def sanitize_filename(name: str, fallback: str = "clip", strip_ext: bool = False) -> str:
    raw = (name or "").strip()
    if strip_ext and raw:
        raw = Path(raw).stem
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", raw)
    cleaned = re.sub(r"\s+", "_", cleaned).strip("._")
    return cleaned[:60] if cleaned else fallback


def format_progress_bar(pct: int, width: int = 16) -> str:
    clamped = max(0, min(100, int(pct)))
    filled = int(round((clamped / 100.0) * width))
    return f"[{'█' * filled}{'░' * (width - filled)}] {clamped:3d}%"


def _no_window_kwargs() -> Dict[str, Any]:
    if os.name != "nt":
        return {}
    si = subprocess.STARTUPINFO()
    si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    si.wShowWindow = subprocess.SW_HIDE
    return {
        "startupinfo": si,
        "creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0),
    }


def resolve_binary(configured: str, fallback_cmd: str, required: bool = True) -> Optional[str]:
    # 1. Configured path (absolute or relative to BRIDGE_DIR)
    if configured:
        p = Path(configured)
        if not p.is_absolute():
            p = BRIDGE_DIR / p
        if p.is_file():
            return str(p)
    # 2. Bundled inside client package: <BRIDGE_DIR>/bin/<cmd>[.exe]
    exe_name = f"{fallback_cmd}.exe" if os.name == "nt" else fallback_cmd
    bundled = BRIDGE_DIR / "bin" / exe_name
    if bundled.is_file():
        return str(bundled)
    # 3. System PATH
    found = shutil.which(fallback_cmd)
    if found:
        return found
    if required:
        raise FileNotFoundError(
            f"未找到 {fallback_cmd}，请确保客户端安装包完整或将其加入系统 PATH"
        )
    return None


def http_json(
    server_url: str,
    path: str,
    payload: Optional[Dict[str, Any]] = None,
    timeout: float = 300.0,
) -> Dict[str, Any]:
    url = server_url.rstrip("/") + path
    if payload is None:
        req = urllib.request.Request(url, method="GET")
    else:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=raw,
            headers={"Content-Type": "application/json; charset=utf-8"},
            method="POST",
        )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        try:
            err_json = json.loads(body)
            raise RuntimeError(err_json.get("error") or f"HTTP {exc.code}: {body}")
        except json.JSONDecodeError:
            raise RuntimeError(f"HTTP {exc.code}: {body}")
    except urllib.error.URLError as exc:
        raise ConnectionError(f"无法连接服务 {url}: {exc.reason}")


def is_local_server_url(server_url: str) -> bool:
    parsed = urllib.parse.urlparse(server_url)
    return (parsed.hostname or "").lower() in {"127.0.0.1", "localhost", "::1"}


def ensure_server_ready(cfg: Dict[str, Any], progress_cb=None) -> Dict[str, Any]:
    server_url = cfg["server_url"].rstrip("/")
    if progress_cb:
        progress_cb(15, "正在检测推理服务状态...")
    try:
        return http_json(server_url, "/health", timeout=2.5)
    except Exception:
        pass

    if not (cfg.get("auto_start_local_server") and is_local_server_url(server_url)):
        raise ConnectionError(
            f"未连接到推理服务 ({server_url})。请确认服务已启动或检查服务器地址。"
        )

    py_exe = cfg.get("local_server_python", "")
    srv_script = cfg.get("local_server_script", "")
    if not (os.path.isfile(py_exe) and os.path.isfile(srv_script)):
        raise FileNotFoundError(
            f"无法自动启动本机服务：未找到 {py_exe} 或 {srv_script}"
        )

    parsed = urllib.parse.urlparse(server_url)
    port = parsed.port or 7865
    if progress_cb:
        progress_cb(25, "未检测到服务，正在后台启动本机 AI 推理服务...")

    env = os.environ.copy()
    _base = Path(os.environ.get("AI_VOICE_BASE") or BRIDGE_DIR.parent)
    env.setdefault("HF_HOME", str(_base / "cache" / "hf"))
    env.setdefault("MODELSCOPE_CACHE", str(_base / "cache" / "modelscope"))
    subprocess.Popen(
        [
            py_exe,
            "-u",
            srv_script,
            "--host",
            "0.0.0.0",
            "--port",
            str(port),
            "--idle-unload",
            "300",
        ],
        cwd=str(Path(srv_script).parent),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        **_no_window_kwargs(),
    )

    t0 = time.time()
    max_wait = 30.0
    while (time.time() - t0) < max_wait:
        elapsed = time.time() - t0
        pct = min(85, 30 + int((elapsed / max_wait) * 55))
        if progress_cb:
            progress_cb(pct, f"正在等待推理服务初始化并监听端口 {port}... ({elapsed:.1f}s)")
        time.sleep(0.5)
        try:
            return http_json(server_url, "/health", timeout=2.0)
        except Exception:
            continue

    raise TimeoutError("本机推理服务启动超时，请运行 start_server.bat 查看日志。")


def probe_duration(ffmpeg_exe: str, ffprobe_exe: Optional[str], media_path: str) -> Optional[float]:
    if ffprobe_exe:
        res = subprocess.run(
            [
                ffprobe_exe,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                media_path,
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            **_no_window_kwargs(),
        )
        if res.returncode == 0:
            try:
                val = float(res.stdout.strip())
                if val > 0:
                    return val
            except ValueError:
                pass

    # Fallback: parse Duration from ffmpeg -i stderr (avoids needing ffprobe binary)
    res = subprocess.run(
        [ffmpeg_exe, "-hide_banner", "-i", media_path],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        **_no_window_kwargs(),
    )
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", res.stderr or "")
    if m:
        hh, mm, ss = int(m.group(1)), int(m.group(2)), float(m.group(3))
        total = hh * 3600.0 + mm * 60.0 + ss
        if total > 0:
            return total
    return None


def local_extract_wav(
    cfg: Dict[str, Any],
    source_path: str,
    out_wav: str,
    start_sec: Optional[float],
    end_sec: Optional[float],
    pad_sec: float = 0.15,
) -> Tuple[float, float]:
    """Extract padded mono 48kHz WAV locally via ffmpeg. Returns (left_pad_sec, target_dur_sec)."""
    ffmpeg_exe = resolve_binary(cfg.get("ffmpeg_path", ""), "ffmpeg", required=True)
    assert ffmpeg_exe is not None
    ffprobe_exe = resolve_binary(cfg.get("ffprobe_path", ""), "ffprobe", required=False)

    if not os.path.isfile(source_path):
        raise FileNotFoundError(f"找不到素材源文件: {source_path}")

    media_dur = probe_duration(ffmpeg_exe, ffprobe_exe, source_path)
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

    cmd = [ffmpeg_exe, "-y", "-hide_banner", "-loglevel", "error"]
    if ext_start > 0:
        cmd += ["-ss", f"{ext_start:.6f}"]
    cmd += ["-i", source_path]
    if ext_end > ext_start:
        cmd += ["-t", f"{ext_end - ext_start:.6f}"]
    cmd += ["-vn", "-ac", "1", "-ar", "48000", "-c:a", "pcm_s24le", out_wav]

    res = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        **_no_window_kwargs(),
    )
    if res.returncode != 0 or not os.path.isfile(out_wav):
        raise RuntimeError(f"本地抽音失败: {res.stderr.strip()}")
    return left_pad, target_dur


# ---------------------------------------------------------------------------
# DaVinci Resolve Helpers (MUST be called on main UI thread)
# ---------------------------------------------------------------------------


def get_active_context(resolve_obj):
    pm = resolve_obj.GetProjectManager()
    project = pm.GetCurrentProject()
    if not project:
        raise RuntimeError("当前没有打开的达芬奇工程")
    timeline = project.GetCurrentTimeline()
    if not timeline:
        raise RuntimeError("当前工程没有激活的时间线")
    media_pool = project.GetMediaPool()
    return project, timeline, media_pool


def get_selected_audio_items(timeline) -> List[Any]:
    """Return deduplicated selected audio TimelineItems (following video->audio links)."""
    selected = timeline.GetSelectedClips() or []
    result: List[Any] = []
    seen_ids: set = set()

    def _add_item(it) -> None:
        uid = it.GetUniqueId() if hasattr(it, "GetUniqueId") else str(id(it))
        if uid not in seen_ids:
            seen_ids.add(uid)
            result.append(it)

    for item in selected:
        try:
            itype = item.GetType()
        except Exception:
            itype = ""
        if itype == "audio":
            _add_item(item)
        elif itype == "video":
            linked = item.GetLinkedItems() or []
            for lk in linked:
                try:
                    if lk.GetType() == "audio":
                        _add_item(lk)
                except Exception:
                    pass

    result.sort(key=lambda it: float(it.GetStart(True)))
    return result


def inspect_clip_source(item) -> Dict[str, Any]:
    mp_item = item.GetMediaPoolItem()
    file_path = ""
    if mp_item:
        try:
            file_path = str(mp_item.GetClipProperty("File Path") or "")
        except Exception:
            file_path = ""

    speed_val = 100.0
    try:
        sp = item.GetSpeed()
        if isinstance(sp, dict) and "Speed" in sp:
            speed_val = float(sp["Speed"])
        elif isinstance(sp, (int, float)):
            speed_val = float(sp)
    except Exception:
        pass

    start_frame = float(item.GetStart(True))
    end_frame = float(item.GetEnd(True))
    src_start = float(item.GetSourceStartTime()) if hasattr(item, "GetSourceStartTime") else 0.0
    src_end = float(item.GetSourceEndTime()) if hasattr(item, "GetSourceEndTime") else 0.0

    track_type, track_idx = ("audio", 1)
    try:
        ti = item.GetTrackTypeAndIndex()
        if ti and len(ti) == 2:
            track_type, track_idx = ti[0], int(ti[1])
    except Exception:
        pass

    return {
        "item": item,
        "name": item.GetName(),
        "file_path": file_path,
        "has_direct_file": bool(file_path and os.path.isfile(file_path)),
        "is_retimed": abs(speed_val - 100.0) > 0.05,
        "speed": speed_val,
        "start_frame": start_frame,
        "end_frame": end_frame,
        "src_start": src_start,
        "src_end": src_end,
        "track_type": track_type,
        "track_index": track_idx,
    }


def render_clip_audio_fallback(project, timeline, clip_info: Dict[str, Any], out_dir: str) -> str:
    """Fallback for compound/retimed clips: render audio-only WAV via Resolve Deliver."""
    orig_in_out = timeline.GetMarkInOut() or {}
    try:
        start_f = int(round(clip_info["start_frame"]))
        end_f = int(round(clip_info["end_frame"]))
        timeline.SetMarkInOut(start_f, max(start_f + 1, end_f - 1), "all")

        base_name = sanitize_filename(clip_info["name"], "render_clip", strip_ext=True) + f"_{int(time.time())}"
        project.SetRenderSettings(
            {
                "SelectAllFrames": False,
                "MarkIn": start_f,
                "MarkOut": max(start_f + 1, end_f - 1),
                "TargetDir": out_dir,
                "CustomName": base_name,
                "ExportVideo": False,
                "ExportAudio": True,
                "AudioFormat": "wave",
                "AudioCodec": "LinearPCM",
                "AudioBitDepth": 24,
                "AudioSampleRate": 48000,
            }
        )
        job_id = project.AddRenderJob()
        if not job_id:
            raise RuntimeError("达芬奇渲染兜底任务创建失败")
        project.StartRendering([job_id], False)
        while project.IsRenderingInProgress():
            time.sleep(0.2)
        status = project.GetRenderJobStatus(job_id) or {}
        project.DeleteRenderJob(job_id)
        if str(status.get("JobStatus", "")).lower() != "complete":
            raise RuntimeError(f"达芬奇临时渲染失败: {status}")

        candidates = sorted(
            Path(out_dir).glob(f"{base_name}*.wav"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if not candidates:
            raise FileNotFoundError("未找到达芬奇临时渲染输出的 WAV 文件")
        return str(candidates[0])
    finally:
        try:
            timeline.ClearMarkInOut("all")
            if isinstance(orig_in_out, dict):
                v = orig_in_out.get("video") or orig_in_out.get("audio")
                if isinstance(v, dict) and "in" in v and "out" in v:
                    timeline.SetMarkInOut(int(v["in"]), int(v["out"]), "all")
        except Exception:
            pass


def ensure_media_pool_bin(media_pool, bin_name: str):
    root = media_pool.GetRootFolder()
    for sub in root.GetSubFolderList() or []:
        if sub.GetName() == bin_name:
            return sub
    return media_pool.AddSubFolder(root, bin_name)


def ensure_audio_track(timeline, track_name: str) -> int:
    count = int(timeline.GetTrackCount("audio") or 0)
    for idx in range(1, count + 1):
        if (timeline.GetTrackName("audio", idx) or "").strip() == track_name:
            return idx
    ok = timeline.AddTrack("audio", "mono")
    if not ok:
        timeline.AddTrack("audio")
    new_idx = int(timeline.GetTrackCount("audio") or (count + 1))
    timeline.SetTrackName("audio", new_idx, track_name)
    return new_idx


def timecode_to_frame(timeline, tc: str) -> float:
    settings = timeline.GetSettings() or {}
    fps_str = str(settings.get("timelineFrameRate") or "25").replace(" DF", "").strip()
    try:
        fps = float(fps_str)
    except ValueError:
        fps = 25.0
    fps_int = int(round(fps))

    parts = re.split(r"[:;]", tc.strip())
    if len(parts) != 4:
        return float(timeline.GetStartFrame())
    hh, mm, ss, ff = [int(p) for p in parts]
    return float(((hh * 3600 + mm * 60 + ss) * fps_int) + ff)


def import_and_place_wav(
    resolve_obj,
    media_pool,
    timeline,
    wav_path: str,
    record_frame: float,
    cfg: Dict[str, Any],
    orig_item=None,
    mute_original: bool = True,
    add_fades: bool = True,
) -> Any:
    prev_folder = media_pool.GetCurrentFolder()
    try:
        target_bin = ensure_media_pool_bin(
            media_pool, cfg.get("media_pool_bin_name", "AI_Voice")
        )
        media_pool.SetCurrentFolder(target_bin)
        # Note: DaVinci Resolve expects list[str] for single audio/video files (dict is for image sequences)
        imported = media_pool.ImportMedia([wav_path]) or []
        if not imported:
            ms = resolve_obj.GetMediaStorage()
            if ms:
                imported = ms.AddItemListToMediaPool([wav_path]) or []
        if not imported:
            raise RuntimeError(f"媒体池导入失败: {wav_path}")
        mp_item = imported[0]
    finally:
        if prev_folder:
            try:
                media_pool.SetCurrentFolder(prev_folder)
            except Exception:
                pass

    track_idx = ensure_audio_track(timeline, cfg.get("target_track_name", "AI_Voice"))
    appended = (
        media_pool.AppendToTimeline(
            [
                {
                    "mediaPoolItem": mp_item,
                    "mediaType": 2,
                    "trackIndex": track_idx,
                    "recordFrame": record_frame,
                }
            ]
        )
        or []
    )
    if not appended:
        raise RuntimeError(
            f"写入时间线失败（请确认目标音轨 {cfg.get('target_track_name')} 未被锁定）"
        )
    new_item = appended[0]

    color = cfg.get("default_clip_color", "Purple")
    if color:
        try:
            new_item.SetClipColor(color)
        except Exception:
            pass

    if add_fades:
        fade_frames = int(cfg.get("default_fade_frames", 1))
        if fade_frames > 0:
            try:
                new_item.SetFades({"FadeIn": fade_frames, "FadeOut": fade_frames})
            except Exception:
                pass

    if mute_original and orig_item is not None:
        try:
            orig_item.SetClipEnabled(False)
        except Exception:
            pass

    return new_item


def build_local_output_path(
    cfg: Dict[str, Any],
    project_name: str,
    timeline_name: str,
    clip_name: str,
    tag: str,
) -> str:
    root = Path(cfg.get("output_dir") or DEFAULT_CONFIG["output_dir"])
    proj = sanitize_filename(project_name, "Project")
    tl = sanitize_filename(timeline_name, "Timeline")
    clip = sanitize_filename(clip_name, "Clip", strip_ext=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:18]
    out_dir = root / proj / tl
    out_dir.mkdir(parents=True, exist_ok=True)
    return str(out_dir / f"{clip}_{tag}_{ts}.wav")


# ---------------------------------------------------------------------------
# Fusion UI Manager Window
# ---------------------------------------------------------------------------


def launch_ui(resolve_obj=None, fusion_obj=None, bmd_obj=None) -> None:
    if resolve_obj is None and bmd_obj is not None:
        resolve_obj = bmd_obj.scriptapp("Resolve")
    if resolve_obj is None:
        try:
            import DaVinciResolveScript as dvr

            resolve_obj = dvr.scriptapp("Resolve")
            bmd_obj = bmd_obj or dvr
        except Exception as exc:
            raise RuntimeError(f"无法连接 DaVinci Resolve Scripting API: {exc}")

    fu = fusion_obj or resolve_obj.Fusion()
    if fu is None:
        raise RuntimeError("无法获取 Fusion 对象以创建 UI 窗口")

    ui = fu.UIManager
    if bmd_obj is not None and hasattr(bmd_obj, "UIDispatcher"):
        disp = bmd_obj.UIDispatcher(ui)
    else:
        import DaVinciResolveScript as dvr

        disp = dvr.UIDispatcher(ui)

    existing = ui.FindWindow("AIVoiceBridgeWin")
    if existing:
        existing.Show()
        try:
            existing.Raise()
        except Exception:
            pass
        return

    cfg = load_config()
    ev_queue: queue.Queue = queue.Queue()
    state: Dict[str, Any] = {
        "projects": [],
        "current_roles": [],
        "selected_clips": [],
        "busy": False,
        "busy_label": "",
        "busy_pct": 0,
        "busy_start": 0.0,
        "active_task": None,  # For main-thread resolve context during async job
    }

    # --- Layout ---
    page_rvc = ui.VGroup(
        {"Spacing": 8},
        [
            ui.HGroup(
                {"Weight": 0, "Spacing": 8},
                [
                    ui.Label({"Text": "音调调节 (Pitch 半音):", "Weight": 0.42}),
                    ui.SpinBox(
                        {
                            "ID": "SpinPitch",
                            "Minimum": -24,
                            "Maximum": 24,
                            "Value": 0,
                            "Weight": 0.2,
                        }
                    ),
                    ui.ComboBox({"ID": "ComboPitchPreset", "Weight": 0.38}),
                ],
            ),
            ui.HGroup(
                {"Weight": 0, "Spacing": 8},
                [
                    ui.Label({"Text": "音色索引比例 (Index):", "Weight": 0.32}),
                    ui.DoubleSpinBox(
                        {
                            "ID": "SpinIndexRate",
                            "Minimum": 0.0,
                            "Maximum": 1.0,
                            "SingleStep": 0.05,
                            "Value": 0.65,
                            "Weight": 0.18,
                        }
                    ),
                    ui.Label({"Text": "保护清辅音 (Protect):", "Weight": 0.32}),
                    ui.DoubleSpinBox(
                        {
                            "ID": "SpinProtect",
                            "Minimum": 0.0,
                            "Maximum": 0.5,
                            "SingleStep": 0.05,
                            "Value": 0.33,
                            "Weight": 0.18,
                        }
                    ),
                ],
            ),
            ui.HGroup(
                {"Weight": 0, "Spacing": 8},
                [
                    ui.Label({"Text": "响度包络 (RMS Mix):", "Weight": 0.32}),
                    ui.DoubleSpinBox(
                        {
                            "ID": "SpinRMS",
                            "Minimum": 0.0,
                            "Maximum": 1.0,
                            "SingleStep": 0.1,
                            "Value": 1.0,
                            "Weight": 0.18,
                        }
                    ),
                    ui.Label({"Text": "音高算法 (F0):", "Weight": 0.32}),
                    ui.ComboBox({"ID": "ComboF0", "Weight": 0.18}),
                ],
            ),
            ui.Label(
                {
                    "Text": "提示：支持时间线单选/多选片段（选视频块也会自动找链接音频），转换后精准落回原位。",
                    "WordWrap": True,
                    "Weight": 0,
                }
            ),
            ui.VGap(4),
            ui.Button(
                {
                    "ID": "BtnRunRVC",
                    "Text": "开始音色转换并回填时间线",
                    "MinimumSize": [0, 36],
                    "Weight": 0,
                }
            ),
            ui.VGap(0, 1),
        ],
    )

    page_gsv = ui.VGroup(
        {"Spacing": 8},
        [
            ui.HGroup(
                {"Weight": 0, "Spacing": 8},
                [
                    ui.CheckBox(
                        {
                            "ID": "ChkUseClipAsRef",
                            "Text": "用当前选中片段做参考音频（情绪最接近，自动截前 10s）",
                            "Checked": False,
                            "Weight": 1,
                        }
                    ),
                ],
            ),
            ui.Label(
                {
                    "Text": "参考文本（默认参考自动填入；勾选上方时请填选中片段原句）:",
                    "Weight": 0,
                }
            ),
            ui.LineEdit(
                {
                    "ID": "EditRefText",
                    "PlaceholderText": "输入参考音频对应的准确台词...",
                    "Weight": 0,
                }
            ),
            ui.Label({"Text": "修正后的目标台词:", "Weight": 0}),
            ui.TextEdit(
                {
                    "ID": "EditTargetText",
                    "PlaceholderText": "输入要合成替换的新台词（如修正错字/重念半句）...",
                    "MinimumSize": [0, 68],
                    "Weight": 1,
                }
            ),
            ui.HGroup(
                {"Weight": 0, "Spacing": 8},
                [
                    ui.Label({"Text": "语速 (Speed):", "Weight": 0.25}),
                    ui.DoubleSpinBox(
                        {
                            "ID": "SpinSpeed",
                            "Minimum": 0.6,
                            "Maximum": 1.5,
                            "SingleStep": 0.05,
                            "Value": 1.0,
                            "Weight": 0.25,
                        }
                    ),
                    ui.Label({"Text": "表现力 (Temp):", "Weight": 0.25}),
                    ui.DoubleSpinBox(
                        {
                            "ID": "SpinTemp",
                            "Minimum": 0.2,
                            "Maximum": 1.2,
                            "SingleStep": 0.05,
                            "Value": 0.8,
                            "Weight": 0.25,
                        }
                    ),
                ],
            ),
            ui.Button(
                {
                    "ID": "BtnRunGSV",
                    "Text": "合成修音并回填时间线（对齐选中片段起点 / 播放头）",
                    "MinimumSize": [0, 36],
                    "Weight": 0,
                }
            ),
        ],
    )

    win = disp.AddWindow(
        {
            "ID": "AIVoiceBridgeWin",
            "WindowTitle": "AI 音色桥接工具 (Applio RVC + GPT-SoVITS)",
            "Geometry": [260, 140, 600, 660],
            "Spacing": 8,
        },
        [
            ui.VGroup(
                {"Spacing": 8},
                [
                    # Server bar
                    ui.HGroup(
                        {"Weight": 0, "Spacing": 6},
                        [
                            ui.Label({"Text": "推理服务:", "Weight": 0}),
                            ui.LineEdit(
                                {
                                    "ID": "EditServerUrl",
                                    "Text": cfg.get("server_url", "http://127.0.0.1:7865"),
                                    "Weight": 1,
                                }
                            ),
                            ui.Button({"ID": "BtnRefresh", "Text": "刷新连接/模型", "Weight": 0}),
                            ui.Button({"ID": "BtnUnload", "Text": "释放显存", "Weight": 0}),
                        ],
                    ),
                    # Live server status & progress banner
                    ui.Label(
                        {
                            "ID": "LblServerStatus",
                            "Text": "◐ 服务状态：正在检测连接...",
                            "Weight": 0,
                            "StyleSheet": (
                                "QLabel { background-color: #1f232a; color: #f0b429; "
                                "border: 1px solid #383e4a; border-radius: 4px; "
                                "padding: 5px 8px; font-weight: bold; }"
                            ),
                        }
                    ),
                    ui.Label(
                        {
                            "ID": "LblProgress",
                            "Text": f"{format_progress_bar(0)}  待命",
                            "Weight": 0,
                            "StyleSheet": (
                                "QLabel { background-color: #181b20; color: #c8d0dc; "
                                "border: 1px solid #2c313c; border-radius: 4px; "
                                "padding: 4px 8px; font-family: Consolas, monospace; }"
                            ),
                        }
                    ),
                    # Project & Role selector
                    ui.HGroup(
                        {"Weight": 0, "Spacing": 8},
                        [
                            ui.Label({"Text": "项目模型库:", "Weight": 0}),
                            ui.ComboBox({"ID": "ComboProject", "Weight": 0.45}),
                            ui.Label({"Text": "角色:", "Weight": 0}),
                            ui.ComboBox({"ID": "ComboRole", "Weight": 0.55}),
                        ],
                    ),
                    # Selected clips info
                    ui.HGroup(
                        {"Weight": 0, "Spacing": 6},
                        [
                            ui.Label(
                                {
                                    "ID": "LblSelection",
                                    "Text": "选中片段：未读取",
                                    "Weight": 1,
                                }
                            ),
                            ui.Button({"ID": "BtnReadSel", "Text": "读取选中片段", "Weight": 0}),
                        ],
                    ),
                    # Mode tabs
                    ui.TabBar({"ID": "ModeTab", "Weight": 0}),
                    ui.Stack({"ID": "ModeStack", "Weight": 1}, [page_rvc, page_gsv]),
                    # Common Timeline write-back options
                    ui.HGroup(
                        {"Weight": 0, "Spacing": 8},
                        [
                            ui.Label({"Text": "回填音轨:", "Weight": 0}),
                            ui.LineEdit(
                                {
                                    "ID": "EditTrackName",
                                    "Text": cfg.get("target_track_name", "AI_Voice"),
                                    "Weight": 0.35,
                                }
                            ),
                            ui.CheckBox(
                                {
                                    "ID": "ChkMuteOrig",
                                    "Text": "静音原片段",
                                    "Checked": bool(cfg.get("default_mute_original", True)),
                                    "Weight": 0.32,
                                }
                            ),
                            ui.CheckBox(
                                {
                                    "ID": "ChkAddFades",
                                    "Text": "加 1 帧淡入淡出",
                                    "Checked": bool(cfg.get("default_add_fades", True)),
                                    "Weight": 0.33,
                                }
                            ),
                        ],
                    ),
                    # Output folder with Browse + Open buttons
                    ui.HGroup(
                        {"Weight": 0, "Spacing": 6},
                        [
                            ui.Label({"Text": "成品目录:", "Weight": 0}),
                            ui.LineEdit(
                                {
                                    "ID": "EditOutputDir",
                                    "Text": cfg.get("output_dir", DEFAULT_CONFIG["output_dir"]),
                                    "Weight": 1,
                                }
                            ),
                            ui.Button({"ID": "BtnBrowseOut", "Text": "浏览...", "Weight": 0}),
                            ui.Button({"ID": "BtnOpenOut", "Text": "打开", "Weight": 0}),
                        ],
                    ),
                    # Status log box
                    ui.TextEdit(
                        {
                            "ID": "LogBox",
                            "ReadOnly": True,
                            "MinimumSize": [0, 95],
                            "Weight": 0.45,
                        }
                    ),
                ],
            )
        ],
    )

    itm = win.GetItems()
    itm["ModeTab"].AddTab("音色转换 (Applio / RVC)")
    itm["ModeTab"].AddTab("文字修音 (GPT-SoVITS)")
    itm["ModeStack"].CurrentIndex = 0

    for label, _val in PITCH_PRESETS:
        itm["ComboPitchPreset"].AddItem(label)
    for f0 in ("rmvpe", "fcpe", "crepe"):
        itm["ComboF0"].AddItem(f0)

    def log(msg: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        cur = itm["LogBox"].PlainText
        itm["LogBox"].PlainText = f"{cur}\n[{ts}] {msg}" if cur else f"[{ts}] {msg}"

    def set_server_banner(kind: str, text: str) -> None:
        colors = {
            "ok": ("#1b2b22", "#4ade80", "#2d5a3d"),
            "warn": ("#2b2518", "#facc15", "#5a4b25"),
            "err": ("#2c1b1d", "#f87171", "#5c2b30"),
        }
        bg, fg, bd = colors.get(kind, colors["warn"])
        itm["LblServerStatus"].Text = text
        itm["LblServerStatus"].StyleSheet = (
            f"QLabel {{ background-color: {bg}; color: {fg}; "
            f"border: 1px solid {bd}; border-radius: 4px; "
            f"padding: 5px 8px; font-weight: bold; }}"
        )

    def update_progress_ui(pct: int, text: str, show_elapsed: bool = False) -> None:
        suffix = ""
        if show_elapsed and state["busy"] and state["busy_start"] > 0:
            suffix = f" ({time.time() - state['busy_start']:.1f}s)"
        itm["LblProgress"].Text = f"{format_progress_bar(pct)}  {text}{suffix}"

    def set_busy(busy: bool, label: str = "", pct: int = 0) -> None:
        state["busy"] = busy
        state["busy_label"] = label
        state["busy_pct"] = pct
        state["busy_start"] = time.time() if busy else 0.0
        for btn_id in ("BtnRunRVC", "BtnRunGSV", "BtnRefresh", "BtnUnload"):
            try:
                itm[btn_id].Enabled = not busy
            except Exception:
                pass
        if busy:
            update_progress_ui(pct, label, show_elapsed=True)
        else:
            update_progress_ui(pct, label or "待命", show_elapsed=False)

    def sync_cfg_from_ui() -> None:
        cfg["server_url"] = itm["EditServerUrl"].Text.strip().rstrip("/")
        cfg["target_track_name"] = itm["EditTrackName"].Text.strip() or "AI_Voice"
        cfg["output_dir"] = itm["EditOutputDir"].Text.strip() or DEFAULT_CONFIG["output_dir"]
        cfg["default_mute_original"] = bool(itm["ChkMuteOrig"].Checked)
        cfg["default_add_fades"] = bool(itm["ChkAddFades"].Checked)
        save_config(cfg)

    def current_project_and_role() -> Tuple[str, Optional[Dict[str, Any]]]:
        p_idx = int(itm["ComboProject"].CurrentIndex)
        r_idx = int(itm["ComboRole"].CurrentIndex)
        if p_idx < 0 or p_idx >= len(state["projects"]):
            return "", None
        proj = state["projects"][p_idx]
        roles = proj.get("roles", [])
        if r_idx < 0 or r_idx >= len(roles):
            return proj["name"], None
        return proj["name"], roles[r_idx]

    def populate_roles(proj_idx: int) -> None:
        itm["ComboRole"].Clear()
        state["current_roles"] = []
        if proj_idx < 0 or proj_idx >= len(state["projects"]):
            return
        roles = state["projects"][proj_idx].get("roles", [])
        state["current_roles"] = roles
        for r in roles:
            caps = []
            if r.get("has_rvc"):
                caps.append("RVC")
            if r.get("has_gsv"):
                caps.append("修音")
            cap_str = "/".join(caps) if caps else "无模型"
            itm["ComboRole"].AddItem(f"{r['label']}  [{cap_str}]")
        if roles:
            on_role_selected(0)

    def on_role_selected(r_idx: int) -> None:
        if r_idx < 0 or r_idx >= len(state["current_roles"]):
            return
        role = state["current_roles"][r_idx]
        if "default_pitch" in role:
            itm["SpinPitch"].Value = int(role["default_pitch"])
        if not itm["ChkUseClipAsRef"].Checked:
            itm["EditRefText"].Text = role.get("default_ref_text", "")

    def refresh_selection() -> List[Dict[str, Any]]:
        try:
            _project, timeline, _mp = get_active_context(resolve_obj)
            audio_items = get_selected_audio_items(timeline)
            infos = [inspect_clip_source(it) for it in audio_items]
            state["selected_clips"] = infos
            if not infos:
                itm["LblSelection"].Text = "选中片段：0 个（请在时间线先点选音频或带音频的视频片段）"
            elif len(infos) == 1:
                c = infos[0]
                dur = max(0.0, c["src_end"] - c["src_start"])
                extra = " [需渲染兜底]" if (not c["has_direct_file"] or c["is_retimed"]) else ""
                itm["LblSelection"].Text = (
                    f"选中片段：1 个 — {c['name']} ({dur:.2f}s, A{c['track_index']}){extra}"
                )
            else:
                itm["LblSelection"].Text = (
                    f"选中片段：{len(infos)} 个（将按时间顺序批量转换）"
                )
            return infos
        except Exception as exc:
            itm["LblSelection"].Text = f"读取选区失败：{exc}"
            return []

    def format_health_banner(health: Dict[str, Any]) -> str:
        dev = health.get("device", "CPU")
        loaded_parts = []
        if health.get("rvc_loaded"):
            loaded_parts.append(f"RVC:{health['rvc_loaded']}")
        if health.get("gsv_worker_running"):
            loaded_parts.append("GPT-SoVITS:运行中")
        vram_txt = ", ".join(loaded_parts) if loaded_parts else "显存空闲"
        return f"● 服务已运行 (PID {health.get('pid', '?')}) | {dev} | {vram_txt}"

    # --- Async Background Workers (communicate back via ev_queue) ---

    def start_refresh_async() -> None:
        if state["busy"]:
            return
        sync_cfg_from_ui()
        cfg_snap = dict(cfg)
        set_server_banner("warn", f"◐ 正在连接/启动服务 ({cfg_snap['server_url']})...")
        set_busy(True, "检查推理服务状态...", 10)

        def worker():
            try:
                def prog(pct: int, text: str):
                    ev_queue.put(("progress", (pct, text)))

                health = ensure_server_ready(cfg_snap, progress_cb=prog)
                ev_queue.put(("progress", (90, "正在获取多项目角色模型列表...")))
                m_resp = http_json(cfg_snap["server_url"], "/models", timeout=10.0)
                ev_queue.put(("refresh_done", {"health": health, "models": m_resp}))
            except Exception as exc:
                ev_queue.put(("refresh_fail", str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    def start_unload_async() -> None:
        if state["busy"]:
            return
        sync_cfg_from_ui()
        cfg_snap = dict(cfg)
        set_busy(True, "正在释放 GPU 显存...", 50)

        def worker():
            try:
                resp = http_json(cfg_snap["server_url"], "/unload", payload={}, timeout=15.0)
                health = http_json(cfg_snap["server_url"], "/health", timeout=3.0)
                ev_queue.put(("unload_done", {"resp": resp, "health": health}))
            except Exception as exc:
                ev_queue.put(("unload_fail", str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    def start_rvc_batch_async() -> None:
        if state["busy"]:
            return
        sync_cfg_from_ui()
        model_proj, role = current_project_and_role()
        if not role:
            log("错误：请先刷新并选择角色模型。")
            return
        if not role.get("has_rvc"):
            log(f"错误：角色 {role['label']} 没有可用的 RVC 音色模型。")
            return

        clips = refresh_selection()
        if not clips:
            log("错误：当前时间线未选中任何音频片段（或链接音频）。")
            return

        try:
            project, timeline, media_pool = get_active_context(resolve_obj)
            proj_name = project.GetName()
            tl_name = timeline.GetName()
        except Exception as exc:
            log(f"获取工程上下文失败：{exc}")
            return

        # Pre-render compound/retimed clips on main thread if needed
        prepared_jobs: List[Dict[str, Any]] = []
        tmp_fallback_dir = tempfile.mkdtemp(prefix="resolve_rvc_fallback_")
        for c in clips:
            job = dict(c)
            if not (c["has_direct_file"] and not c["is_retimed"]):
                log(f"检测到复合/变速片段 {c['name']}，正在由达芬奇渲染临时音轨...")
                try:
                    rendered = render_clip_audio_fallback(project, timeline, c, tmp_fallback_dir)
                    job["fallback_wav"] = rendered
                except Exception as exc:
                    log(f"兜底渲染失败 ({c['name']}): {exc}")
                    job["fallback_error"] = str(exc)
            prepared_jobs.append(job)

        params = {
            "cfg": dict(cfg),
            "model_project": model_proj,
            "role": dict(role),
            "pitch": int(itm["SpinPitch"].Value),
            "index_rate": float(itm["SpinIndexRate"].Value),
            "protect": float(itm["SpinProtect"].Value),
            "rms_mix": float(itm["SpinRMS"].Value),
            "f0_method": str(itm["ComboF0"].CurrentText or "rmvpe"),
            "mute_orig": bool(itm["ChkMuteOrig"].Checked),
            "add_fades": bool(itm["ChkAddFades"].Checked),
            "proj_name": proj_name,
            "tl_name": tl_name,
        }
        state["active_task"] = {
            "kind": "rvc",
            "project": project,
            "timeline": timeline,
            "media_pool": media_pool,
            "params": params,
            "ok_count": 0,
            "total": len(prepared_jobs),
            "tmp_fallback_dir": tmp_fallback_dir,
        }
        set_busy(True, f"准备转换 {len(prepared_jobs)} 个片段...", 5)

        def worker():
            cfg_s = params["cfg"]
            pitch = params["pitch"]
            pitch_tag = f"p{pitch:+d}".replace("+", "pos").replace("-", "neg")
            try:
                ensure_server_ready(
                    cfg_s,
                    progress_cb=lambda p, m: ev_queue.put(("progress", (min(15, p // 6), m))),
                )
                total = len(prepared_jobs)
                for idx, job in enumerate(prepared_jobs, start=1):
                    base_pct = int(((idx - 1) / total) * 90) + 5
                    step_span = max(5, int(90 / total))
                    if job.get("fallback_error"):
                        ev_queue.put(("log", f"[{idx}/{total}] 跳过 {job['name']}: {job['fallback_error']}"))
                        continue

                    ev_queue.put(
                        ("progress", (base_pct, f"[{idx}/{total}] 正在抽取音频: {job['name']}"))
                    )
                    try:
                        with tempfile.TemporaryDirectory(prefix="resolve_client_rvc_") as tmpdir:
                            seg_wav = os.path.join(tmpdir, "seg.wav")
                            if job.get("fallback_wav"):
                                left_pad, target_dur = local_extract_wav(
                                    cfg_s, job["fallback_wav"], seg_wav, 0.0, None, pad_sec=0.0
                                )
                            else:
                                left_pad, target_dur = local_extract_wav(
                                    cfg_s,
                                    job["file_path"],
                                    seg_wav,
                                    job["src_start"],
                                    job["src_end"],
                                    pad_sec=0.15,
                                )
                            with open(seg_wav, "rb") as f:
                                audio_b64 = base64.b64encode(f.read()).decode("ascii")

                        ev_queue.put(
                            (
                                "progress",
                                (
                                    base_pct + step_span // 3,
                                    f"[{idx}/{total}] AI 音色推理中 ({params['role']['label']}): {job['name']}",
                                ),
                            )
                        )
                        resp = http_json(
                            cfg_s["server_url"],
                            "/rvc/convert",
                            payload={
                                "model_project": params["model_project"],
                                "role": params["role"]["id"],
                                "audio_b64": audio_b64,
                                "left_pad_sec": left_pad,
                                "target_duration_sec": target_dur,
                                "pitch": pitch,
                                "index_rate": params["index_rate"],
                                "volume_envelope": params["rms_mix"],
                                "protect": params["protect"],
                                "f0_method": params["f0_method"],
                                "return_audio": True,
                                "save_on_server": False,
                                "project_name": params["proj_name"],
                                "timeline_name": params["tl_name"],
                                "clip_name": job["name"],
                            },
                            timeout=300.0,
                        )
                        out_b64 = resp.get("audio_b64")
                        if not out_b64:
                            raise RuntimeError("服务端未返回音频数据")

                        local_out = build_local_output_path(
                            cfg_s,
                            params["proj_name"],
                            params["tl_name"],
                            job["name"],
                            f"rvc_{params['role']['id']}_{pitch_tag}",
                        )
                        with open(local_out, "wb") as f:
                            f.write(base64.b64decode(out_b64))

                        ev_queue.put(
                            (
                                "rvc_clip_ready",
                                {
                                    "idx": idx,
                                    "total": total,
                                    "pct": min(95, base_pct + int(step_span * 0.85)),
                                    "job": job,
                                    "local_out": local_out,
                                    "elapsed": resp.get("elapsed"),
                                    "duration": resp.get("duration"),
                                },
                            )
                        )
                    except Exception as exc:
                        ev_queue.put(("log", f"[{idx}/{total}] 处理失败 ({job['name']}): {exc}"))

                health = None
                try:
                    health = http_json(cfg_s["server_url"], "/health", timeout=2.0)
                except Exception:
                    pass
                ev_queue.put(("rvc_batch_done", {"health": health}))
            except Exception as exc:
                ev_queue.put(("job_fatal", str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    def start_gsv_async() -> None:
        if state["busy"]:
            return
        sync_cfg_from_ui()
        model_proj, role = current_project_and_role()
        if not role:
            log("错误：请先刷新并选择角色模型。")
            return
        if not role.get("has_gsv"):
            log(f"错误：角色 {role['label']} 暂无完整的 GPT-SoVITS (.ckpt + .pth) 文字修音模型。")
            return

        target_text = itm["EditTargetText"].PlainText.strip()
        if not target_text:
            log("错误：请输入要合成/修正的目标台词文本。")
            return

        use_clip_ref = bool(itm["ChkUseClipAsRef"].Checked)
        ref_text = itm["EditRefText"].Text.strip()
        if use_clip_ref and not ref_text:
            log("错误：勾选“用当前选中片段做参考”时，必须填写对应的参考文本。")
            return

        try:
            project, timeline, media_pool = get_active_context(resolve_obj)
            proj_name = project.GetName()
            tl_name = timeline.GetName()
        except Exception as exc:
            log(f"获取工程上下文失败：{exc}")
            return

        clips = refresh_selection()
        anchor_clip = clips[0] if clips else None
        if use_clip_ref and not anchor_clip:
            log("错误：未选中任何片段，无法提取参考音频。")
            return

        if anchor_clip:
            rec_frame = anchor_clip["start_frame"]
            orig_item = anchor_clip["item"]
        else:
            rec_frame = timecode_to_frame(timeline, timeline.GetCurrentTimecode())
            orig_item = None

        tmp_fallback_dir = tempfile.mkdtemp(prefix="resolve_gsv_fallback_")
        fallback_ref_wav = None
        if use_clip_ref and anchor_clip and not (
            anchor_clip["has_direct_file"] and not anchor_clip["is_retimed"]
        ):
            log("检测到复合/变速参考片段，正在由达芬奇渲染临时参考音频...")
            try:
                fallback_ref_wav = render_clip_audio_fallback(
                    project, timeline, anchor_clip, tmp_fallback_dir
                )
            except Exception as exc:
                shutil.rmtree(tmp_fallback_dir, ignore_errors=True)
                log(f"参考音频渲染失败：{exc}")
                return

        params = {
            "cfg": dict(cfg),
            "model_project": model_proj,
            "role": dict(role),
            "target_text": target_text,
            "use_clip_ref": use_clip_ref,
            "ref_text": ref_text,
            "speed": float(itm["SpinSpeed"].Value),
            "temperature": float(itm["SpinTemp"].Value),
            "mute_orig": bool(itm["ChkMuteOrig"].Checked) and (orig_item is not None),
            "add_fades": bool(itm["ChkAddFades"].Checked),
            "proj_name": proj_name,
            "tl_name": tl_name,
            "anchor_clip": anchor_clip,
            "fallback_ref_wav": fallback_ref_wav,
        }
        state["active_task"] = {
            "kind": "gsv",
            "project": project,
            "timeline": timeline,
            "media_pool": media_pool,
            "params": params,
            "record_frame": rec_frame,
            "orig_item": orig_item,
            "tmp_fallback_dir": tmp_fallback_dir,
        }
        set_busy(True, f"GPT-SoVITS 合成修音中 ({role['label']})...", 15)

        def worker():
            cfg_s = params["cfg"]
            try:
                ensure_server_ready(
                    cfg_s,
                    progress_cb=lambda p, m: ev_queue.put(("progress", (min(25, p // 4), m))),
                )
                payload: Dict[str, Any] = {
                    "model_project": params["model_project"],
                    "role": params["role"]["id"],
                    "text": params["target_text"],
                    "ref_text": params["ref_text"],
                    "speed": params["speed"],
                    "temperature": params["temperature"],
                    "return_audio": True,
                    "save_on_server": False,
                    "project_name": params["proj_name"],
                    "timeline_name": params["tl_name"],
                    "clip_name": (
                        params["anchor_clip"]["name"] if params["anchor_clip"] else "tts_patch"
                    ),
                }

                if params["use_clip_ref"] and params["anchor_clip"]:
                    ev_queue.put(("progress", (30, "正在裁切选中片段作为情绪参考音频...")))
                    ac = params["anchor_clip"]
                    with tempfile.TemporaryDirectory(prefix="resolve_client_gsv_") as tmpdir:
                        ref_wav = os.path.join(tmpdir, "ref.wav")
                        if params["fallback_ref_wav"]:
                            local_extract_wav(
                                cfg_s, params["fallback_ref_wav"], ref_wav, 0.0, 10.0, pad_sec=0.0
                            )
                        else:
                            s = ac["src_start"]
                            e = ac["src_end"]
                            if e > s and (e - s) > 10.0:
                                e = s + 10.0
                            local_extract_wav(cfg_s, ac["file_path"], ref_wav, s, e, pad_sec=0.0)
                        with open(ref_wav, "rb") as f:
                            payload["ref_audio_b64"] = base64.b64encode(f.read()).decode("ascii")

                ev_queue.put(
                    (
                        "progress",
                        (
                            50,
                            f"GPT-SoVITS 推理合成中 ({params['role']['label']}，首次加载约 15s)...",
                        ),
                    )
                )
                resp = http_json(cfg_s["server_url"], "/gsv/tts", payload=payload, timeout=300.0)
                out_b64 = resp.get("audio_b64")
                if not out_b64:
                    raise RuntimeError("服务端未返回合成音频")

                clip_base = (
                    params["anchor_clip"]["name"] if params["anchor_clip"] else "tts_patch"
                )
                local_out = build_local_output_path(
                    cfg_s,
                    params["proj_name"],
                    params["tl_name"],
                    clip_base,
                    f"gsv_{params['role']['id']}",
                )
                with open(local_out, "wb") as f:
                    f.write(base64.b64decode(out_b64))

                health = None
                try:
                    health = http_json(cfg_s["server_url"], "/health", timeout=2.0)
                except Exception:
                    pass

                ev_queue.put(
                    (
                        "gsv_ready",
                        {
                            "local_out": local_out,
                            "elapsed": resp.get("elapsed"),
                            "duration": resp.get("duration"),
                            "health": health,
                        },
                    )
                )
            except Exception as exc:
                ev_queue.put(("job_fatal", str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    # --- Main-thread UITimer poll loop ---
    poll_timer = ui.Timer({"ID": "PollTimer", "Interval": 150, "SingleShot": False})

    def cleanup_active_task() -> None:
        task = state.get("active_task")
        if task and task.get("tmp_fallback_dir"):
            shutil.rmtree(task["tmp_fallback_dir"], ignore_errors=True)
        state["active_task"] = None

    def on_timeout(ev):
        if ev.get("who") != "PollTimer":
            return

        # Drain all queued events from background threads
        while True:
            try:
                kind, data = ev_queue.get_nowait()
            except queue.Empty:
                break

            if kind == "log":
                log(str(data))

            elif kind == "progress":
                pct, text = data
                state["busy_pct"] = pct
                state["busy_label"] = text
                update_progress_ui(pct, text, show_elapsed=True)

            elif kind == "refresh_done":
                health = data["health"]
                m_resp = data["models"]
                set_server_banner("ok", format_health_banner(health))
                projects = m_resp.get("projects") or []
                state["projects"] = projects
                itm["ComboProject"].Clear()
                for p in projects:
                    itm["ComboProject"].AddItem(p["name"])
                if projects:
                    populate_roles(0)
                    log(
                        f"已连接服务 ({cfg['server_url']}) | GPU: {health.get('device')} | "
                        f"已加载 {len(projects)} 个项目模型库。"
                    )
                else:
                    log("已连接服务，但未发现任何可用角色模型。")
                set_busy(False, "服务已就绪", 100)

            elif kind == "refresh_fail":
                set_server_banner("err", f"● 未连接到服务 ({cfg['server_url']})")
                log(f"连接/启动服务失败：{data}")
                set_busy(False, "连接失败，请检查服务", 0)

            elif kind == "unload_done":
                set_server_banner("ok", format_health_banner(data["health"]))
                log(data["resp"].get("message", "已释放显存"))
                set_busy(False, "显存已释放", 100)

            elif kind == "unload_fail":
                log(f"释放显存失败：{data}")
                set_busy(False, "释放显存失败", 0)

            elif kind == "rvc_clip_ready":
                task = state.get("active_task")
                if task:
                    idx = data["idx"]
                    total = data["total"]
                    job = data["job"]
                    p = task["params"]
                    update_progress_ui(
                        data["pct"], f"[{idx}/{total}] 正在导入并落轨: {job['name']}", True
                    )
                    try:
                        import_and_place_wav(
                            resolve_obj=resolve_obj,
                            media_pool=task["media_pool"],
                            timeline=task["timeline"],
                            wav_path=data["local_out"],
                            record_frame=job["start_frame"],
                            cfg=p["cfg"],
                            orig_item=job["item"],
                            mute_original=p["mute_orig"],
                            add_fades=p["add_fades"],
                        )
                        task["ok_count"] += 1
                        log(
                            f"[{idx}/{total}] 完成 ({data['elapsed']}s, {data['duration']}s) "
                            f"-> 音轨 [{p['cfg']['target_track_name']}] | {Path(data['local_out']).name}"
                        )
                    except Exception as exc:
                        log(f"[{idx}/{total}] 回填时间线失败 ({job['name']}): {exc}")

            elif kind == "rvc_batch_done":
                task = state.get("active_task")
                ok_c = task["ok_count"] if task else 0
                tot = task["total"] if task else 0
                if data.get("health"):
                    set_server_banner("ok", format_health_banner(data["health"]))
                cleanup_active_task()
                log(f"批量音色转换结束：成功 {ok_c}/{tot}。")
                set_busy(False, f"转换完成 ({ok_c}/{tot})", 100 if ok_c == tot else 0)

            elif kind == "gsv_ready":
                task = state.get("active_task")
                if task:
                    p = task["params"]
                    update_progress_ui(92, "正在导入修音并落轨...", True)
                    try:
                        import_and_place_wav(
                            resolve_obj=resolve_obj,
                            media_pool=task["media_pool"],
                            timeline=task["timeline"],
                            wav_path=data["local_out"],
                            record_frame=task["record_frame"],
                            cfg=p["cfg"],
                            orig_item=task["orig_item"],
                            mute_original=p["mute_orig"],
                            add_fades=p["add_fades"],
                        )
                        if data.get("health"):
                            set_server_banner("ok", format_health_banner(data["health"]))
                        log(
                            f"文字修音完成 ({data['elapsed']}s, {data['duration']}s) "
                            f"-> 音轨 [{p['cfg']['target_track_name']}] | {Path(data['local_out']).name}"
                        )
                        set_busy(False, "文字修音已完成并落轨", 100)
                    except Exception as exc:
                        log(f"修音回填时间线失败：{exc}")
                        set_busy(False, "回填失败", 0)
                cleanup_active_task()

            elif kind == "job_fatal":
                cleanup_active_task()
                log(f"任务中断：{data}")
                set_busy(False, "任务出错", 0)

        # Keep live elapsed timer ticking smoothly while busy
        if state["busy"] and state["busy_label"]:
            update_progress_ui(state["busy_pct"], state["busy_label"], show_elapsed=True)

    # --- UI Event Handlers ---
    def on_close(ev):
        try:
            poll_timer.Stop()
        except Exception:
            pass
        cleanup_active_task()
        sync_cfg_from_ui()
        disp.ExitLoop()

    def on_tab_changed(ev):
        itm["ModeStack"].CurrentIndex = int(ev["Index"])

    def on_project_changed(ev):
        populate_roles(int(ev["Index"]))

    def on_role_changed(ev):
        on_role_selected(int(ev["Index"]))

    def on_pitch_preset_changed(ev):
        idx = int(ev["Index"])
        if 0 <= idx < len(PITCH_PRESETS):
            val = PITCH_PRESETS[idx][1]
            if val is not None:
                itm["SpinPitch"].Value = int(val)

    def on_ref_mode_toggled(ev):
        if itm["ChkUseClipAsRef"].Checked:
            itm["EditRefText"].Text = ""
            itm["EditRefText"].PlaceholderText = "请填写当前选中片段里角色说的原句台词..."
        else:
            _, role = current_project_and_role()
            if role:
                itm["EditRefText"].Text = role.get("default_ref_text", "")

    def on_browse_output_dir(ev):
        cur = itm["EditOutputDir"].Text.strip() or DEFAULT_CONFIG["output_dir"]
        if not os.path.isdir(cur):
            parent = str(Path(cur).parent)
            cur = parent if os.path.isdir(parent) else os.path.expanduser("~")
        selected = fu.RequestDir(cur)
        if selected:
            clean_dir = os.path.normpath(str(selected))
            itm["EditOutputDir"].Text = clean_dir
            sync_cfg_from_ui()
            log(f"已更新成品输出目录：{clean_dir}")

    def on_open_output_dir(ev):
        cur = itm["EditOutputDir"].Text.strip() or DEFAULT_CONFIG["output_dir"]
        try:
            Path(cur).mkdir(parents=True, exist_ok=True)
            if os.name == "nt":
                os.startfile(cur)
            else:
                subprocess.Popen(["open", cur])
        except Exception as exc:
            log(f"打开目录失败：{exc}")

    def on_refresh_clicked(ev):
        refresh_selection()
        start_refresh_async()

    def on_read_sel_clicked(ev):
        refresh_selection()

    def on_unload_clicked(ev):
        start_unload_async()

    def on_run_rvc(ev):
        start_rvc_batch_async()

    def on_run_gsv(ev):
        start_gsv_async()

    disp.On.Timeout = on_timeout
    win.On.AIVoiceBridgeWin.Close = on_close
    win.On.ModeTab.CurrentChanged = on_tab_changed
    win.On.ComboProject.CurrentIndexChanged = on_project_changed
    win.On.ComboRole.CurrentIndexChanged = on_role_changed
    win.On.ComboPitchPreset.CurrentIndexChanged = on_pitch_preset_changed
    win.On.ChkUseClipAsRef.Clicked = on_ref_mode_toggled
    win.On.BtnBrowseOut.Clicked = on_browse_output_dir
    win.On.BtnOpenOut.Clicked = on_open_output_dir
    win.On.BtnRefresh.Clicked = on_refresh_clicked
    win.On.BtnReadSel.Clicked = on_read_sel_clicked
    win.On.BtnUnload.Clicked = on_unload_clicked
    win.On.BtnRunRVC.Clicked = on_run_rvc
    win.On.BtnRunGSV.Clicked = on_run_gsv

    win.Show()
    poll_timer.Start()
    refresh_selection()
    start_refresh_async()
    disp.RunLoop()
    try:
        poll_timer.Stop()
    except Exception:
        pass
    win.Hide()


if __name__ == "__main__":
    launch_ui(
        resolve_obj=globals().get("resolve"),
        fusion_obj=globals().get("fusion"),
        bmd_obj=globals().get("bmd"),
    )
