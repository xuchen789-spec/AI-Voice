"""Portable persistent Applio RVC 48kHz worker (stdin/stdout JSON lines).

Relocatable: locates Applio via AI_VOICE_BASE env var or parent directory layout.
"""

from __future__ import annotations

import gc
import json
import os
import sys
import tempfile
import time
import traceback
from pathlib import Path

BASE_DIR = Path(os.environ.get("AI_VOICE_BASE") or Path(__file__).resolve().parents[1])
APPLIO_ROOT = Path(os.environ.get("AI_VOICE_APPLIO_ROOT") or (BASE_DIR / "Applio"))
FFMPEG_BIN_DIR = BASE_DIR / "tools" / "ffmpeg" / "bin"

os.environ.setdefault("HF_HOME", str(BASE_DIR / "cache" / "hf"))
os.environ.setdefault("MODELSCOPE_CACHE", str(BASE_DIR / "cache" / "modelscope"))
if FFMPEG_BIN_DIR.is_dir() and str(FFMPEG_BIN_DIR).lower() not in os.environ.get("PATH", "").lower():
    os.environ["PATH"] = f"{FFMPEG_BIN_DIR};{os.environ.get('PATH', '')}"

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

_PROTO_OUT = sys.stdout
sys.stdout = sys.stderr

sys.path.insert(0, str(APPLIO_ROOT))
os.chdir(str(APPLIO_ROOT))

import soundfile as sf
import torch


def _send(payload: dict) -> None:
    _PROTO_OUT.write(json.dumps(payload, ensure_ascii=False) + "\n")
    _PROTO_OUT.flush()


class RVCRunner:
    def __init__(self) -> None:
        self._vc = None

    def _ensure_vc(self):
        if self._vc is None:
            from rvc.infer.infer import VoiceConverter

            class _ResidentVC(VoiceConverter):
                def cleanup_model(self):
                    pass

                def force_cleanup(self):
                    super().cleanup_model()

            self._vc = _ResidentVC()
        return self._vc

    def convert(self, req: dict) -> dict:
        t0 = time.time()
        in_path = str(req["input_path"])
        out_path = Path(req["out_path"])
        model_path = str(req["model_path"])
        index_path = str(req.get("index_path") or "")
        pitch = int(req.get("pitch", 0))
        index_rate = float(req.get("index_rate", 0.65))
        volume_envelope = float(req.get("volume_envelope", 1.0))
        protect = float(req.get("protect", 0.33))
        f0_method = str(req.get("f0_method", "rmvpe"))

        if not os.path.isfile(in_path):
            raise FileNotFoundError(f"输入音频不存在: {in_path}")
        if not os.path.isfile(model_path):
            raise FileNotFoundError(f"RVC 模型不存在: {model_path}")

        vc = self._ensure_vc()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="wb_rvc_") as tmpdir:
            tmp_out = os.path.join(tmpdir, "out.wav")
            vc.convert_audio(
                audio_input_path=in_path,
                audio_output_path=tmp_out,
                model_path=model_path,
                index_path=index_path,
                pitch=pitch,
                f0_method=f0_method,
                index_rate=index_rate,
                volume_envelope=volume_envelope,
                protect=protect,
                embedder_model="contentvec",
                export_format="WAV",
                resample_sr=48000,
            )
            audio, sr = sf.read(tmp_out, dtype="float32")
            if audio.ndim == 2:
                audio = audio.mean(axis=1)
            sf.write(str(out_path), audio, int(sr), subtype="PCM_24")

        duration = len(audio) / float(sr)
        return {
            "ok": True,
            "output_path": str(out_path),
            "duration": round(duration, 3),
            "sample_rate": int(sr),
            "elapsed": round(time.time() - t0, 2),
        }

    def unload(self) -> None:
        if self._vc is not None:
            try:
                self._vc.force_cleanup()
            except Exception:
                pass
            self._vc = None


def main() -> None:
    runner = RVCRunner()
    _send(
        {
            "ok": True,
            "ready": True,
            "pid": os.getpid(),
            "cuda": bool(torch.cuda.is_available()),
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        }
    )

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            cmd = req.get("cmd")
            if cmd == "ping":
                _send({"ok": True, "pong": True})
            elif cmd == "rvc":
                _send(runner.convert(req))
            elif cmd == "quit":
                runner.unload()
                _send({"ok": True, "bye": True})
                break
            else:
                _send({"ok": False, "error": f"Unknown command: {cmd}"})
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            _send({"ok": False, "error": str(exc)})
        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()


if __name__ == "__main__":
    main()
