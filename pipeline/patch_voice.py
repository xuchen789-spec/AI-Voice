import argparse
import os
import re
import sys
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
import math


def normalize_abcd_options(text: str) -> str:
    if not text:
        return text

    def _repl(m: re.Match) -> str:
        letter = m.group(1).upper()
        sep = m.group(2) or ""
        after = m.group(3) or ""
        if sep in ("？", "?", "！", "!"):
            return f"{letter}{sep}{after}"
        if sep or after:
            return f"{letter}, {after}"
        return letter

    return re.sub(
        r"(?<![A-Za-z])([A-Da-d])(?![A-Za-z])([、，。：:,.\s？?!！]*)([\u4e00-\u9fff0-9]?)",
        _repl,
        text,
    )

BASE_DIR = Path(os.environ.get("AI_VOICE_BASE") or Path(__file__).resolve().parents[1])
GSV_ROOT = BASE_DIR / "GPT-SoVITS"
sys.path.insert(0, str(GSV_ROOT))
sys.path.insert(0, str(GSV_ROOT / "GPT_SoVITS"))
if GSV_ROOT.is_dir():
    os.chdir(str(GSV_ROOT))

# Optional default reference clips per character id:
# {"role_a": {"wav": "/path/to/ref.wav", "text": "Reference transcript"}}
DEFAULT_REFS: dict[str, dict[str, str]] = {}


def find_latest_weight(folder: Path, prefix: str, suffix: str) -> Path:
    candidates = sorted(
        folder.glob(f"{prefix}*{suffix}"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError(f"No {prefix}*{suffix} weights found in {folder}")
    return candidates[0]


def resample_to_48k(audio: np.ndarray, sr: int) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    # Normalize int16-scale float if needed
    max_abs = float(np.max(np.abs(audio))) if len(audio) else 1.0
    if max_abs > 2.0:
        audio = audio / 32768.0
    if sr == 48000:
        return audio
    g = math.gcd(sr, 48000)
    return resample_poly(audio, 48000 // g, sr // g).astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description="Synthesize patched voiceover line for a trained character at 48kHz WAV.")
    parser.add_argument("--char", required=True, help="Character id (matches weight prefix)")
    parser.add_argument("--text", required=True, help="Corrected Chinese line to synthesize")
    parser.add_argument("--out", required=True, help="Output WAV file path")
    parser.add_argument("--ref-wav", default=None, help="Reference WAV (same emotion)")
    parser.add_argument("--ref-text", default=None, help="Exact text of reference WAV")
    parser.add_argument("--speed", type=float, default=1.0, help="Speed factor (e.g. 0.95 slower, 1.05 faster)")
    parser.add_argument("--temperature", type=float, default=0.8, help="Sampling temperature (lower = steadier)")
    args = parser.parse_args()

    weight_prefix = args.char
    gpt_path = find_latest_weight(GSV_ROOT / "GPT_weights_v2ProPlus", weight_prefix, ".ckpt")
    sovits_path = find_latest_weight(GSV_ROOT / "SoVITS_weights_v2ProPlus", weight_prefix, ".pth")
    default_entry = DEFAULT_REFS.get(args.char, {})
    ref_wav = args.ref_wav or default_entry.get("wav")
    ref_text = args.ref_text or default_entry.get("text")
    if not ref_wav or not ref_text:
        raise ValueError("Please provide --ref-wav and --ref-text (or configure DEFAULT_REFS).")

    print(f"Character : {args.char}")
    print(f"GPT       : {gpt_path.name}")
    print(f"SoVITS    : {sovits_path.name}")
    print(f"Ref WAV   : {ref_wav}")
    print(f"Text      : {args.text}")

    os.environ["version"] = "v2ProPlus"
    from tools.i18n.i18n import I18nAuto
    from GPT_SoVITS.inference_webui import change_gpt_weights, change_sovits_weights, get_tts_wav

    i18n = I18nAuto()
    change_gpt_weights(gpt_path=str(gpt_path))
    # change_sovits_weights is a generator in newer GPT-SoVITS
    res = change_sovits_weights(sovits_path=str(sovits_path))
    if hasattr(res, "__iter__"):
        for _ in res:
            pass

    norm_text = normalize_abcd_options(args.text)
    temp = args.temperature
    top_p = 0.9
    top_k = 15
    if re.search(r"(?<![A-Za-z])[A-Da-d](?![A-Za-z])", norm_text):
        temp = min(temp, 0.6)
        top_p = 0.85
        top_k = 10

    gen = get_tts_wav(
        ref_wav_path=ref_wav,
        prompt_text=normalize_abcd_options(ref_text),
        prompt_language=i18n("中英混合"),
        text=norm_text,
        text_language=i18n("中英混合"),
        top_k=top_k,
        top_p=top_p,
        temperature=temp,
        speed=args.speed,
    )
    results = list(gen)
    if not results:
        raise RuntimeError("No audio returned from GPT-SoVITS")

    sr, audio_data = results[-1]
    audio_48k = resample_to_48k(audio_data, sr)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), audio_48k, 48000, subtype="PCM_24")
    print(f"Saved 48kHz 24-bit WAV ({len(audio_48k)/48000:.2f}s) -> {out_path}")


if __name__ == "__main__":
    main()
