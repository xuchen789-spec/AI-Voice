"""Portable persistent GPT-SoVITS v2ProPlus worker (stdin/stdout JSON lines).

Relocatable: locates GPT-SoVITS via AI_VOICE_BASE env var or parent directory layout.
Includes:
  - Chinese numeral normalization before LangSegmenter (prevents "one/five/twenty" leaks)
  - Structured A/B/C/D quiz detection + hybrid studio-letter splicing (zero buzz/noise on A/B/C/D)
  - Auto pure-Chinese quiz studio reference selection (refs/quiz_cn.wav) when available
"""

from __future__ import annotations

import gc
import json
import math
import os
import re
import sys
import time
import traceback
from pathlib import Path

BASE_DIR = Path(os.environ.get("AI_VOICE_BASE") or Path(__file__).resolve().parents[1])
GSV_ROOT = Path(os.environ.get("AI_VOICE_GSV_ROOT") or (BASE_DIR / "GPT-SoVITS"))
if not GSV_ROOT.is_dir() and (BASE_DIR.parent / "GPT-SoVITS").is_dir():
    GSV_ROOT = BASE_DIR.parent / "GPT-SoVITS"
FFMPEG_BIN_DIR = BASE_DIR / "tools" / "ffmpeg" / "bin"
if not FFMPEG_BIN_DIR.is_dir() and (BASE_DIR.parent / "tools" / "ffmpeg" / "bin").is_dir():
    FFMPEG_BIN_DIR = BASE_DIR.parent / "tools" / "ffmpeg" / "bin"

os.environ.setdefault("HF_HOME", str(BASE_DIR / "cache" / "hf"))
os.environ.setdefault("MODELSCOPE_CACHE", str(BASE_DIR / "cache" / "modelscope"))
os.environ["version"] = "v2ProPlus"

if FFMPEG_BIN_DIR.is_dir() and str(FFMPEG_BIN_DIR).lower() not in os.environ.get("PATH", "").lower():
    os.environ["PATH"] = f"{FFMPEG_BIN_DIR};{os.environ.get('PATH', '')}"

_PROTO_OUT = sys.stdout
sys.stdout = sys.stderr

sys.path.insert(0, str(GSV_ROOT))
sys.path.insert(0, str(GSV_ROOT / "GPT_SoVITS"))
os.chdir(str(GSV_ROOT))

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

try:
    import cn2an as _cn2an
except Exception:
    _cn2an = None


def _send(payload: dict) -> None:
    _PROTO_OUT.write(json.dumps(payload, ensure_ascii=False) + "\n")
    _PROTO_OUT.flush()


def _an2cn_safe(num_str: str) -> str:
    if _cn2an is None:
        return num_str
    try:
        return str(_cn2an.an2cn(num_str))
    except Exception:
        return num_str


def _normalize_chinese_numbers(text: str) -> str:
    """Convert Arabic numbers, percentages & ranges into Chinese numerals before LangSegmenter.
    Prevents ASCII ', 1' / ', 5' / ', 20' from being grouped as English ('one/five/twenty').
    """
    if not text or _cn2an is None:
        return text
    # Percentages like 50% or 12.5%
    text = re.sub(
        r"(?<![A-Za-z])(\d+(?:\.\d+)?)%",
        lambda m: "百分之" + _an2cn_safe(m.group(1)),
        text,
    )
    # Numeric ranges like 1-2 / 1~2 / 1—2 / 20至30
    text = re.sub(r"(?<![A-Za-z])(\d+(?:\.\d+)?)\s*[-~—–至]\s*(\d+(?:\.\d+)?)(?![A-Za-z])", r"\1到\2", text)
    # Standalone integers / decimals not attached to ASCII letters (keeps EP01/H2O intact)
    text = re.sub(
        r"(?<![A-Za-z])(\d+(?:\.\d+)?)(?![A-Za-z])",
        lambda m: _an2cn_safe(m.group(1)),
        text,
    )
    # 「2秒」读作「两秒」更口语（cn2an 默认转成「二秒」）
    text = re.sub(r"(?<!十)二秒", "两秒", text)
    # 量词前的「二」改「两」：2种→二种→两种（第二种/十二种 不动）
    text = re.sub(r"(?<![第十百千万])二(?=[种个只条张位名份类样件次组])", "两", text)
    return text


# 生僻字读音替换表：GPT-SoVITS 中文前端会把 CJK 扩展 A 区（U+3400–U+4DBF）的整字丢掉
# （叶䗛 U+45DB → 只念「叶」），这里换成同音常用字，只作用于 TTS 输入；
# 台词、字幕、原表仍保留原字。新遇到的生僻字照此加一行即可。
RARE_READ = {
    "䗛": "修",   # 叶䗛 yè xiū
}

# 多音字词组读音表：某些词组里 g2pw 会选错读音，这里用同音字改写 TTS 输入，
# 只影响发音，台词/字幕/原表仍保留原字。按「词组 → 同音写法」加行即可。
PHRASE_READ = {
    "腿长在": "腿掌在",   # 长 zhǎng（生长）
    "腿长得": "腿掌得",   # 长 zhǎng（生长）
    "长满": "掌满",       # 长 zhǎng
    "洞穴": "洞学",       # 洞穴 xué（g2pw 易误作 xue4）
    "暴晒": "爆晒",       # 暴晒 bào（g2pw 易误作 pu4）
    "划不动": "滑不动",   # 划 huá（g2pw 易误作 hua4）
    "请转动": "请赚动",   # 转 zhuàn
    "有蹼": "有普",       # 蹼 pǔ（g2pw 易误作 pu2）
    "哇，是": "哇！是",   # 句首感叹词单独成句、收短
    "跑得": "跑的",       # 得 de 轻声（避免被读成 dé）
    "“朝”": "“招”",     # “朝”读 zhāo（引号内易误作 cháo）
    "PET": "批衣梯",      # 字母词按中文近似音连读，避免英文段断开/读糊
    "PP": "批批",         # 同上
    "一日还": "一日环",   # 韵脚读 huán
    "活动": "活洞",       # 活动的动读 dòng 四声（避免合成成轻声）
}

# 字母词读音：AI 若按英文段交给 LangSegmenter，会在前插入逗号并切到独立 en 段，
# 造成中英音色断层/明显处理痕迹。因此先用 _has_ai_token() 触发 quiz_ai.wav 真人参考音锚定，
# 再在送入 GSV 前把目标文本中的 AI 转为纯中文近似读音「诶埃」（ēi āi），走纯中文连续合成。
AI_READ = "诶埃"   # ēi āi ≈ 字母 A I（I 读一声，配合 quiz_ai.wav 锚定）


def _normalize_ai_tokens(text: str) -> str:
    """Normalize standalone 'ai' / 'Ai' / 'A.I.' / 'A·I' to uppercase 'AI' without affecting English words."""
    if not text:
        return text
    return re.sub(r"(?<![A-Za-z])(?:[Aa]\s*[\.·]\s*[Ii]|[Aa][Ii])(?![A-Za-z])", "AI", text)


def _has_ai_token(text: str) -> bool:
    return bool(re.search(r"(?<![A-Za-z])AI(?![A-Za-z])", text or ""))


def _replace_ai_for_tts(text: str) -> str:
    """Replace standalone 'AI' with pure-Chinese phonetic 'AI_READ' right before TTS synthesis."""
    if not text:
        return text
    return re.sub(r"(?<![A-Za-z])AI(?![A-Za-z])", AI_READ, text)


def _apply_rare_read(text: str) -> str:
    if not text:
        return text
    text = _normalize_ai_tokens(text)
    for src, dst in PHRASE_READ.items():
        if src.isascii():
            text = re.sub(rf"(?<![A-Za-z]){re.escape(src)}(?![A-Za-z])", dst, text)
        elif src in text:
            text = text.replace(src, dst)
    for src, dst in RARE_READ.items():
        if src in text:
            text = text.replace(src, dst)
    miss = [c for c in set(re.findall(r"[\u3400-\u4dbf]", text)) if c not in RARE_READ]
    if miss:
        print(f"[warn] 未登记读音的生僻字会被前端丢掉: {''.join(miss)}", flush=True)
    return text


def _normalize_abcd_options(text: str) -> str:
    """Normalize standalone A/B/C/D options for pure-TTS fallback:
    - Convert Arabic digits to Chinese numerals first
    - Collapse newlines before A/B/C/D options so options do not cold-start in 'en'
    - Insert Chinese comma before B/C/D when preceded by Chinese + whitespace
    - Ensure uppercase A-D followed by ASCII ', ' pause
    """
    if not text:
        return text

    text = _apply_rare_read(_normalize_chinese_numbers(text))
    text = re.sub(r"[\r\n]+\s*(?=[A-Da-d](?![A-Za-z]))", " ", text)
    text = re.sub(r"([\u4e00-\u9fff])\s+(?=[A-Da-d](?![A-Za-z]))", r"\1，", text)

    def _repl(m: re.Match) -> str:
        letter = m.group(1).upper()
        sep = m.group(2) or ""
        after = m.group(3) or ""
        if sep in ("？", "?", "！", "!"):
            return f"{letter}{sep}{after}"
        if sep or after:
            return f"{letter}, {after}"
        return letter

    pattern = re.compile(r"(?<![A-Za-z])([A-Da-d])(?![A-Za-z])([、，。：:,.\s？?!！]*)([\u4e00-\u9fff]?)")
    return pattern.sub(_repl, text)


def _parse_quiz_options(text: str) -> tuple[str, list[tuple[str, str]]] | None:
    """Detect structured sequential A/B[/C[/D]] quiz options.
    Returns (stem, [(letter, option_text), ...]) or None if not a structured option list.
    """
    norm = _normalize_chinese_numbers(text or "").strip()
    if not norm:
        return None
    marker_re = re.compile(
        r"(?:(?<=^)|(?<=[\s，。！？；：、\r\n]))([A-Da-d])(?:[、，。：:,.\s]+|(?=[\u4e00-\u9fff]))"
    )
    matches = list(marker_re.finditer(norm))
    letters_found = [m.group(1).upper() for m in matches]
    if "A" not in letters_found or "B" not in letters_found:
        return None
    order = {"A": 0, "B": 1, "C": 2, "D": 3}
    start_idx = next((i for i, l in enumerate(letters_found) if l == "A"), None)
    if start_idx is None:
        return None
    seq = [matches[start_idx]]
    for m in matches[start_idx + 1 :]:
        if order[m.group(1).upper()] == order[seq[-1].group(1).upper()] + 1:
            seq.append(m)
    if len(seq) < 2:
        return None

    stem = norm[: seq[0].start()].strip()
    opts: list[tuple[str, str]] = []
    for i, m in enumerate(seq):
        end = seq[i + 1].start() if i + 1 < len(seq) else len(norm)
        opt = norm[m.end() : end].strip(" \t\r\n，、。；;")
        if not opt:
            return None
        opts.append((m.group(1).upper(), opt))
    return stem, opts


def _split_sentences(text: str) -> list[str]:
    """按中文句末标点切句，保留标点。"""
    return [s.strip() for s in re.findall(r"[^。！？!?]+[。！？!?]?", text or "") if s.strip()]


def _split_clauses(text: str, long_len: int = 16) -> list[str]:
    """按句切分；单句过长且带逗号时再按逗号拆小句（长句一口气合成容易吞尾）。"""
    out: list[str] = []
    optionish = bool(re.search(r"(?<![A-Za-z])[A-D][，,、.:：]", text or ""))
    for s in _split_sentences(text):
        if not optionish and len(s) > long_len and "，" in s:
            parts = [p for p in re.split(r"(?<=，)", s) if p.strip()]
            merged: list[str] = []
            for p in parts:
                if merged and len(merged[-1]) < 7:
                    merged[-1] += p
                else:
                    merged.append(p)
            out.extend(merged)
        else:
            out.append(s)
    return out


def _speech_seconds(text: str, speed: float = 1.0) -> float:
    """按中文口播语速粗估这句话应该读多久（去掉标点/选项字母后按 4.6 字每秒）。"""
    n = len(re.sub(r"[\s，。！？、；：,.!?;:…—“”‘’（）()【】\[\]A-Da-d]", "", text or ""))
    if not n:
        return 0.0
    return n / 4.6 / max(float(speed or 1.0), 0.5)


def _too_short(wav: "np.ndarray", text: str, speed: float = 1.0, ratio: float = 0.78) -> bool:
    """生成音频明显短于该文本应有长度 → 判定被提前截断（模型常在「？」处收尾）。"""
    exp = _speech_seconds(text, speed)
    if not exp or wav is None or not len(wav):
        return False
    return (len(wav) / 48000.0) < exp * ratio


def _find_studio_letters(ref_wav: str, explicit_dir: str | None = None) -> dict[str, Path]:
    candidates: list[Path] = []
    if explicit_dir:
        candidates.append(Path(explicit_dir))
    ref_p = Path(ref_wav)
    # Standard role layout: <role_dir>/refs/<ref>.wav -> <role_dir>/letters/A..D.wav
    candidates.append(ref_p.parent.parent / "letters")
    for d in candidates:
        if d.is_dir():
            found: dict[str, Path] = {}
            for p in d.glob("*.wav"):
                k = p.stem.strip().upper()
                if len(k) == 1 and k.isalpha():
                    found[k] = p
            if found:
                return found
    return {}


def _find_quiz_cn_ref(ref_wav: str) -> tuple[str, str] | None:
    refs_dir = Path(ref_wav).parent
    wav_p = refs_dir / "quiz_cn.wav"
    txt_p = refs_dir / "quiz_cn.txt"
    if wav_p.is_file() and txt_p.is_file():
        txt = txt_p.read_text(encoding="utf-8-sig").strip()
        if txt:
            return str(wav_p), txt
    return None


def _find_quiz_ai_ref(ref_wav: str) -> tuple[str, str] | None:
    refs_dir = Path(ref_wav).parent
    wav_p = refs_dir / "quiz_ai.wav"
    txt_p = refs_dir / "quiz_ai.txt"
    if wav_p.is_file() and txt_p.is_file():
        txt = txt_p.read_text(encoding="utf-8-sig").strip()
        if txt:
            return str(wav_p), txt
    return None


def _detect_lang(text: str, explicit: str | None = None) -> str:
    if explicit:
        return explicit
    if re.search(r"[A-Za-z]", text or ""):
        return "中英混合"
    return "中文"


def _resample_to_48k(audio: np.ndarray, sr: int) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    max_abs = float(np.max(np.abs(audio))) if len(audio) else 1.0
    if max_abs > 2.0:
        audio = audio / 32768.0
    if sr == 48000:
        return audio
    g = math.gcd(sr, 48000)
    return resample_poly(audio, 48000 // g, sr // g).astype(np.float32)


def _trim_silence(wav: np.ndarray, sr: int = 48000, db_thresh: float = -38.0, pad_ms: float = 25.0) -> np.ndarray:
    if len(wav) == 0:
        return wav
    peak = float(np.max(np.abs(wav)))
    if peak < 1e-6:
        return wav
    idx = np.where(np.abs(wav) > peak * (10.0 ** (db_thresh / 20.0)))[0]
    if len(idx) == 0:
        return wav
    pad = int(sr * pad_ms / 1000.0)
    return wav[max(0, int(idx[0]) - pad) : min(len(wav), int(idx[-1]) + pad)]


def _active_rms(wav: np.ndarray, db_floor: float = -35.0) -> float:
    if len(wav) == 0:
        return 1e-4
    peak = float(np.max(np.abs(wav)))
    if peak < 1e-6:
        return 1e-4
    mask = np.abs(wav) > peak * (10.0 ** (db_floor / 20.0))
    if np.sum(mask) < 100:
        return float(np.sqrt(np.mean(wav ** 2))) + 1e-6
    return float(np.sqrt(np.mean(wav[mask] ** 2))) + 1e-6


def _apply_fade(wav: np.ndarray, sr: int = 48000, fade_ms: float = 8.0) -> np.ndarray:
    wav = wav.copy()
    n = min(int(sr * fade_ms / 1000.0), len(wav) // 4)
    if n > 1:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0, math.pi, n, dtype=np.float32)))
        wav[:n] *= ramp
        wav[-n:] *= ramp[::-1]
    return wav


def _split_by_silence(wav: np.ndarray, expected_n: int, sr: int = 48000) -> list[np.ndarray] | None:
    """Split a single-pass option-list waveform into exactly expected_n speech segments."""
    if len(wav) == 0 or expected_n < 2:
        return None
    peak = float(np.max(np.abs(wav)))
    if peak < 1e-5:
        return None
    hop = int(sr * 0.01)  # 10ms frames
    n_frames = len(wav) // hop
    if n_frames < 10:
        return None
    frames = wav[: n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    voiced = rms > peak * (10.0 ** (-34.0 / 20.0))
    voiced_idx = np.where(voiced)[0]
    if len(voiced_idx) == 0:
        return None
    first_v, last_v = int(voiced_idx[0]), int(voiced_idx[-1])

    gaps: list[tuple[int, int, int]] = []
    in_gap = False
    g_start = 0
    for f in range(first_v, last_v + 1):
        if not voiced[f] and not in_gap:
            in_gap = True
            g_start = f
        elif voiced[f] and in_gap:
            in_gap = False
            g_len = f - g_start
            if g_len >= 12:  # >= 120ms silence
                gaps.append((g_len, g_start, f))

    if len(gaps) < expected_n - 1:
        return None

    top_gaps = sorted(sorted(gaps, key=lambda x: x[0], reverse=True)[: expected_n - 1], key=lambda x: x[1])
    cut_samples = [int(((g[1] + g[2]) / 2.0) * hop) for g in top_gaps]
    bounds = [max(0, (first_v - 3) * hop)] + cut_samples + [min(len(wav), (last_v + 4) * hop)]

    chunks: list[np.ndarray] = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        c = _trim_silence(wav[a:b], sr=sr, db_thresh=-38.0, pad_ms=25.0)
        if len(c) < int(sr * 0.12):
            return None
        chunks.append(_apply_fade(c, sr=sr))
    return chunks


class GSVRunner:
    def __init__(self) -> None:
        self._initialized = False
        self._i18n = None
        self._change_gpt = None
        self._change_sovits = None
        self._get_tts_wav = None
        self._loaded_gpt: str | None = None
        self._loaded_sovits: str | None = None

    def _ensure_imports(self) -> None:
        if self._initialized:
            return
        from tools.i18n.i18n import I18nAuto
        from GPT_SoVITS.inference_webui import (
            change_gpt_weights,
            change_sovits_weights,
            get_tts_wav,
        )

        self._i18n = I18nAuto()
        self._change_gpt = change_gpt_weights
        self._change_sovits = change_sovits_weights
        self._get_tts_wav = get_tts_wav
        self._initialized = True

    def _run_gsv(
        self,
        ref_wav: str,
        ref_text: str,
        text: str,
        prompt_lang: str,
        text_lang: str,
        top_k: int,
        top_p: float,
        temperature: float,
        speed: float,
        how_to_cut: str = "凑四句一切",
    ) -> np.ndarray:
        gen = self._get_tts_wav(
            ref_wav_path=ref_wav,
            prompt_text=ref_text,
            prompt_language=self._i18n(prompt_lang),
            text=text,
            text_language=self._i18n(text_lang),
            how_to_cut=self._i18n(how_to_cut),
            top_k=top_k,
            top_p=top_p,
            temperature=temperature,
            speed=speed,
        )
        results = list(gen)
        if not results:
            raise RuntimeError("GPT-SoVITS 未返回音频数据")
        sr, audio_data = results[-1]
        return _resample_to_48k(audio_data, int(sr))

    def _respeak_by_sentence(
        self,
        text: str,
        ref_wav: str,
        ref_text: str,
        prompt_lang: str,
        top_k: int,
        top_p: float,
        temperature: float,
        speed: float,
        sr: int = 48000,
    ) -> np.ndarray | None:
        """整段合成被提前收尾时的兜底：拆成两段（优先按句/小句，其次按逗号折半）分别合成再拼回去。"""
        chunks = _split_clauses(text)
        if len(chunks) < 2:
            # 一整句但被截断（常见于长句里连用逗号）→ 按逗号折半
            pieces = [p for p in re.split(r"(?<=[，、；,;])", text or "") if p.strip()]
            if len(pieces) < 2:
                return None
            total = sum(len(p) for p in pieces)
            chunks, cur = [], ""
            for p in pieces:
                cur += p
                if len(cur) >= total / 2 and len(chunks) < 1:
                    chunks.append(cur)
                    cur = ""
            if cur:
                chunks.append(cur)
            if len(chunks) < 2:
                return None
        parts: list[np.ndarray] = []
        for s in chunks:
            w = self._run_gsv(
                ref_wav=ref_wav,
                ref_text=ref_text,
                text=s,
                prompt_lang=prompt_lang,
                text_lang=_detect_lang(s),
                top_k=top_k,
                top_p=top_p,
                temperature=temperature,
                speed=speed,
                how_to_cut="不切",
            )
            parts.append(_apply_fade(_trim_silence(w, sr=sr, db_thresh=-40.0, pad_ms=28.0), sr=sr))
            parts.append(np.zeros(int(sr * 0.22), dtype=np.float32))
        return np.concatenate(parts[:-1]) if parts else None

    def _synthesize_quiz_hybrid(
        self,
        stem: str,
        opts: list[tuple[str, str]],
        studio_letters: dict[str, Path],
        ref_wav: str,
        ref_text: str,
        speed: float,
        temperature: float,
        top_p: float,
        top_k: int,
    ) -> np.ndarray:
        sr = 48000
        # Prefer pure-Chinese quiz studio ref (same mic/energy as studio A/B/C/D clips),
        # and automatically anchor on studio 'AI' ref (quiz_ai.wav) for any segment containing 'AI'.
        quiz_cn = _find_quiz_cn_ref(ref_wav)
        quiz_ai = _find_quiz_ai_ref(ref_wav)
        if quiz_cn is not None:
            cn_ref_wav, cn_ref_text = quiz_cn
        else:
            cn_ref_wav, cn_ref_text = ref_wav, _normalize_abcd_options(ref_text)
        ai_ref_wav, ai_ref_text = quiz_ai if quiz_ai is not None else (cn_ref_wav, cn_ref_text)

        stem_has_ai = _has_ai_token(stem)
        stem_ref_wav, stem_ref_text = (ai_ref_wav, ai_ref_text) if stem_has_ai else (cn_ref_wav, cn_ref_text)
        stem_prompt_lang = _detect_lang(stem_ref_text)

        stem_temp = min(temperature, 0.50 if stem_has_ai else 0.55)
        stem_top_p = min(top_p, 0.80 if stem_has_ai else 0.85)
        stem_top_k = min(top_k, 8 if stem_has_ai else 10)

        stem_wav: np.ndarray | None = None
        if stem:
            s_txt = _replace_ai_for_tts(stem if stem[-1] in "。！？?!" else (stem + "。"))
            # 模型会把「？」当成本句结束（EOS），后面的话直接不念。
            # 所以题干只要不止一句（含长句按逗号拆出的小句），就按句合成再拼，别指望一次读完。
            if len(_split_clauses(s_txt)) >= 2:
                stem_wav = self._respeak_by_sentence(
                    s_txt, stem_ref_wav, stem_ref_text, stem_prompt_lang,
                    stem_top_k, stem_top_p, stem_temp, speed, sr)
            if stem_wav is None:
                raw_stem = self._run_gsv(
                    ref_wav=stem_ref_wav,
                    ref_text=stem_ref_text,
                    text=s_txt,
                    prompt_lang=stem_prompt_lang,
                    text_lang=_detect_lang(s_txt),
                    top_k=stem_top_k,
                    top_p=stem_top_p,
                    temperature=stem_temp,
                    speed=speed,
                    how_to_cut="凑四句一切",
                )
                stem_wav = _apply_fade(_trim_silence(raw_stem, sr=sr, db_thresh=-40.0, pad_ms=30.0), sr=sr)
                if _too_short(stem_wav, s_txt, speed):
                    fixed = self._respeak_by_sentence(
                        s_txt, stem_ref_wav, stem_ref_text, stem_prompt_lang,
                        stem_top_k, stem_top_p, stem_temp, speed, sr)
                    if fixed is not None and len(fixed) > len(stem_wav):
                        stem_wav = fixed

        # Single-pass option synthesis separated by '。' preserves AR context for 1-2 char options
        opts_has_ai = any(_has_ai_token(o) for _, o in opts)
        opt_ref_wav, opt_ref_text = (ai_ref_wav, ai_ref_text) if opts_has_ai else (cn_ref_wav, cn_ref_text)
        opt_prompt_lang = _detect_lang(opt_ref_text)

        can_batch = all(len(o) >= 2 and not re.search(r"[。！？?!，,；;]", o) for _, o in opts)
        opt_wavs: list[np.ndarray] | None = None
        if can_batch:
            joined = _replace_ai_for_tts("。".join(o for _, o in opts) + "。")
            batch_wav = self._run_gsv(
                ref_wav=opt_ref_wav,
                ref_text=opt_ref_text,
                text=joined,
                prompt_lang=opt_prompt_lang,
                text_lang=_detect_lang(joined),
                top_k=min(top_k, 8),
                top_p=min(top_p, 0.80),
                temperature=min(temperature, 0.45),
                speed=speed,
                how_to_cut="不切",
            )
            opt_wavs = _split_by_silence(batch_wav, len(opts), sr=sr)
            if opt_wavs is not None and any(
                _too_short(w, o, speed, ratio=0.55) for (_, o), w in zip(opts, opt_wavs)
            ):
                opt_wavs = None   # 批次被截断（只读到 A、B/C 没读）→ 退回逐条合成

        if opt_wavs is None:
            opt_wavs = []
            for _, o in opts:
                # 单字选项优先用同角色录音里截好的清晰单字（如 quiz_abc 参考里现成的「根」），
                # 单字独立合成的声调容易飘（把一声读成二声）。
                if len(o) == 1:
                    char_wav = Path(cn_ref_wav).parent.parent / "chars" / f"{o}.wav"
                    if char_wav.is_file():
                        cw, csr = sf.read(str(char_wav), dtype="float32")
                        cw = _resample_to_48k(cw, int(csr))
                        opt_wavs.append(_apply_fade(_trim_silence(cw, sr=sr, db_thresh=-42.0, pad_ms=24.0), sr=sr))
                        continue
                o_ref_w, o_ref_t = (ai_ref_wav, ai_ref_text) if _has_ai_token(o) else (cn_ref_wav, cn_ref_text)
                t = _replace_ai_for_tts(o if o[-1] in "。！？?!" else (o + "。"))
                w = self._run_gsv(
                    ref_wav=o_ref_w,
                    ref_text=o_ref_t,
                    text=t,
                    prompt_lang=_detect_lang(o_ref_t),
                    text_lang=_detect_lang(t),
                    top_k=min(top_k, 6),
                    top_p=min(top_p, 0.80),
                    temperature=min(temperature, 0.35),
                    speed=speed,
                    how_to_cut="不切",
                )
                opt_wavs.append(_apply_fade(_trim_silence(w, sr=sr, db_thresh=-40.0, pad_ms=28.0), sr=sr))

        rms_vals = [_active_rms(w) for w in opt_wavs]
        if stem_wav is not None:
            rms_vals.append(_active_rms(stem_wav))
        target_rms = float(np.median(rms_vals)) if rms_vals else 0.1
        # 偏轻的选项抬到中位能量，保证清晰度（单字选项常见偏轻）
        for i, w in enumerate(opt_wavs):
            r = _active_rms(w)
            if r < target_rms * 0.85:
                gain = min(max(target_rms / r, 1.0), 1.9)
                opt_wavs[i] = np.clip(w * gain, -0.99, 0.99)

        pace = 1.0 / max(speed, 0.5)
        gap_after_stem = int(sr * 0.44 * pace)
        gap_between_opts = int(sr * 0.40 * pace)
        gap_after_letter = int(sr * 0.22 * pace)

        parts: list[np.ndarray] = [np.zeros(int(sr * 0.05), dtype=np.float32)]
        if stem_wav is not None:
            parts.append(stem_wav)

        for idx, ((letter, _), ow) in enumerate(zip(opts, opt_wavs)):
            lw, lsr = sf.read(str(studio_letters[letter]), dtype="float32")
            lw = _apply_fade(_trim_silence(_resample_to_48k(lw, int(lsr)), sr=sr, db_thresh=-42.0, pad_ms=20.0), sr=sr)
            gain = min(max(target_rms / _active_rms(lw), 0.55), 1.65)
            lw = np.clip(lw * gain, -0.98, 0.98)

            if idx == 0 and stem_wav is not None:
                parts.append(np.zeros(gap_after_stem, dtype=np.float32))
            elif idx > 0:
                parts.append(np.zeros(gap_between_opts, dtype=np.float32))

            parts.append(lw)
            parts.append(np.zeros(gap_after_letter, dtype=np.float32))
            parts.append(ow)

        parts.append(np.zeros(int(sr * 0.10), dtype=np.float32))
        return np.concatenate(parts)

    def synthesize(self, req: dict) -> dict:
        t0 = time.time()
        self._ensure_imports()

        gpt_path = str(req["gpt_path"])
        sovits_path = str(req["sovits_path"])
        ref_wav = str(req["ref_wav"])
        raw_ref_text = str(req["ref_text"]).strip()
        raw_text = _apply_rare_read(str(req["text"]).strip())
        out_path = Path(req["out_path"])
        speed = float(req.get("speed", 1.0))
        temperature = float(req.get("temperature", 0.8))
        top_p = float(req.get("top_p", 0.9))
        top_k = int(req.get("top_k", 15))
        explicit_letters_dir = req.get("letters_dir")

        if not raw_text:
            raise ValueError("待合成台词文本不能为空")
        if not os.path.isfile(ref_wav):
            raise FileNotFoundError(f"参考音频不存在: {ref_wav}")

        if self._loaded_gpt != gpt_path:
            self._change_gpt(gpt_path=gpt_path)
            self._loaded_gpt = gpt_path

        if self._loaded_sovits != sovits_path:
            res = self._change_sovits(sovits_path=sovits_path)
            if hasattr(res, "__iter__"):
                for _ in res:
                    pass
            self._loaded_sovits = sovits_path

        mode = "standard"
        parsed_quiz = _parse_quiz_options(raw_text)
        studio_letters = _find_studio_letters(ref_wav, explicit_letters_dir) if parsed_quiz else {}

        if parsed_quiz is not None and all(letter in studio_letters for letter, _ in parsed_quiz[1]):
            stem, opts = parsed_quiz
            audio_48k = self._synthesize_quiz_hybrid(
                stem=stem,
                opts=opts,
                studio_letters=studio_letters,
                ref_wav=ref_wav,
                ref_text=raw_ref_text,
                speed=speed,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
            )
            mode = "quiz_hybrid_studio"
        else:
            # If target text contains 'AI', prefer studio quiz_ai ref for rock-solid 'EY1 AY1' conditioning;
            # otherwise if pure Chinese and caller passed quiz_abc ref, prefer pure-Chinese quiz_cn ref.
            use_ref_wav = ref_wav
            use_ref_text = raw_ref_text
            has_ai = _has_ai_token(raw_text)
            if has_ai and not _has_ai_token(raw_ref_text):
                quiz_ai = _find_quiz_ai_ref(ref_wav)
                if quiz_ai is not None:
                    use_ref_wav, use_ref_text = quiz_ai
            elif not re.search(r"[A-Za-z]", raw_text) and "quiz_abc" in Path(ref_wav).stem.lower():
                quiz_cn = _find_quiz_cn_ref(ref_wav)
                if quiz_cn is not None:
                    use_ref_wav, use_ref_text = quiz_cn

            ref_text = _normalize_abcd_options(use_ref_text)
            text = _replace_ai_for_tts(_normalize_abcd_options(raw_text))
            if has_ai:
                temperature = min(temperature, 0.50)
                top_p = min(top_p, 0.80)
                top_k = min(top_k, 8)
            elif re.search(r"(?<![A-Za-z])[A-Da-d](?![A-Za-z])", text):
                temperature = min(temperature, 0.55)
                top_p = min(top_p, 0.85)
                top_k = min(top_k, 10)
            prompt_lang = _detect_lang(ref_text, req.get("prompt_language"))
            text_lang = _detect_lang(text, req.get("text_language"))

            audio_48k = None
            if len(_split_clauses(text)) >= 2:
                # 题干+解析/多句长文：按句（过长的再按逗号拆小句）分别合成再拼
                audio_48k = self._respeak_by_sentence(
                    text, use_ref_wav, ref_text, prompt_lang, top_k, top_p,
                    temperature, speed, 48000)
            if audio_48k is not None:
                mode = "multi_sentence"
            else:
                audio_48k = self._run_gsv(
                    ref_wav=use_ref_wav,
                    ref_text=ref_text,
                    text=text,
                    prompt_lang=prompt_lang,
                    text_lang=text_lang,
                    top_k=top_k,
                    top_p=top_p,
                    temperature=temperature,
                    speed=speed,
                )
                if _too_short(audio_48k, text, speed):
                    fixed = self._respeak_by_sentence(
                        text, use_ref_wav, ref_text, prompt_lang, top_k, top_p,
                        temperature, speed, 48000)
                    if fixed is not None and len(fixed) > len(audio_48k):
                        audio_48k = fixed

        out_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_path), audio_48k, 48000, subtype="PCM_24")

        duration = len(audio_48k) / 48000.0
        elapsed = time.time() - t0
        return {
            "ok": True,
            "mode": mode,
            "output_path": str(out_path),
            "duration": round(duration, 3),
            "sample_rate": 48000,
            "elapsed": round(elapsed, 2),
        }


def main() -> None:
    runner = GSVRunner()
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
            elif cmd == "tts":
                _send(runner.synthesize(req))
            elif cmd == "quit":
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
