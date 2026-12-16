import os
import json
import math
import glob
import shutil
from pathlib import Path
from collections import Counter

import numpy as np
import soundfile as sf
import torch
import torchaudio
from scipy.signal import resample_poly
from sklearn.cluster import AgglomerativeClustering
from silero_vad import load_silero_vad, get_speech_timestamps
from funasr import AutoModel

BASE_DIR = Path(os.environ.get("AI_VOICE_BASE") or Path(__file__).resolve().parents[1])
RAW_DIR = BASE_DIR / "raw_audio"
OUT_DIR = BASE_DIR / "datasets" / "clusters"
CACHE_MS = BASE_DIR / "cache" / "modelscope"

os.environ["MODELSCOPE_CACHE"] = str(CACHE_MS)
os.environ["HF_HOME"] = str(BASE_DIR / "cache" / "hf")

MIN_SEC = 1.8
MAX_SEC = 10.0
TARGET_SR_OUT = 48000
MIN_RMS_DB = -42.0
CLUSTER_DIST_THRESHOLD = 0.48   # cosine distance threshold for agglomerative clustering
CENTROID_SIM_MIN = 0.62         # minimum cosine similarity to cluster centroid to keep
MARGIN_MIN = 0.12               # minimum margin over second-best major cluster


def to_mono_float(audio: np.ndarray) -> np.ndarray:
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    return audio.astype(np.float32)


def resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr:
        return audio
    g = math.gcd(orig_sr, target_sr)
    return resample_poly(audio, target_sr // g, orig_sr // g).astype(np.float32)


def rms_db(audio: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(audio ** 2) + 1e-12))
    return 20.0 * math.log10(rms + 1e-12)


def clipping_ratio(audio: np.ndarray) -> float:
    return float(np.mean(np.abs(audio) >= 0.995))


def main():
    wav_files = sorted(RAW_DIR.glob("*.wav"))
    if not wav_files:
        raise RuntimeError(f"No wav files found in {RAW_DIR}")

    print(f"Found {len(wav_files)} raw vocal files.")
    vad_model = load_silero_vad()

    temp_clips_dir = OUT_DIR / "_all_clips"
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    temp_clips_dir.mkdir(parents=True, exist_ok=True)

    clips = []
    print("\n=== STEP 1: Inspecting audio & VAD slicing ===")
    for wav_path in wav_files:
        info = sf.info(str(wav_path))
        data, sr = sf.read(str(wav_path), dtype="float32")
        mono = to_mono_float(data)
        dur = len(mono) / sr
        print(f"  {wav_path.name}: {sr}Hz, {info.channels}ch, {info.subtype}, {dur/60:.2f}min, RMS={rms_db(mono):.1f}dB, peak={np.max(np.abs(mono)):.3f}")

        # Resample to 16k for VAD
        audio_16k = resample_audio(mono, sr, 16000)
        ts_list = get_speech_timestamps(
            torch.from_numpy(audio_16k),
            vad_model,
            sampling_rate=16000,
            threshold=0.5,
            min_speech_duration_ms=int(MIN_SEC * 1000),
            min_silence_duration_ms=350,
            speech_pad_ms=120,
        )

        # Prepare output-rate mono audio
        audio_out = resample_audio(mono, sr, TARGET_SR_OUT)

        kept_ep = 0
        for idx, ts in enumerate(ts_list):
            s16, e16 = ts["start"], ts["end"]
            seg_dur = (e16 - s16) / 16000.0
            if seg_dur < MIN_SEC or seg_dur > MAX_SEC:
                continue

            s_out = int(round(s16 * TARGET_SR_OUT / 16000.0))
            e_out = min(len(audio_out), int(round(e16 * TARGET_SR_OUT / 16000.0)))
            seg_out = audio_out[s_out:e_out]

            db = rms_db(seg_out)
            clip_r = clipping_ratio(seg_out)
            if db < MIN_RMS_DB or clip_r > 0.005:
                continue

            clip_name = f"{wav_path.stem}_{idx:04d}.wav"
            clip_path = temp_clips_dir / clip_name
            sf.write(str(clip_path), seg_out, TARGET_SR_OUT, subtype="PCM_16")
            clips.append({
                "id": len(clips),
                "name": clip_name,
                "path": str(clip_path),
                "episode": wav_path.stem,
                "start_sec": round(s16 / 16000.0, 2),
                "end_sec": round(e16 / 16000.0, 2),
                "dur_sec": round(seg_dur, 2),
                "rms_db": round(db, 1),
            })
            kept_ep += 1
        print(f"    -> extracted {kept_ep} clean segments ({MIN_SEC}s-{MAX_SEC}s)")

    print(f"\nTotal clean segments extracted: {len(clips)} ({sum(c['dur_sec'] for c in clips)/60:.1f} min)")
    if len(clips) < 20:
        raise RuntimeError("Too few segments extracted!")

    print("\n=== STEP 2: Extracting CAM++ speaker embeddings ===")
    sv_model = AutoModel(model="cam++", disable_update=True)
    embeddings = []
    valid_clips = []
    for i, c in enumerate(clips):
        res = sv_model.generate(input=c["path"])
        emb = res[0]["spk_embedding"]
        if isinstance(emb, torch.Tensor):
            emb = emb.detach().cpu().numpy()
        emb = np.asarray(emb, dtype=np.float32).reshape(-1)
        norm = np.linalg.norm(emb)
        if norm > 1e-8:
            emb = emb / norm
            embeddings.append(emb)
            valid_clips.append(c)
        if (i + 1) % 100 == 0 or (i + 1) == len(clips):
            print(f"  Embedded {i + 1}/{len(clips)}")

    X = np.stack(embeddings, axis=0)
    print(f"Embedding matrix shape: {X.shape}")

    print("\n=== STEP 3: Agglomerative clustering (cosine) ===")
    clustering = AgglomerativeClustering(
        n_clusters=None,
        distance_threshold=CLUSTER_DIST_THRESHOLD,
        metric="cosine",
        linkage="average",
    )
    labels = clustering.fit_predict(X)
    counts = Counter(labels)
    ranked = counts.most_common()
    print("Top clusters (raw):")
    for cid, cnt in ranked[:10]:
        total_min = sum(valid_clips[i]["dur_sec"] for i, l in enumerate(labels) if l == cid) / 60.0
        print(f"  Raw Cluster {cid}: {cnt} clips ({total_min:.2f} min)")

    # Keep major clusters (>= 25 clips, top 4 max)
    major_raw_ids = [cid for cid, cnt in ranked if cnt >= 25][:4]
    if len(major_raw_ids) < 2:
        # Fallback to top 2 clusters if threshold was too strict
        major_raw_ids = [cid for cid, _ in ranked[:2]]

    centroids = {}
    for new_idx, raw_id in enumerate(major_raw_ids):
        idxs = [i for i, l in enumerate(labels) if l == raw_id]
        cent = X[idxs].mean(axis=0)
        cent = cent / (np.linalg.norm(cent) + 1e-12)
        centroids[new_idx] = cent

    print("\n=== STEP 4: High-purity filtering & sorting into Cluster folders ===")
    cluster_clips = {k: [] for k in centroids}
    rejected = []

    for i, c in enumerate(valid_clips):
        sims = {k: float(np.dot(X[i], cent)) for k, cent in centroids.items()}
        ordered = sorted(sims.items(), key=lambda x: x[1], reverse=True)
        best_k, best_sim = ordered[0]
        second_sim = ordered[1][1] if len(ordered) > 1 else -1.0
        margin = best_sim - second_sim

        c["best_cluster"] = best_k
        c["best_sim"] = round(best_sim, 4)
        c["margin"] = round(margin, 4)

        if best_sim >= CENTROID_SIM_MIN and margin >= MARGIN_MIN:
            cluster_clips[best_k].append(c)
        else:
            rejected.append(c)

    print("\n=== STEP 5: Exporting clusters, previews & sample ASR transcripts ===")
    asr_model = AutoModel(model="paraformer-zh", disable_update=True)
    summary = {"clusters": {}, "rejected_count": len(rejected)}

    for k, clist in cluster_clips.items():
        # Sort by similarity descending (most pure / canonical clips first)
        clist.sort(key=lambda x: x["best_sim"], reverse=True)
        cdir = OUT_DIR / f"Cluster_{k}"
        cdir.mkdir(parents=True, exist_ok=True)
        total_dur = 0.0
        for c in clist:
            dst = cdir / c["name"]
            shutil.copy2(c["path"], dst)
            c["cluster_path"] = str(dst)
            total_dur += c["dur_sec"]

        # Build a ~25s preview audio from top 8 diverse-episode clips
        preview_clips = []
        seen_eps = set()
        for c in clist:
            if c["episode"] not in seen_eps or len(preview_clips) < 8:
                preview_clips.append(c)
                seen_eps.add(c["episode"])
            if len(preview_clips) >= 8:
                break

        silence = np.zeros(int(0.45 * TARGET_SR_OUT), dtype=np.float32)
        preview_parts = []
        sample_texts = []
        for pc in preview_clips:
            seg, _ = sf.read(pc["cluster_path"], dtype="float32")
            preview_parts.append(seg)
            preview_parts.append(silence)
            asr_res = asr_model.generate(input=pc["cluster_path"])
            txt = asr_res[0].get("text", "") if asr_res else ""
            sample_texts.append({
                "file": pc["name"],
                "sim": pc["best_sim"],
                "dur": pc["dur_sec"],
                "text": txt,
            })

        preview_path = OUT_DIR / f"preview_Cluster_{k}.wav"
        if preview_parts:
            sf.write(str(preview_path), np.concatenate(preview_parts), TARGET_SR_OUT, subtype="PCM_16")

        summary["clusters"][f"Cluster_{k}"] = {
            "clip_count": len(clist),
            "total_minutes": round(total_dur / 60.0, 2),
            "preview_wav": str(preview_path),
            "samples": sample_texts,
        }
        print(f"\n--- Cluster_{k}: {len(clist)} clips ({total_dur/60:.2f} min) ---")
        print(f"    Preview WAV: {preview_path}")
        for st in sample_texts:
            print(f"    [{st['file']} | sim={st['sim']:.2f} | {st['dur']}s]: {st['text']}")

    print(f"\nRejected / ambiguous / overlap clips: {len(rejected)}")
    # Clean up temp _all_clips to save disk
    shutil.rmtree(temp_clips_dir, ignore_errors=True)

    meta_path = OUT_DIR / "cluster_summary.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\nSaved summary to {meta_path}")


if __name__ == "__main__":
    main()
