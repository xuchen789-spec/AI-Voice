import argparse
import os
import shutil
from pathlib import Path
import soundfile as sf
from funasr import AutoModel

BASE_DIR = Path(os.environ.get("AI_VOICE_BASE") or Path(__file__).resolve().parents[1])
CLUSTERS_DIR = BASE_DIR / "datasets" / "clusters"
RVC_DIR = BASE_DIR / "datasets" / "rvc"
GSV_DIR = BASE_DIR / "datasets" / "gptsovits"

os.environ["MODELSCOPE_CACHE"] = str(BASE_DIR / "cache" / "modelscope")
os.environ["HF_HOME"] = str(BASE_DIR / "cache" / "hf")


def prepare_character(cluster_name: str, char_id: str, max_minutes: float = 25.0):
    src_dir = CLUSTERS_DIR / cluster_name
    if not src_dir.exists():
        raise FileNotFoundError(f"Cluster directory not found: {src_dir}")

    wavs = sorted(src_dir.glob("*.wav"))
    print(f"\n=== Preparing character '{char_id}' from {cluster_name} ({len(wavs)} clips) ===")

    rvc_out = RVC_DIR / char_id
    gsv_wav_out = GSV_DIR / char_id / "wavs"
    if rvc_out.exists():
        shutil.rmtree(rvc_out)
    if gsv_wav_out.exists():
        shutil.rmtree(gsv_wav_out)
    rvc_out.mkdir(parents=True, exist_ok=True)
    gsv_wav_out.mkdir(parents=True, exist_ok=True)

    selected = []
    total_sec = 0.0
    max_sec = max_minutes * 60.0

    for w in wavs:
        info = sf.info(str(w))
        dur = info.frames / info.samplerate
        if total_sec + dur > max_sec and len(selected) >= 30:
            break
        shutil.copy2(w, rvc_out / w.name)
        shutil.copy2(w, gsv_wav_out / w.name)
        selected.append((gsv_wav_out / w.name, dur))
        total_sec += dur

    print(f"  Copied {len(selected)} clips ({total_sec/60:.2f} min) to:")
    print(f"    RVC: {rvc_out}")
    print(f"    GPT-SoVITS: {gsv_wav_out}")

    # Auto-transcribe with Paraformer-zh + punctuation for GPT-SoVITS
    print("  Running Paraformer-zh + ct-punc ASR transcription...")
    asr_model = AutoModel(
        model="paraformer-zh",
        punc_model="ct-punc",
        disable_update=True,
    )

    list_path = GSV_DIR / char_id / f"{char_id}.list"
    kept_lines = []
    for idx, (wp, dur) in enumerate(selected):
        res = asr_model.generate(input=str(wp))
        text = res[0].get("text", "").strip() if res else ""
        if len(text) < 2:
            continue
        # GPT-SoVITS .list format: wav_path|speaker_name|language|text
        kept_lines.append(f"{wp}|{char_id}|ZH|{text}")
        if (idx + 1) % 50 == 0 or (idx + 1) == len(selected):
            print(f"    Transcribed {idx + 1}/{len(selected)}")

    with open(list_path, "w", encoding="utf-8") as f:
        f.write("\n".join(kept_lines) + "\n")

    print(f"  Saved GPT-SoVITS transcript list ({len(kept_lines)} lines): {list_path}")


def main():
    parser = argparse.ArgumentParser(description="Build RVC and GPT-SoVITS datasets from confirmed speaker clusters.")
    parser.add_argument(
        "--map",
        dest="mappings",
        action="append",
        required=True,
        help="Cluster-to-role mapping in format 'ClusterName:role_id' (repeatable), e.g. --map Cluster_0:role_a",
    )
    parser.add_argument("--max-min", type=float, default=25.0, help="Max minutes per character")
    args = parser.parse_args()

    for item in args.mappings:
        if ":" not in item:
            raise ValueError(f"Invalid --map format (expected ClusterName:role_id): {item}")
        cluster_name, role_id = item.split(":", 1)
        prepare_character(cluster_name.strip(), role_id.strip(), max_minutes=args.max_min)
    print("\n=== ALL DATASETS READY ===")


if __name__ == "__main__":
    main()
