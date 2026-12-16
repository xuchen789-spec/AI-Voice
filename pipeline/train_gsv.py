import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
import yaml

BASE_DIR = Path(os.environ.get("AI_VOICE_BASE") or Path(__file__).resolve().parents[1])
GSV_ROOT = BASE_DIR / "GPT-SoVITS"
PYTHON_EXE = GSV_ROOT / ".venv" / "Scripts" / "python.exe"
VERSION = "v2ProPlus"

PRETRAINED_BERT = "GPT_SoVITS/pretrained_models/chinese-roberta-wwm-ext-large"
PRETRAINED_SSL = "GPT_SoVITS/pretrained_models/chinese-hubert-base"
PRETRAINED_SV = "GPT_SoVITS/pretrained_models/sv/pretrained_eres2netv2w24s4ep4.ckpt"
PRETRAINED_S2G = "GPT_SoVITS/pretrained_models/v2Pro/s2Gv2ProPlus.pth"
PRETRAINED_S2D = "GPT_SoVITS/pretrained_models/v2Pro/s2Dv2ProPlus.pth"
PRETRAINED_S1 = "GPT_SoVITS/pretrained_models/s1v3.ckpt"


def run_step(cmd, env, desc):
    print(f"\n==================== {desc} ====================", flush=True)
    print("CMD:", " ".join(str(x) for x in cmd), flush=True)
    p = subprocess.run(cmd, cwd=str(GSV_ROOT), env=env)
    if p.returncode != 0:
        raise RuntimeError(f"Step failed ({desc}) with exit code {p.returncode}")


def main():
    parser = argparse.ArgumentParser(description="Train GPT-SoVITS v2ProPlus model for a character.")
    parser.add_argument("--name", required=True, help="Experiment / character name (e.g. role_a, role_b)")
    parser.add_argument("--list", required=True, help="Path to .list transcript file")
    parser.add_argument("--wav-dir", required=True, help="Path to directory containing wavs")
    parser.add_argument("--s2-epochs", type=int, default=8, help="SoVITS epochs (default 8)")
    parser.add_argument("--s1-epochs", type=int, default=15, help="GPT epochs (default 15)")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size (default 8 for 16GB VRAM)")
    args = parser.parse_args()

    exp_name = args.name
    exp_root = GSV_ROOT / "logs"
    opt_dir = exp_root / exp_name
    tmp_dir = GSV_ROOT / "TEMP"
    opt_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    (GSV_ROOT / "SoVITS_weights_v2ProPlus").mkdir(parents=True, exist_ok=True)
    (GSV_ROOT / "GPT_weights_v2ProPlus").mkdir(parents=True, exist_ok=True)

    base_env = os.environ.copy()
    base_env["PATH"] = f"{BASE_DIR / 'tools' / 'ffmpeg' / 'bin'};{BASE_DIR / 'tools' / 'git' / 'cmd'};{base_env.get('PATH', '')}"
    base_env["PYTHONPATH"] = f"{GSV_ROOT};{GSV_ROOT / 'GPT_SoVITS'}"
    base_env["version"] = VERSION
    base_env["is_half"] = "True"
    base_env["i_part"] = "0"
    base_env["all_parts"] = "1"
    base_env["_CUDA_VISIBLE_DEVICES"] = "0"
    base_env["inp_text"] = str(args.list)
    base_env["inp_wav_dir"] = str(args.wav_dir)
    base_env["exp_name"] = exp_name
    base_env["opt_dir"] = str(opt_dir)
    base_env["bert_pretrained_dir"] = PRETRAINED_BERT
    base_env["cnhubert_base_dir"] = PRETRAINED_SSL
    base_env["sv_path"] = PRETRAINED_SV
    base_env["pretrained_s2G"] = PRETRAINED_S2G
    base_env["s2config_path"] = f"GPT_SoVITS/configs/s2{VERSION}.json"
    base_env["hz"] = "25hz"

    # Step 1A: Text & BERT features
    path_text = opt_dir / "2-name2text.txt"
    if not path_text.exists() or path_text.stat().st_size < 10:
        run_step([str(PYTHON_EXE), "-s", "GPT_SoVITS/prepare_datasets/1-get-text.py"], base_env, f"[{exp_name}] 1A: Text & BERT")
        part_txt = opt_dir / "2-name2text-0.txt"
        content = part_txt.read_text(encoding="utf-8").strip("\n")
        path_text.write_text(content + "\n", encoding="utf-8")
        part_txt.unlink(missing_ok=True)

    # Step 1B: HuBERT + wav32k + SV embedding (required for v2ProPlus)
    run_step([str(PYTHON_EXE), "-s", "GPT_SoVITS/prepare_datasets/2-get-hubert-wav32k.py"], base_env, f"[{exp_name}] 1B-1: HuBERT & wav32k")
    run_step([str(PYTHON_EXE), "-s", "GPT_SoVITS/prepare_datasets/2-get-sv.py"], base_env, f"[{exp_name}] 1B-2: SV embeddings")

    # Step 1C: Semantic tokens
    path_sem = opt_dir / "6-name2semantic.tsv"
    if not path_sem.exists() or path_sem.stat().st_size < 31:
        run_step([str(PYTHON_EXE), "-s", "GPT_SoVITS/prepare_datasets/3-get-semantic.py"], base_env, f"[{exp_name}] 1C: Semantic tokens")
        part_sem = opt_dir / "6-name2semantic-0.tsv"
        lines = ["item_name\tsemantic_audio"] + part_sem.read_text(encoding="utf-8").strip("\n").split("\n")
        path_sem.write_text("\n".join(lines) + "\n", encoding="utf-8")
        part_sem.unlink(missing_ok=True)

    # Step 2: Train SoVITS (v2ProPlus)
    s2_cfg_path = GSV_ROOT / "GPT_SoVITS" / "configs" / f"s2{VERSION}.json"
    s2_data = json.loads(s2_cfg_path.read_text(encoding="utf-8"))
    (opt_dir / f"logs_s2_{VERSION}").mkdir(parents=True, exist_ok=True)
    s2_data["train"]["fp16_run"] = True
    s2_data["train"]["batch_size"] = args.batch_size
    s2_data["train"]["epochs"] = args.s2_epochs
    s2_data["train"]["text_low_lr_rate"] = 0.4
    s2_data["train"]["pretrained_s2G"] = PRETRAINED_S2G
    s2_data["train"]["pretrained_s2D"] = PRETRAINED_S2D
    s2_data["train"]["if_save_latest"] = True
    s2_data["train"]["if_save_every_weights"] = True
    s2_data["train"]["save_every_epoch"] = max(4, args.s2_epochs // 2)
    s2_data["train"]["gpu_numbers"] = "0"
    s2_data["train"]["grad_ckpt"] = False
    s2_data["train"]["lora_rank"] = 32
    s2_data["model"]["version"] = VERSION
    s2_data["data"]["exp_dir"] = str(opt_dir)
    s2_data["s2_ckpt_dir"] = str(opt_dir)
    s2_data["save_weight_dir"] = f"SoVITS_weights_{VERSION}"
    s2_data["name"] = exp_name
    s2_data["version"] = VERSION

    tmp_s2 = tmp_dir / f"tmp_s2_{exp_name}.json"
    tmp_s2.write_text(json.dumps(s2_data, indent=2), encoding="utf-8")
    run_step([str(PYTHON_EXE), "-s", "GPT_SoVITS/s2_train.py", "--config", str(tmp_s2)], base_env, f"[{exp_name}] Stage 2: SoVITS ({args.s2_epochs} epochs)")

    # Step 3: Train GPT (s1)
    s1_cfg_path = GSV_ROOT / "GPT_SoVITS" / "configs" / "s1longer-v2.yaml"
    s1_data = yaml.load(s1_cfg_path.read_text(encoding="utf-8"), Loader=yaml.FullLoader)
    (opt_dir / f"logs_s1_{VERSION}").mkdir(parents=True, exist_ok=True)
    s1_data["train"]["batch_size"] = args.batch_size
    s1_data["train"]["epochs"] = args.s1_epochs
    s1_data["pretrained_s1"] = PRETRAINED_S1
    s1_data["train"]["save_every_n_epoch"] = max(5, args.s1_epochs // 3)
    s1_data["train"]["if_save_every_weights"] = True
    s1_data["train"]["if_save_latest"] = True
    s1_data["train"]["if_dpo"] = False
    s1_data["train"]["half_weights_save_dir"] = f"GPT_weights_{VERSION}"
    s1_data["train"]["exp_name"] = exp_name
    s1_data["train_semantic_path"] = str(opt_dir / "6-name2semantic.tsv")
    s1_data["train_phoneme_path"] = str(opt_dir / "2-name2text.txt")
    s1_data["output_dir"] = str(opt_dir / f"logs_s1_{VERSION}")

    tmp_s1 = tmp_dir / f"tmp_s1_{exp_name}.yaml"
    tmp_s1.write_text(yaml.dump(s1_data, default_flow_style=False), encoding="utf-8")
    run_step([str(PYTHON_EXE), "-s", "GPT_SoVITS/s1_train.py", "--config_file", str(tmp_s1)], base_env, f"[{exp_name}] Stage 3: GPT ({args.s1_epochs} epochs)")

    print(f"\n=== FINISHED GPT-SoVITS {VERSION} TRAINING FOR {exp_name} ===", flush=True)


if __name__ == "__main__":
    main()
