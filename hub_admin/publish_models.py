"""Publish trained GPT-SoVITS & Applio models from local host to NAS distribution center.

Scans E:\\AI_Voice\\GPT-SoVITS and E:\\AI_Voice\\Applio\\logs, pairs latest weights and
reference audio clips per role, computes SHA256 fingerprints, bumps versions only when
changed, publishes to <NAS_ROOT>/models + catalog.json,
and mirrors to <AI_VOICE_BASE>/models for host WorkBuddy usage.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import wave
from datetime import datetime
from pathlib import Path
from typing import Any

AI_VOICE_ROOT = Path(os.environ.get("AI_VOICE_BASE") or Path(__file__).resolve().parents[1])
GSV_GPT_DIR = AI_VOICE_ROOT / "GPT-SoVITS" / "GPT_weights_v2ProPlus"
GSV_SOVITS_DIR = AI_VOICE_ROOT / "GPT-SoVITS" / "SoVITS_weights_v2ProPlus"
APPLIO_LOGS_DIR = AI_VOICE_ROOT / "Applio" / "logs"
DATASETS_GSV_DIR = AI_VOICE_ROOT / "datasets" / "gptsovits"
LOCAL_MODELS_MIRROR = AI_VOICE_ROOT / "models"
ROLES_MAP_PATH = Path(__file__).resolve().parent / "roles_map.json"
DEFAULT_NAS_ROOT = os.environ.get("AI_VOICE_NAS_ROOT", "")

IGNORE_APPLIO_DIRS = {"reference", "mute", "mute_spin", "mute_spin-v2"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def wav_duration_sec(path: Path) -> float:
    try:
        with wave.open(str(path), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            return frames / float(rate) if rate else 0.0
    except Exception:
        return 0.0


def pick_best_ref_from_list(role_id: str) -> tuple[str, str]:
    list_file = DATASETS_GSV_DIR / role_id / f"{role_id}.list"
    if not list_file.is_file():
        return "", ""

    best_wav = ""
    best_text = ""
    best_score = -1.0

    for line in list_file.read_text(encoding="utf-8-sig", errors="replace").splitlines():
        parts = line.strip().split("|")
        if len(parts) < 4:
            continue
        wav_p = Path(parts[0].strip())
        text = parts[3].strip()
        if not wav_p.is_file() or len(text) < 8:
            continue
        dur = wav_duration_sec(wav_p)
        if not (3.2 <= dur <= 9.5):
            continue
        # Prefer clean 4.5~7.5s sentences with rich punctuation
        score = 10.0 - abs(dur - 6.0)
        if score > best_score:
            best_score = score
            best_wav = str(wav_p)
            best_text = text
            if dur >= 4.8 and dur <= 7.2:
                break

    if best_wav:
        return best_wav, best_text

    # Fallback: first valid entry
    for line in list_file.read_text(encoding="utf-8-sig", errors="replace").splitlines():
        parts = line.strip().split("|")
        if len(parts) >= 4 and Path(parts[0].strip()).is_file() and parts[3].strip():
            return parts[0].strip(), parts[3].strip()
    return "", ""


def discover_local_roles() -> dict[str, dict[str, Any]]:
    roles: dict[str, dict[str, Any]] = {}

    # 1) GPT-SoVITS v2ProPlus weights
    gpt_by_role: dict[str, list[Path]] = {}
    if GSV_GPT_DIR.is_dir():
        for p in GSV_GPT_DIR.glob("*.ckpt"):
            r = re.split(r"[-_]", p.stem)[0]
            gpt_by_role.setdefault(r, []).append(p)

    sovits_by_role: dict[str, list[Path]] = {}
    if GSV_SOVITS_DIR.is_dir():
        for p in GSV_SOVITS_DIR.glob("*.pth"):
            r = re.split(r"[-_]", p.stem)[0]
            sovits_by_role.setdefault(r, []).append(p)

    for r in sorted(set(gpt_by_role) & set(sovits_by_role)):
        gpt_latest = sorted(gpt_by_role[r], key=lambda p: p.stat().st_mtime, reverse=True)[0]
        sovits_latest = sorted(sovits_by_role[r], key=lambda p: p.stat().st_mtime, reverse=True)[0]
        roles.setdefault(r, {"id": r, "gsv": None, "rvc": None})["gsv"] = {
            "gpt_src": gpt_latest,
            "sovits_src": sovits_latest,
        }

    # 2) Applio RVC weights
    if APPLIO_LOGS_DIR.is_dir():
        for sub in sorted(APPLIO_LOGS_DIR.iterdir(), key=lambda p: p.name.lower()):
            if not sub.is_dir() or sub.name.lower() in IGNORE_APPLIO_DIRS:
                continue
            pths = [
                p for p in sub.glob("*.pth") if not re.match(r"^[DG]_\d+", p.name, re.IGNORECASE)
            ]
            if not pths:
                continue
            pth_latest = sorted(pths, key=lambda p: p.stat().st_mtime, reverse=True)[0]
            indexes = sorted(sub.glob("*.index"), key=lambda p: p.stat().st_mtime, reverse=True)
            roles.setdefault(sub.name, {"id": sub.name, "gsv": None, "rvc": None})["rvc"] = {
                "pth_src": pth_latest,
                "index_src": indexes[0] if indexes else None,
            }

    return roles


def bump_version(old_ver: str | None) -> str:
    if not old_ver:
        return "1.0"
    parts = old_ver.split(".")
    try:
        major = int(parts[0])
        minor = int(parts[1]) + 1 if len(parts) > 1 else 1
        return f"{major}.{minor}"
    except ValueError:
        return "1.1"


def publish_all(nas_root: str = DEFAULT_NAS_ROOT, force: bool = False) -> dict[str, Any]:
    nas_path = Path(nas_root)
    nas_models_dir = nas_path / "models"
    nas_models_dir.mkdir(parents=True, exist_ok=True)
    LOCAL_MODELS_MIRROR.mkdir(parents=True, exist_ok=True)

    role_map = {}
    if ROLES_MAP_PATH.is_file():
        role_map = json.loads(ROLES_MAP_PATH.read_text(encoding="utf-8-sig")).get("roles", {})

    discovered = discover_local_roles()
    catalog_projects: dict[str, list[dict[str, Any]]] = {}
    published: list[str] = []
    unchanged: list[str] = []

    for role_id, info in sorted(discovered.items()):
        rm = role_map.get(role_id, {})
        project_name = rm.get("project") or "未分类项目"
        label = rm.get("label") or role_id
        aliases = rm.get("aliases") or [role_id]
        default_pitch = int(rm.get("default_pitch", 0))

        # Assemble reference list
        refs_src: list[dict[str, Any]] = []
        def_wav = rm.get("default_ref_wav") or ""
        def_txt = rm.get("default_ref_text") or ""
        if not def_wav or not os.path.isfile(def_wav):
            def_wav, def_txt = pick_best_ref_from_list(role_id)
        if def_wav and os.path.isfile(def_wav):
            refs_src.append(
                {
                    "key": "default",
                    "emotion": "默认",
                    "src_wav": Path(def_wav),
                    "text": def_txt,
                }
            )
        for ex in rm.get("extra_refs") or []:
            ex_wav = Path(ex["wav"])
            if ex_wav.is_file():
                refs_src.append(
                    {
                        "key": ex["key"],
                        "emotion": ex.get("emotion", ex["key"]),
                        "src_wav": ex_wav,
                        "text": ex.get("text", ""),
                    }
                )

        # Optional studio A/B/C/D letter audio clips for zero-artifact quiz option splicing
        letters_src: dict[str, Path] = {}
        ldir_raw = rm.get("letters_dir") or ""
        if ldir_raw and os.path.isdir(ldir_raw):
            for p in sorted(Path(ldir_raw).glob("*.wav"), key=lambda x: x.stem.upper()):
                letter = p.stem.strip().upper()
                if len(letter) == 1 and letter.isalpha():
                    letters_src[letter] = p

        # Compute deterministic bundle SHA256 from all source files + metadata
        hasher = hashlib.sha256()
        hasher.update(json.dumps({"project": project_name, "label": label, "aliases": aliases, "pitch": default_pitch}, ensure_ascii=False, sort_keys=True).encode("utf-8"))
        if info["gsv"]:
            hasher.update(b"gsv_gpt:" + sha256_file(info["gsv"]["gpt_src"]).encode("ascii"))
            hasher.update(b"gsv_sov:" + sha256_file(info["gsv"]["sovits_src"]).encode("ascii"))
        if info["rvc"]:
            hasher.update(b"rvc_pth:" + sha256_file(info["rvc"]["pth_src"]).encode("ascii"))
            if info["rvc"]["index_src"]:
                hasher.update(b"rvc_idx:" + sha256_file(info["rvc"]["index_src"]).encode("ascii"))
        for r_item in refs_src:
            hasher.update(
                f"ref:{r_item['key']}:{r_item['emotion']}:{r_item['text']}:".encode("utf-8")
                + sha256_file(r_item["src_wav"]).encode("ascii")
            )
        for letter, lp in sorted(letters_src.items()):
            hasher.update(
                f"letter:{letter}:".encode("utf-8") + sha256_file(lp).encode("ascii")
            )
        bundle_sha = hasher.hexdigest()[:16]

        nas_role_dir = nas_models_dir / project_name / role_id
        nas_role_json = nas_role_dir / "role.json"
        old_ver = None
        need_publish = force or (not nas_role_json.is_file())
        if nas_role_json.is_file():
            try:
                old_meta = json.loads(nas_role_json.read_text(encoding="utf-8-sig"))
                old_ver = old_meta.get("version")
                if old_meta.get("bundle_sha256") != bundle_sha:
                    need_publish = True
            except Exception:
                need_publish = True

        new_ver = bump_version(old_ver) if need_publish else (old_ver or "1.0")

        role_meta: dict[str, Any] = {
            "project": project_name,
            "id": role_id,
            "label": label,
            "aliases": aliases,
            "version": new_ver,
            "bundle_sha256": bundle_sha,
            "default_pitch": default_pitch,
            "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "gsv": None,
            "rvc": None,
            "refs": [],
        }

        if info["gsv"]:
            role_meta["gsv"] = {
                "gpt": f"gsv/{info['gsv']['gpt_src'].name}",
                "sovits": f"gsv/{info['gsv']['sovits_src'].name}",
            }
        if info["rvc"]:
            role_meta["rvc"] = {
                "pth": f"rvc/{info['rvc']['pth_src'].name}",
                "index": f"rvc/{info['rvc']['index_src'].name}" if info["rvc"]["index_src"] else "",
            }
        for r_item in refs_src:
            dst_wav_name = f"{r_item['key']}.wav"
            role_meta["refs"].append(
                {
                    "key": r_item["key"],
                    "emotion": r_item["emotion"],
                    "wav": f"refs/{dst_wav_name}",
                    "text": r_item["text"],
                }
            )
        if letters_src:
            role_meta["letters"] = {
                letter: f"letters/{letter}.wav" for letter in sorted(letters_src)
            }

        if need_publish:
            print(f"[发布] {project_name}/{role_id} -> v{new_ver} (sha={bundle_sha}) ...", flush=True)
            for target_root in (nas_models_dir, LOCAL_MODELS_MIRROR):
                dst_dir = target_root / project_name / role_id
                tmp_dir = dst_dir.parent / f".pub_tmp_{role_id}"
                if tmp_dir.exists():
                    shutil.rmtree(tmp_dir)
                tmp_dir.mkdir(parents=True, exist_ok=True)
                if info["gsv"]:
                    (tmp_dir / "gsv").mkdir(exist_ok=True)
                    shutil.copy2(info["gsv"]["gpt_src"], tmp_dir / "gsv" / info["gsv"]["gpt_src"].name)
                    shutil.copy2(info["gsv"]["sovits_src"], tmp_dir / "gsv" / info["gsv"]["sovits_src"].name)
                if info["rvc"]:
                    (tmp_dir / "rvc").mkdir(exist_ok=True)
                    shutil.copy2(info["rvc"]["pth_src"], tmp_dir / "rvc" / info["rvc"]["pth_src"].name)
                    if info["rvc"]["index_src"]:
                        shutil.copy2(info["rvc"]["index_src"], tmp_dir / "rvc" / info["rvc"]["index_src"].name)
                if refs_src:
                    (tmp_dir / "refs").mkdir(exist_ok=True)
                    for r_item in refs_src:
                        shutil.copy2(r_item["src_wav"], tmp_dir / "refs" / f"{r_item['key']}.wav")
                        (tmp_dir / "refs" / f"{r_item['key']}.txt").write_text(
                            r_item["text"], encoding="utf-8"
                        )
                if letters_src:
                    (tmp_dir / "letters").mkdir(exist_ok=True)
                    for letter, lp in sorted(letters_src.items()):
                        shutil.copy2(lp, tmp_dir / "letters" / f"{letter}.wav")
                (tmp_dir / "role.json").write_text(
                    json.dumps(role_meta, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
                if dst_dir.exists():
                    shutil.rmtree(dst_dir)
                tmp_dir.rename(dst_dir)
            published.append(f"{project_name}/{role_id} (v{new_ver})")
        else:
            # Ensure local host mirror also exists
            local_dir = LOCAL_MODELS_MIRROR / project_name / role_id
            if not (local_dir / "role.json").is_file():
                local_dir.parent.mkdir(parents=True, exist_ok=True)
                shutil.copytree(nas_role_dir, local_dir, dirs_exist_ok=True)
            unchanged.append(f"{project_name}/{role_id} (v{new_ver})")

        catalog_projects.setdefault(project_name, []).append(
            {
                "id": role_id,
                "label": label,
                "aliases": aliases,
                "version": new_ver,
                "bundle_sha256": bundle_sha,
                "has_gsv": bool(info["gsv"]),
                "has_rvc": bool(info["rvc"]),
                "rel_path": f"models/{project_name}/{role_id}",
                "refs": [{"key": r["key"], "emotion": r["emotion"]} for r in refs_src],
            }
        )

    catalog = {
        "schema_version": 1,
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "nas_root": str(nas_path),
        "projects": [
            {"name": pname, "roles": rlist} for pname, rlist in catalog_projects.items()
        ],
    }
    catalog_text = json.dumps(catalog, ensure_ascii=False, indent=2) + "\n"
    (nas_path / "catalog.json").write_text(catalog_text, encoding="utf-8")
    (LOCAL_MODELS_MIRROR / "catalog.json").write_text(catalog_text, encoding="utf-8")

    return {
        "ok": True,
        "published": published,
        "unchanged": unchanged,
        "catalog_path": str(nas_path / "catalog.json"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Publish trained voice models to NAS")
    parser.add_argument("--nas-root", default=DEFAULT_NAS_ROOT)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    res = publish_all(nas_root=args.nas_root, force=args.force)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
