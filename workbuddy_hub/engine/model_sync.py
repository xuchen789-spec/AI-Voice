"""Incremental model syncer from shared NAS storage to local client."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Any

DEFAULT_NAS_ROOT = os.environ.get("AI_VOICE_NAS_ROOT", "")


def sync_models(
    local_models_dir: Path,
    nas_root: str = DEFAULT_NAS_ROOT,
    project_filter: str | None = None,
    force: bool = False,
) -> dict[str, Any]:
    nas_path = Path(nas_root)
    nas_catalog_file = nas_path / "catalog.json"
    if not nas_catalog_file.is_file():
        raise FileNotFoundError(
            f"无法读取 NAS 音色目录清单: {nas_catalog_file}（请确认已连通局域网共享）"
        )

    catalog = json.loads(nas_catalog_file.read_text(encoding="utf-8-sig"))
    local_models_dir.mkdir(parents=True, exist_ok=True)

    added: list[str] = []
    updated: list[str] = []
    skipped: list[str] = []
    errors: list[str] = []

    for proj in catalog.get("projects", []):
        proj_name = proj["name"]
        if project_filter and proj_name != project_filter:
            continue
        for role in proj.get("roles", []):
            role_id = role["id"]
            tag = f"{proj_name}/{role_id}"
            rel_path = role.get("rel_path") or f"models/{proj_name}/{role_id}"
            src_dir = nas_path / Path(rel_path)
            dst_dir = local_models_dir / proj_name / role_id
            local_role_json = dst_dir / "role.json"

            if not src_dir.is_dir():
                errors.append(f"{tag}: NAS 源目录缺失 ({src_dir})")
                continue

            need_copy = force or (not local_role_json.is_file())
            is_new = not local_role_json.is_file()
            if not need_copy:
                try:
                    local_meta = json.loads(local_role_json.read_text(encoding="utf-8-sig"))
                    if (
                        local_meta.get("version") != role.get("version")
                        or local_meta.get("bundle_sha256") != role.get("bundle_sha256")
                    ):
                        need_copy = True
                except Exception:
                    need_copy = True

            if not need_copy:
                skipped.append(f"{tag} (v{role.get('version', '1.0')})")
                continue

            try:
                tmp_dst = dst_dir.parent / f".sync_tmp_{role_id}"
                if tmp_dst.exists():
                    shutil.rmtree(tmp_dst)
                tmp_dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copytree(src_dir, tmp_dst)
                if dst_dir.exists():
                    shutil.rmtree(dst_dir)
                tmp_dst.rename(dst_dir)
                if is_new:
                    added.append(f"{tag} (v{role.get('version', '1.0')})")
                else:
                    updated.append(f"{tag} (v{role.get('version', '1.0')})")
            except Exception as exc:
                errors.append(f"{tag}: {exc}")

    # Save local catalog snapshot
    (local_models_dir / "catalog.json").write_text(
        json.dumps(catalog, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    return {
        "ok": len(errors) == 0,
        "nas_root": str(nas_path),
        "catalog_updated_at": catalog.get("updated_at", ""),
        "added": added,
        "updated": updated,
        "skipped": skipped,
        "errors": errors,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync voice models from NAS to local machine")
    parser.add_argument("--nas-root", default=DEFAULT_NAS_ROOT)
    parser.add_argument("--local-models", required=True)
    parser.add_argument("--project", default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    res = sync_models(
        local_models_dir=Path(args.local_models),
        nas_root=args.nas_root,
        project_filter=args.project,
        force=args.force,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
