"""Post-copy setup script for local AI Voice Dubbing client + WorkBuddy integration.

Handles:
  1) Relocating portable venvs (pyvenv.cfg home path -> <install_dir>\python\...)
  2) Writing <install_dir>\local_config.json and <install_dir>\voice_cli.bat
  3) Installing personalized SKILL.md into %USERPROFILE%\.workbuddy\skills\dubbing-batch-producer\
  4) Updating %USERPROFILE%\.workbuddy\.skill-list-cache.json so WorkBuddy detects the skill immediately
  5) Also registering 'ai-voice-dubbing' STDIO MCP server into %USERPROFILE%\.workbuddy\mcp.json
  6) Clean uninstall mode (--uninstall)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
from pathlib import Path
from typing import Any

MCP_SERVER_NAME = "ai-voice-dubbing"
SKILL_NAME = "dubbing-batch-producer"
DEFAULT_UNC_NAS = os.environ.get("AI_VOICE_NAS_ROOT", "")


def relocate_venv(venv_dir: Path, python_root: Path, version_prefix: str) -> bool:
    cfg_file = venv_dir / "pyvenv.cfg"
    if not cfg_file.is_file():
        return False

    candidates = sorted(
        [
            p
            for p in python_root.iterdir()
            if p.is_dir() and p.name.startswith(f"cpython-{version_prefix}") and (p / "python.exe").is_file()
        ],
        key=lambda p: len(p.name),
        reverse=True,
    )
    if not candidates:
        return False
    target_home = str(candidates[0])

    lines = cfg_file.read_text(encoding="utf-8", errors="replace").splitlines()
    new_lines = []
    replaced = False
    for line in lines:
        if re.match(r"^\s*home\s*=", line, re.IGNORECASE):
            new_lines.append(f"home = {target_home}")
            replaced = True
        else:
            new_lines.append(line)
    if not replaced:
        new_lines.insert(0, f"home = {target_home}")
    cfg_file.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    return True


def find_portable_python(install_dir: Path) -> Path:
    py_root = install_dir / "python"
    if py_root.is_dir():
        for p in sorted(py_root.iterdir(), key=lambda x: len(x.name), reverse=True):
            exe = p / "python.exe"
            if p.is_dir() and p.name.startswith("cpython-3.10") and exe.is_file():
                return exe
        for p in sorted(py_root.iterdir()):
            exe = p / "python.exe"
            if p.is_dir() and exe.is_file():
                return exe
    gsv_py = install_dir / "GPT-SoVITS" / ".venv" / "Scripts" / "python.exe"
    if gsv_py.is_file():
        return gsv_py
    raise FileNotFoundError(f"在 {install_dir} 中未找到便携 Python")


def _extract_skill_description(skill_md_text: str) -> str:
    m = re.search(r"^description:\s*(.+)$", skill_md_text, re.MULTILINE)
    return m.group(1).strip() if m else "公司内部本地 GPU 批量 AI 配音与多维表格比对工具。"


def update_workbuddy_skill_cache(wb_dir: Path, skill_md_path: Path, description: str, remove: bool = False) -> bool:
    cache_file = wb_dir / ".skill-list-cache.json"
    if not cache_file.is_file():
        return False
    try:
        data = json.loads(cache_file.read_text(encoding="utf-8-sig"))
        results = data.get("results")
        if not isinstance(results, list):
            return False
        results = [item for item in results if item.get("name") != SKILL_NAME]
        if not remove:
            results.insert(
                0,
                {
                    "name": SKILL_NAME,
                    "filePath": str(skill_md_path),
                    "description": description,
                    "source": "userSettings",
                    "type": "prompt",
                    "disable": False,
                    "disableModelInvocation": False,
                    "overrideKey": SKILL_NAME,
                    "iconSource": SKILL_NAME,
                },
            )
        data["results"] = results
        cache_file.write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return True
    except Exception:
        return False


def register_workbuddy(
    install_dir: Path,
    nas_root: str,
    admin_host_url: str,
    engine_dir: Path | None = None,
    skip_relocate: bool = False,
) -> dict[str, Any]:
    wb_dir = Path.home() / ".workbuddy"
    wb_dir.mkdir(parents=True, exist_ok=True)
    eng_dir = engine_dir or (install_dir / "engine")

    # Prefer UNC NAS path if accessible so mapped drive letter changes never break sync
    effective_nas = nas_root
    if Path(DEFAULT_UNC_NAS, "catalog.json").is_file():
        effective_nas = DEFAULT_UNC_NAS

    # 1. Relocate venvs if copied to a new install_dir
    relocated: dict[str, bool] = {}
    py_root = install_dir / "python"
    if not skip_relocate and py_root.is_dir():
        relocated["gsv"] = relocate_venv(install_dir / "GPT-SoVITS" / ".venv", py_root, "3.10")
        relocated["rvc"] = relocate_venv(install_dir / "Applio" / ".venv", py_root, "3.12")

    # 2. Write local_config.json
    local_cfg = {
        "nas_root": effective_nas,
        "admin_host_url": admin_host_url,
        "models_dir": str(install_dir / "models"),
        "gsv_root": str(install_dir / "GPT-SoVITS"),
        "applio_root": str(install_dir / "Applio"),
        "default_naming_template": "{seq:03d}_{char}_{record_id}.wav",
        "idle_unload_sec": 300,
    }
    (install_dir / "local_config.json").write_text(
        json.dumps(local_cfg, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    # 3. Generate <install_dir>\voice_cli.bat (CRLF + GBK, zero dependency)
    portable_py = find_portable_python(install_dir)
    cli_bat = install_dir / "voice_cli.bat"
    cli_py = eng_dir / "voice_cli.py"
    bat_content = (
        "@echo off\r\n"
        f"set \"AI_VOICE_BASE={install_dir}\"\r\n"
        "set \"PYTHONUTF8=1\"\r\n"
        f"\"{portable_py}\" -u \"{cli_py}\" %*\r\n"
    )
    cli_bat.write_bytes(bat_content.encode("gbk", errors="replace"))

    # 4. Install personalized WorkBuddy Skill & update .skill-list-cache.json
    src_skill = eng_dir / "skill" / SKILL_NAME
    dst_skill = wb_dir / "skills" / SKILL_NAME
    skill_installed = False
    cache_updated = False
    if src_skill.is_dir():
        dst_skill.parent.mkdir(parents=True, exist_ok=True)
        if dst_skill.exists():
            shutil.rmtree(dst_skill)
        shutil.copytree(src_skill, dst_skill)
        skill_md = dst_skill / "SKILL.md"
        if skill_md.is_file():
            raw_md = skill_md.read_text(encoding="utf-8")
            rendered_md = (
                raw_md.replace("{{INSTALL_DIR}}", str(install_dir))
                .replace("{{VOICE_CLI}}", str(cli_bat))
            )
            skill_md.write_text(rendered_md, encoding="utf-8")
            desc = _extract_skill_description(rendered_md)
            cache_updated = update_workbuddy_skill_cache(wb_dir, skill_md, desc, remove=False)
        skill_installed = True

    # 5. Also register STDIO MCP server in ~/.workbuddy/mcp.json (best-effort bonus)
    mcp_json_path = wb_dir / "mcp.json"
    mcp_data: dict[str, Any] = {"mcpServers": {}}
    if mcp_json_path.is_file():
        try:
            mcp_data = json.loads(mcp_json_path.read_text(encoding="utf-8-sig"))
            if not isinstance(mcp_data, dict):
                mcp_data = {"mcpServers": {}}
            mcp_data.setdefault("mcpServers", {})
        except Exception:
            mcp_data = {"mcpServers": {}}

    mcp_script = eng_dir / "mcp_server.py"
    mcp_data["mcpServers"][MCP_SERVER_NAME] = {
        "type": "stdio",
        "command": str(portable_py),
        "args": ["-u", str(mcp_script)],
        "env": {
            "AI_VOICE_BASE": str(install_dir),
            "PYTHONUTF8": "1",
        },
    }
    mcp_json_path.write_text(
        json.dumps(mcp_data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    return {
        "ok": True,
        "relocated": relocated,
        "voice_cli": str(cli_bat),
        "effective_nas": effective_nas,
        "skill_installed": skill_installed,
        "skill_cache_updated": cache_updated,
        "skill_dir": str(dst_skill),
        "mcp_json": str(mcp_json_path),
    }


def uninstall_workbuddy() -> dict[str, Any]:
    wb_dir = Path.home() / ".workbuddy"
    mcp_json_path = wb_dir / "mcp.json"
    removed_mcp = False
    if mcp_json_path.is_file():
        try:
            mcp_data = json.loads(mcp_json_path.read_text(encoding="utf-8-sig"))
            if isinstance(mcp_data, dict) and MCP_SERVER_NAME in mcp_data.get("mcpServers", {}):
                del mcp_data["mcpServers"][MCP_SERVER_NAME]
                mcp_json_path.write_text(
                    json.dumps(mcp_data, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
                removed_mcp = True
        except Exception:
            pass

    dst_skill = wb_dir / "skills" / SKILL_NAME
    removed_skill = False
    if dst_skill.exists():
        shutil.rmtree(dst_skill, ignore_errors=True)
        removed_skill = True
    update_workbuddy_skill_cache(wb_dir, dst_skill / "SKILL.md", "", remove=True)

    return {"ok": True, "removed_mcp": removed_mcp, "removed_skill": removed_skill}


def main() -> None:
    parser = argparse.ArgumentParser(description="Configure local AI Voice Dubbing for WorkBuddy")
    parser.add_argument("--install-dir", default="")
    parser.add_argument("--engine-dir", default="")
    parser.add_argument("--nas-root", default=DEFAULT_UNC_NAS)
    parser.add_argument("--admin-host-url", default=os.environ.get("AI_VOICE_ADMIN_URL", ""))
    parser.add_argument("--skip-relocate", action="store_true")
    parser.add_argument("--uninstall", action="store_true")
    args = parser.parse_args()

    if args.uninstall:
        res = uninstall_workbuddy()
    else:
        if not args.install_dir:
            raise ValueError("--install-dir is required")
        eng = Path(args.engine_dir) if args.engine_dir else None
        res = register_workbuddy(
            Path(args.install_dir),
            args.nas_root,
            args.admin_host_url,
            engine_dir=eng,
            skip_relocate=args.skip_relocate,
        )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
