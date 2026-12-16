"""View all installed local AI Voice clients registered on NAS."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

DEFAULT_NAS_ROOT = os.environ.get("AI_VOICE_NAS_ROOT", "")


def main() -> None:
    parser = argparse.ArgumentParser(description="Display installed AI Voice client statistics")
    parser.add_argument("--nas-root", default=DEFAULT_NAS_ROOT)
    args = parser.parse_args()

    reg_dir = Path(args.nas_root) / "clients" / "registry"
    if not reg_dir.is_dir():
        print(f"尚未发现客户端登记目录: {reg_dir}")
        return

    records = []
    for jf in sorted(reg_dir.glob("*.json")):
        try:
            records.append(json.loads(jf.read_text(encoding="utf-8-sig")))
        except Exception:
            continue

    active = [r for r in records if r.get("status") != "uninstalled"]
    total_lines = sum(int(r.get("total_lines_generated", 0)) for r in records)

    print("=============================================================================")
    print(f"  AI 配音本地端 — 客户端部署统计 ({args.nas_root})")
    print(f"  当前在用电脑: {len(active)} 台 | 历史登记: {len(records)} 条 | 累计生成: {total_lines} 句")
    print("=============================================================================")
    if not records:
        print("  暂无已安装客户端记录。")
        return

    for idx, r in enumerate(sorted(records, key=lambda x: x.get("last_active_at", ""), reverse=True), 1):
        hw = r.get("hardware", {})
        engines = ",".join(r.get("installed_engines") or []) or "-"
        print(
            f"[{idx}] {hw.get('hostname', '?')} ({hw.get('username', '?')} | {hw.get('ip', '?')}) "
            f"- 状态: {r.get('status', 'active')} | 评级: {hw.get('grade', '?')}"
        )
        print(
            f"    显卡: {hw.get('gpu_name', '?')} ({hw.get('vram_gb', 0)}GB VRAM, Driver {hw.get('driver_version', '-')}) "
            f"| 内存: {hw.get('ram_gb', 0)}GB"
        )
        print(
            f"    引擎: {engines} | 累计生成: {r.get('total_lines_generated', 0)} 句 "
            f"| 首次安装: {r.get('first_installed_at', '-')} | 最近活跃: {r.get('last_active_at', '-')}"
        )
        if hw.get("notes"):
            print(f"    提示: {' ; '.join(hw['notes'])}")
        print()


if __name__ == "__main__":
    main()
