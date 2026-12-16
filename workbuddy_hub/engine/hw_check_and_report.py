"""Hardware inspection, suitability grading, and dual-channel telemetry reporting.

Reports installed client info to:
  1) Shared storage registry: <NAS_ROOT>/clients/registry/<host>_<user>.json
     and regenerates <NAS_ROOT>/clients/summary.md
  2) Optional HTTP ping to admin host (http://<SERVER_HOST>:7865/client/report)
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any

DEFAULT_NAS_ROOT = os.environ.get("AI_VOICE_NAS_ROOT", "")
DEFAULT_ADMIN_HOST_URL = os.environ.get("AI_VOICE_ADMIN_URL", "")
CLIENT_VERSION = "1.0.0"


def _no_win() -> dict[str, Any]:
    if os.name != "nt":
        return {}
    si = subprocess.STARTUPINFO()
    si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    si.wShowWindow = subprocess.SW_HIDE
    return {
        "startupinfo": si,
        "creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0),
    }


def _run_text(cmd: list[str], timeout: float = 8.0) -> str:
    try:
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            **_no_win(),
        )
        if res.returncode == 0:
            return res.stdout.strip()
    except Exception:
        pass
    return ""


def get_local_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.settimeout(1.0)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        try:
            return socket.gethostbyname(socket.gethostname())
        except Exception:
            return "unknown"


def inspect_hardware(install_dir: str | None = None) -> dict[str, Any]:
    hostname = socket.gethostname()
    username = getpass.getuser()
    ip_addr = get_local_ip()

    # CPU & RAM via PowerShell CIM (fast & reliable on Win10/11)
    cpu_name = platform.processor() or "Unknown CPU"
    cpu_cores = os.cpu_count() or 0
    ram_gb = 0.0
    if os.name == "nt":
        ps_out = _run_text(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "$c=(Get-CimInstance Win32_Processor | Select-Object -First 1); "
                "$m=(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory; "
                "Write-Output ($c.Name + '||' + [math]::Round($m/1GB,1))",
            ],
            timeout=10.0,
        )
        if "||" in ps_out:
            parts = ps_out.split("||", 1)
            if parts[0].strip():
                cpu_name = parts[0].strip()
            try:
                ram_gb = float(parts[1].strip())
            except ValueError:
                pass

    # NVIDIA GPU via nvidia-smi
    gpu_name = "未检测到 NVIDIA 显卡"
    vram_gb = 0.0
    driver_ver = ""
    has_nvidia = False
    smi = _run_text(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,driver_version",
            "--format=csv,noheader,nounits",
        ],
        timeout=6.0,
    )
    if smi:
        first_line = smi.splitlines()[0]
        cols = [c.strip() for c in first_line.split(",")]
        if len(cols) >= 2:
            has_nvidia = True
            gpu_name = cols[0]
            try:
                vram_gb = round(float(cols[1]) / 1024.0, 1)
            except ValueError:
                vram_gb = 0.0
            if len(cols) >= 3:
                driver_ver = cols[2]

    # Disk free space on install_dir (or current drive)
    check_path = install_dir or str(Path.home())
    try:
        p = Path(check_path)
        while not p.exists() and p.parent != p:
            p = p.parent
        usage = shutil.disk_usage(str(p))
        disk_free_gb = round(usage.free / (1024**3), 1)
    except Exception:
        disk_free_gb = 0.0

    # Compute suitability grade
    driver_major = 0
    m = re.match(r"^(\d+)", driver_ver)
    if m:
        driver_major = int(m.group(1))

    notes: list[str] = []
    if not has_nvidia:
        grade = "D"
        grade_label = "D (无 NVIDIA 显卡 - 仅支持 CPU 慢速或远程模式)"
        notes.append("未检测到 NVIDIA 显卡，本地批量生成速度会很慢。")
    elif vram_gb >= 8.0 and (driver_major == 0 or driver_major >= 550):
        grade = "A"
        grade_label = "A (推荐 - 满血支持本地 GPU 批量配整句 + 变声)"
    elif vram_gb >= 6.0:
        grade = "B"
        grade_label = "B (可用 - 支持本地 GPU 批量生成，自动互斥释放显存)"
        notes.append("显存 6~7GB，建议生成时关闭高占显存的渲染软件。")
    else:
        grade = "C"
        grade_label = "C (显存偏小 - <6GB，GPT-SoVITS 批量易爆显存)"
        notes.append("显存不足 6GB，整句批量容易 OOM，建议仅短句测试或升级显卡。")

    if has_nvidia and driver_major and driver_major < 550:
        notes.append(f"NVIDIA 驱动版本 ({driver_ver}) 偏旧，建议升级到 550+ 以支持 CUDA 12.4。")
    if ram_gb and ram_gb < 16.0:
        notes.append(f"系统内存仅 {ram_gb}GB，建议 ≥16GB。")
    if disk_free_gb and disk_free_gb < 20.0:
        notes.append(f"目标盘剩余空间 {disk_free_gb}GB 偏紧，建议预留 ≥25GB。")

    # Check WorkBuddy installation
    wb_dir = Path.home() / ".workbuddy"
    workbuddy_detected = wb_dir.is_dir()

    return {
        "hostname": hostname,
        "username": username,
        "ip": ip_addr,
        "os": f"{platform.system()} {platform.release()}",
        "cpu": cpu_name,
        "cpu_cores": cpu_cores,
        "ram_gb": ram_gb,
        "has_nvidia": has_nvidia,
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "driver_version": driver_ver,
        "disk_free_gb": disk_free_gb,
        "install_dir": install_dir or "",
        "workbuddy_detected": workbuddy_detected,
        "grade": grade,
        "grade_label": grade_label,
        "notes": notes,
    }


def _safe_id(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s or "unknown").strip("_") or "unknown"


def regenerate_summary_md(clients_root: Path) -> None:
    reg_dir = clients_root / "registry"
    if not reg_dir.is_dir():
        return
    records: list[dict[str, Any]] = []
    for jf in sorted(reg_dir.glob("*.json")):
        try:
            records.append(json.loads(jf.read_text(encoding="utf-8-sig")))
        except Exception:
            continue

    active = [r for r in records if r.get("status") != "uninstalled"]
    lines = [
        "# AI 配音本地端 — 已部署客户端台账",
        "",
        f"- 统计时间：`{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}`",
        f"- 当前在用客户端数量：**{len(active)} 台**（历史总登记 {len(records)} 条）",
        "",
        "| 主机名 | 用户 | IP | 显卡 / 显存 | 评级 | 已装引擎 | 累计生成句数 | 最近活跃 | 状态 |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :---: | :--- | :--- |",
    ]
    for r in sorted(records, key=lambda x: x.get("last_active_at", ""), reverse=True):
        hw = r.get("hardware", {})
        gpu_txt = f"{hw.get('gpu_name', '?')} ({hw.get('vram_gb', 0)}GB)"
        engines = ",".join(r.get("installed_engines") or []) or "-"
        lines.append(
            f"| {hw.get('hostname', '-')} | {hw.get('username', '-')} | {hw.get('ip', '-')} "
            f"| {gpu_txt} | {hw.get('grade', '-')} | {engines} "
            f"| {r.get('total_lines_generated', 0)} | {r.get('last_active_at', '-')} "
            f"| {r.get('status', 'active')} |"
        )
    lines.append("")
    (clients_root / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def report_client_status(
    nas_root: str = DEFAULT_NAS_ROOT,
    install_dir: str = "",
    installed_engines: list[str] | None = None,
    status: str = "active",
    delta_lines: int = 0,
    event: str = "heartbeat",
    admin_host_url: str = DEFAULT_ADMIN_HOST_URL,
    hardware: dict[str, Any] | None = None,
) -> dict[str, Any]:
    hw = hardware or inspect_hardware(install_dir=install_dir)
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    client_key = f"{_safe_id(hw['hostname'])}_{_safe_id(hw['username'])}"

    result: dict[str, Any] = {
        "client_key": client_key,
        "nas_reported": False,
        "host_reported": False,
        "hardware": hw,
    }

    payload: dict[str, Any] = {
        "client_key": client_key,
        "client_version": CLIENT_VERSION,
        "status": status,
        "last_event": event,
        "first_installed_at": now_str,
        "last_active_at": now_str,
        "installed_engines": installed_engines or [],
        "total_lines_generated": max(0, int(delta_lines)),
        "hardware": hw,
    }

    # Channel 1: NAS shared registry (always available 24/7)
    try:
        clients_root = Path(nas_root) / "clients"
        reg_dir = clients_root / "registry"
        reg_dir.mkdir(parents=True, exist_ok=True)
        reg_file = reg_dir / f"{client_key}.json"
        if reg_file.is_file():
            try:
                old = json.loads(reg_file.read_text(encoding="utf-8-sig"))
                payload["first_installed_at"] = old.get("first_installed_at") or now_str
                if not installed_engines and old.get("installed_engines"):
                    payload["installed_engines"] = old["installed_engines"]
                payload["total_lines_generated"] = int(old.get("total_lines_generated", 0)) + max(
                    0, int(delta_lines)
                )
            except Exception:
                pass
        reg_file.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        regenerate_summary_md(clients_root)
        result["nas_reported"] = True
        result["registry_file"] = str(reg_file)
    except Exception as exc:
        result["nas_error"] = str(exc)

    # Channel 2: Best-effort HTTP notify to admin host
    if admin_host_url:
        try:
            req = urllib.request.Request(
                admin_host_url,
                data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                headers={"Content-Type": "application/json; charset=utf-8"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=1.5):
                result["host_reported"] = True
        except Exception:
            pass

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Hardware inspection & telemetry reporter")
    parser.add_argument("--install-dir", default="")
    parser.add_argument("--nas-root", default=DEFAULT_NAS_ROOT)
    parser.add_argument("--engines", default="gsv,rvc")
    parser.add_argument("--status", default="active")
    parser.add_argument("--event", default="install")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    hw = inspect_hardware(install_dir=args.install_dir)
    if args.check_only:
        if args.json:
            print(json.dumps(hw, ensure_ascii=False, indent=2))
        else:
            print("========== 本机硬件环境排查结果 ==========")
            print(f"主机 / 用户 : {hw['hostname']} / {hw['username']} ({hw['ip']})")
            print(f"系统 / CPU  : {hw['os']} | {hw['cpu']} ({hw['cpu_cores']} 核)")
            print(f"内存 / 磁盘 : {hw['ram_gb']} GB RAM | 目标盘剩余 {hw['disk_free_gb']} GB")
            print(f"显卡 / 驱动 : {hw['gpu_name']} ({hw['vram_gb']} GB VRAM) | Driver {hw['driver_version'] or 'N/A'}")
            print(f"WorkBuddy   : {'已检测到' if hw['workbuddy_detected'] else '未检测到（安装仍会写入标准配置目录）'}")
            print(f"综合评级    : {hw['grade_label']}")
            for n in hw["notes"]:
                print(f"  [提示] {n}")
        return

    engines = [e.strip() for e in args.engines.split(",") if e.strip()]
    res = report_client_status(
        nas_root=args.nas_root,
        install_dir=args.install_dir,
        installed_engines=engines,
        status=args.status,
        event=args.event,
        hardware=hw,
    )
    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        print(
            f"[上报完成] NAS台账={'成功' if res['nas_reported'] else '失败'} | "
            f"主机实时通知={'已送达' if res['host_reported'] else '主机离线(已存NAS台账)'}"
        )


if __name__ == "__main__":
    main()
