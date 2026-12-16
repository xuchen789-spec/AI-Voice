"""Build distributable client installer package for other DaVinci Resolve workstations."""

from __future__ import annotations

import json
import os
import shutil
import zipfile
from pathlib import Path

BRIDGE_DIR = Path(__file__).resolve().parent
AI_VOICE_ROOT = Path(os.environ.get("AI_VOICE_BASE") or BRIDGE_DIR.parent)
FFMPEG_SRC = AI_VOICE_ROOT / "tools" / "ffmpeg" / "bin" / "ffmpeg.exe"
DIST_ROOT = AI_VOICE_ROOT / "dist"
PKG_DIR = DIST_ROOT / "DaVinci_AI_Voice_Client"
ZIP_PATH = DIST_ROOT / "DaVinci_AI_Voice_Client_v1.1.zip"

DEFAULT_SERVER_URL = os.environ.get("AI_VOICE_SERVER_URL", "http://127.0.0.1:7865")

# Static entry script copied directly into Resolve Utility folder (no string interpolation bugs!)
WIN_ENTRY_PY = """# DaVinci Resolve Workspace -> Scripts -> Utility -> AI_Voice_Bridge
import os
import runpy
import traceback

_install_dir = os.path.join(os.environ.get("LOCALAPPDATA", ""), "AI_Voice_Bridge")
_target = os.path.join(_install_dir, "resolve_ui.py")
_err_log = os.path.join(_install_dir, "last_error.log")

try:
    if not os.path.isfile(_target):
        raise FileNotFoundError("AI_Voice_Bridge client not found: " + _target)
    _mod = runpy.run_path(_target, run_name="ai_voice_bridge_menu")
    _mod["launch_ui"](
        resolve_obj=globals().get("resolve"),
        fusion_obj=globals().get("fusion"),
        bmd_obj=globals().get("bmd"),
    )
except Exception:
    tb = traceback.format_exc()
    print("[AI_Voice_Bridge ERROR]\\n" + tb)
    try:
        os.makedirs(_install_dir, exist_ok=True)
        with open(_err_log, "w", encoding="utf-8") as _f:
            _f.write(tb)
    except Exception:
        pass
"""

INSTALL_WIN_BAT = r"""@echo off
setlocal EnableDelayedExpansion

echo ==============================================================
echo     达芬奇 AI 音色桥接插件 (Applio RVC + GPT-SoVITS) 一键安装 v1.1
echo ==============================================================
echo.

set "SRC=%~dp0payload"
if not exist "%SRC%\resolve_ui.py" (
    echo [错误] 未找到 payload\resolve_ui.py，请先完整解压压缩包再运行！
    pause
    exit /b 1
)

set "DEFAULT_URL=http://127.0.0.1:7865"
echo 请输入 AI 推理服务器地址（直接按回车使用默认: %DEFAULT_URL%）
set /p "SERVER_URL=服务器地址 [%DEFAULT_URL%]: "
if "%SERVER_URL%"=="" set "SERVER_URL=%DEFAULT_URL%"

set "INSTALL_DIR=%LOCALAPPDATA%\AI_Voice_Bridge"
set "RESOLVE_SCRIPTS=%APPDATA%\Blackmagic Design\DaVinci Resolve\Support\Fusion\Scripts\Utility"

echo.
echo [1/5] 正在复制客户端文件与内置 ffmpeg 到: %INSTALL_DIR%
if not exist "%INSTALL_DIR%\bin" mkdir "%INSTALL_DIR%\bin"
copy /Y "%SRC%\resolve_ui.py" "%INSTALL_DIR%\resolve_ui.py" >nul
copy /Y "%SRC%\bin\ffmpeg.exe" "%INSTALL_DIR%\bin\ffmpeg.exe" >nul

echo [2/5] 正在生成客户端配置 client_config.json (UTF-8 无 BOM)...
powershell -NoProfile -ExecutionPolicy Bypass -Command "$cfgPath = Join-Path $env:LOCALAPPDATA 'AI_Voice_Bridge\client_config.json'; $outDir = Join-Path ([Environment]::GetFolderPath('MyDocuments')) 'AI_Voice_Outputs'; $cfg = [ordered]@{ server_url = '%SERVER_URL%'.TrimEnd('/'); output_dir = $outDir; ffmpeg_path = 'bin\ffmpeg.exe'; ffprobe_path = ''; target_track_name = 'AI_Voice'; media_pool_bin_name = 'AI_Voice'; auto_start_local_server = $false; default_mute_original = $true; default_add_fades = $true; default_fade_frames = 1; default_clip_color = 'Purple' }; $json = ($cfg | ConvertTo-Json -Depth 4); [System.IO.File]::WriteAllText($cfgPath, $json, [System.Text.UTF8Encoding]::new($false))"

echo [3/5] 正在写入达芬奇菜单脚本入口...
if not exist "%RESOLVE_SCRIPTS%" mkdir "%RESOLVE_SCRIPTS%"
copy /Y "%SRC%\AI_Voice_Bridge.py" "%RESOLVE_SCRIPTS%\AI_Voice_Bridge.py" >nul

echo [4/5] 正在检测本机 Python 3（达芬奇运行 .py 脚本需要系统已安装 64 位 Python 3）...
powershell -NoProfile -ExecutionPolicy Bypass -Command "$py = Get-Command python,python3,py -ErrorAction SilentlyContinue | Select-Object -First 1; if ($py) { $v = & $py.Source --version 2>&1; Write-Host ('[Python 检测] 已找到: ' + $v) -ForegroundColor Green } else { Write-Host '[重要警告] 未在系统 PATH 中检测到 Python 3！如果达芬奇点击脚本无反应，请安装 64 位 Python 3.10~3.12（安装时勾选 Add python.exe to PATH）后重启达芬奇。' -ForegroundColor Red }"

echo [5/5] 正在检测 AI 推理服务器连通性 (%SERVER_URL%) ...
powershell -NoProfile -ExecutionPolicy Bypass -Command "try { $r = Invoke-RestMethod -Uri ('%SERVER_URL%'.TrimEnd('/') + '/health') -TimeoutSec 3; Write-Host ('[连通成功] 已连接 GPU 服务器: ' + $r.device) -ForegroundColor Green } catch { Write-Host '[提示] 暂未连上服务器（插件已安装完成）。请确认主机已运行 start_server.bat 且已开放 7865 防火墙端口。' -ForegroundColor Yellow }"

echo.
echo ==============================================================
echo   安装完成！（安装包文件夹现在可以安全删除）
echo.
echo   使用方法：
echo   1. 重启或打开 DaVinci Resolve（需 Studio 21.0.4+）
echo   2. 在时间线选中音频片段（或带音频的视频片段）
echo   3. 菜单栏点: Workspace -^> Scripts -^> Utility -^> AI_Voice_Bridge
echo   4. 如未弹出窗口，可打开 Workspace -^> Console 查看报错，
echo      或查看日志: %LOCALAPPDATA%\AI_Voice_Bridge\last_error.log
echo ==============================================================
pause
"""

UNINSTALL_WIN_BAT = r"""@echo off
echo 正在卸载达芬奇 AI 音色桥接插件...
set "INSTALL_DIR=%LOCALAPPDATA%\AI_Voice_Bridge"
set "ENTRY=%APPDATA%\Blackmagic Design\DaVinci Resolve\Support\Fusion\Scripts\Utility\AI_Voice_Bridge.py"

if exist "%ENTRY%" del /F /Q "%ENTRY%"
if exist "%INSTALL_DIR%" rmdir /S /Q "%INSTALL_DIR%"

echo [完成] 已卸载 AI 音色桥接插件（不会删除已生成的音频成品）。
pause
"""

INSTALL_MAC_SH = r"""#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
DEFAULT_URL="http://127.0.0.1:7865"

echo "=============================================================="
echo "  达芬奇 AI 音色桥接插件 (macOS) 一键安装 v1.1"
echo "=============================================================="
read -r -p "AI 推理服务器地址 [${DEFAULT_URL}]: " SERVER_URL
SERVER_URL="${SERVER_URL:-$DEFAULT_URL}"
SERVER_URL="${SERVER_URL%/}"

INSTALL_DIR="$HOME/Library/Application Support/AI_Voice_Bridge"
RESOLVE_SCRIPTS="$HOME/Library/Application Support/Blackmagic Design/DaVinci Resolve/Fusion/Scripts/Utility"

mkdir -p "$INSTALL_DIR" "$RESOLVE_SCRIPTS"
cp "$SCRIPT_DIR/payload/resolve_ui.py" "$INSTALL_DIR/resolve_ui.py"

cat > "$INSTALL_DIR/client_config.json" <<EOF
{
  "server_url": "${SERVER_URL}",
  "output_dir": "${HOME}/Documents/AI_Voice_Outputs",
  "ffmpeg_path": "",
  "ffprobe_path": "",
  "target_track_name": "AI_Voice",
  "media_pool_bin_name": "AI_Voice",
  "auto_start_local_server": false,
  "default_mute_original": true,
  "default_add_fades": true,
  "default_fade_frames": 1,
  "default_clip_color": "Purple"
}
EOF

cat > "$RESOLVE_SCRIPTS/AI_Voice_Bridge.py" <<EOF
# DaVinci Resolve Workspace -> Scripts -> Utility -> AI_Voice_Bridge
import runpy

_mod = runpy.run_path(
    r"${INSTALL_DIR}/resolve_ui.py",
    run_name="ai_voice_bridge_menu",
)
_mod["launch_ui"](
    resolve_obj=globals().get("resolve"),
    fusion_obj=globals().get("fusion"),
    bmd_obj=globals().get("bmd"),
)
EOF

if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "[提示] 未检测到 ffmpeg，请先运行: brew install ffmpeg"
fi

echo "[完成] 请在 DaVinci Resolve 菜单点击: Workspace -> Scripts -> Utility -> AI_Voice_Bridge"
"""

README_TXT = """==============================================================
    达芬奇 AI 音色桥接插件 — 剪辑机安装说明 (v1.1)
==============================================================

一、前置条件
  1. DaVinci Resolve Studio 21.0.4 及以上。
  2. 达芬奇运行 .py 脚本需要系统已安装 64 位 Python 3（推荐 Python 3.10~3.12，
     安装时勾选 Add python.exe to PATH）。不需要安装任何第三方库、PyTorch 或 CUDA。

二、Windows 剪辑机安装步骤
  1. 将本压缩包完整解压（不要在压缩包预览界面里直接双击）。
  2. 双击运行「双击安装_Windows.bat」。
  3. 提示输入服务器地址时，输入局域网推理主机地址（例如 http://<SERVER_HOST>:7865）。
  4. 安装完成后即可删除解压文件夹。

三、在达芬奇中使用
  1. 打开工程，在时间线选中一个或多个音频片段（选视频块也会自动找链接音频）。
  2. 点击顶部菜单：Workspace -> Scripts -> Utility -> AI_Voice_Bridge
  3. 推荐在 Keyboard Customization 中搜索 AI_Voice_Bridge 绑定快捷键（如 Alt+V）。
  4. 多人协作工程建议点底部「成品目录」右侧的「浏览...」选到局域网共享盘目录。

四、排查方法（如果点击菜单没弹出窗口）
  1. 在达芬奇顶部菜单打开 Workspace -> Console，切到 Py3 查看报错信息。
  2. 若 Console 提示找不到 Python 3，安装 64 位 Python 3.10~3.12 后重启达芬奇即可。
  3. 也可查看 %LOCALAPPDATA%\\AI_Voice_Bridge\\last_error.log。
"""


def main() -> None:
    if not FFMPEG_SRC.is_file():
        raise FileNotFoundError(f"Missing ffmpeg binary: {FFMPEG_SRC}")
    if PKG_DIR.exists():
        shutil.rmtree(PKG_DIR)

    payload_dir = PKG_DIR / "payload"
    bin_dir = payload_dir / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)

    shutil.copy2(BRIDGE_DIR / "resolve_ui.py", payload_dir / "resolve_ui.py")
    shutil.copy2(FFMPEG_SRC, bin_dir / "ffmpeg.exe")
    (payload_dir / "AI_Voice_Bridge.py").write_bytes(
        WIN_ENTRY_PY.replace("\r\n", "\n").replace("\n", "\r\n").encode("utf-8")
    )

    default_client_cfg = {
        "server_url": DEFAULT_SERVER_URL,
        "output_dir": "",
        "ffmpeg_path": r"bin\ffmpeg.exe",
        "ffprobe_path": "",
        "target_track_name": "AI_Voice",
        "media_pool_bin_name": "AI_Voice",
        "auto_start_local_server": False,
        "default_mute_original": True,
        "default_add_fades": True,
        "default_fade_frames": 1,
        "default_clip_color": "Purple",
    }
    (payload_dir / "client_config.json").write_text(
        json.dumps(default_client_cfg, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    (PKG_DIR / "双击安装_Windows.bat").write_bytes(
        INSTALL_WIN_BAT.replace("\r\n", "\n").replace("\n", "\r\n").encode("gbk")
    )
    (PKG_DIR / "双击卸载_Windows.bat").write_bytes(
        UNINSTALL_WIN_BAT.replace("\r\n", "\n").replace("\n", "\r\n").encode("gbk")
    )
    (PKG_DIR / "install_mac.sh").write_bytes(
        INSTALL_MAC_SH.replace("\r\n", "\n").encode("utf-8")
    )
    (PKG_DIR / "安装说明.txt").write_bytes(
        README_TXT.replace("\r\n", "\n").replace("\n", "\r\n").encode("utf-8")
    )

    DIST_ROOT.mkdir(parents=True, exist_ok=True)
    # Remove old broken v1.0 zip to avoid confusion
    old_zip = DIST_ROOT / "DaVinci_AI_Voice_Client_v1.0.zip"
    if old_zip.exists():
        old_zip.unlink()
    if ZIP_PATH.exists():
        ZIP_PATH.unlink()

    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for file_path in sorted(PKG_DIR.rglob("*")):
            if file_path.is_file():
                arcname = Path(PKG_DIR.name) / file_path.relative_to(PKG_DIR)
                zf.write(file_path, arcname.as_posix())

    size_mb = ZIP_PATH.stat().st_size / (1024 * 1024)
    print(f"Built package: {ZIP_PATH} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
