"""Sync trimmed inference runtime + client installers to shared NAS storage."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
from pathlib import Path

AI_VOICE_ROOT = Path(os.environ.get("AI_VOICE_BASE") or Path(__file__).resolve().parents[1])
ENGINE_SRC = AI_VOICE_ROOT / "workbuddy_hub" / "engine"
DEFAULT_NAS_ROOT = os.environ.get("AI_VOICE_NAS_ROOT", "")

INSTALL_CLIENT_BAT = r"""@echo off
setlocal EnableDelayedExpansion

set "NAS_ROOT=%~dp0"
if "%NAS_ROOT:~-1%"=="\" set "NAS_ROOT=%NAS_ROOT:~0,-1%"
set "RUNTIME_SRC=%NAS_ROOT%\runtime"

echo ======================================================================
echo   WorkBuddy 本地 GPU 批量配音端 — 一键安装与硬件自检
echo   分发中心: %NAS_ROOT%
echo ======================================================================
echo.

if not exist "%RUNTIME_SRC%\engine\hw_check_and_report.py" (
    echo [错误] 未找到 NAS 分发底座，请确认共享路径 %NAS_ROOT% 完整可访问！
    pause
    exit /b 1
)

rem Locate portable Python on NAS for pre-install hardware check
set "NAS_PY="
for /d %%D in ("%RUNTIME_SRC%\python\cpython-3.10*") do (
    if exist "%%~fD\python.exe" set "NAS_PY=%%~fD\python.exe"
)
if not defined NAS_PY (
    echo [错误] 未在 NAS runtime\python 中找到便携 Python！
    pause
    exit /b 1
)

echo [步骤 1/6] 正在进行本机硬件与驱动排查...
echo.
"%NAS_PY%" "%RUNTIME_SRC%\engine\hw_check_and_report.py" --check-only
echo.

set "DEFAULT_DIR=D:\AI_Voice_Local"
if not exist "D:\" set "DEFAULT_DIR=C:\AI_Voice_Local"
echo 请输入本地安装目录（需预留约 15~25GB 空间，建议不要放在 C 盘系统目录）
set /p "INSTALL_DIR=安装路径 [%DEFAULT_DIR%]: "
if "!INSTALL_DIR!"=="" set "INSTALL_DIR=%DEFAULT_DIR%"

echo.
echo 请选择需要部署的本地推理引擎：
echo   [1] 仅整句批量配音 (GPT-SoVITS v2ProPlus，约 12GB，推荐默认)
echo   [2] 完整双引擎 (GPT-SoVITS 整句 + Applio RVC 变声，约 21GB)
set /p "MODE=请选择 [默认 1]: "
if "!MODE!"=="" set "MODE=1"

set "ENGINES=gsv"
if "!MODE!"=="2" set "ENGINES=gsv,rvc"

echo.
echo [步骤 2/6] 正在从 NAS 多线程同步精简推理底座到 !INSTALL_DIR! ...
echo           （内网千兆约需 1~3 分钟，支持断点续传与后续增量更新）
if not exist "!INSTALL_DIR!" mkdir "!INSTALL_DIR!"

robocopy "%RUNTIME_SRC%\python" "!INSTALL_DIR!\python" /MIR /MT:16 /R:2 /W:2 /NFL /NDL /NJH /NJS
if !errorlevel! geq 8 goto :COPY_FAIL

robocopy "%RUNTIME_SRC%\tools" "!INSTALL_DIR!\tools" /MIR /MT:16 /R:2 /W:2 /NFL /NDL /NJH /NJS
if !errorlevel! geq 8 goto :COPY_FAIL

robocopy "%RUNTIME_SRC%\engine" "!INSTALL_DIR!\engine" /MIR /MT:16 /R:2 /W:2 /NFL /NDL /NJH /NJS
if !errorlevel! geq 8 goto :COPY_FAIL

echo   - 正在同步 GPT-SoVITS 推理内核...
robocopy "%RUNTIME_SRC%\GPT-SoVITS" "!INSTALL_DIR!\GPT-SoVITS" /MIR /MT:16 /R:2 /W:2 /NFL /NDL /NJH /NJS
if !errorlevel! geq 8 goto :COPY_FAIL

if "!MODE!"=="2" (
    echo   - 正在同步 Applio RVC 推理内核...
    robocopy "%RUNTIME_SRC%\Applio" "!INSTALL_DIR!\Applio" /MIR /MT:16 /R:2 /W:2 /NFL /NDL /NJH /NJS
    if !errorlevel! geq 8 goto :COPY_FAIL
)

set "LOCAL_PY="
for /d %%D in ("!INSTALL_DIR!\python\cpython-3.10*") do (
    if exist "%%~fD\python.exe" set "LOCAL_PY=%%~fD\python.exe"
)

echo.
echo [步骤 3/6] 正在重定位本地虚拟环境并自动配置 WorkBuddy MCP 与 Skill ...
"!LOCAL_PY!" "!INSTALL_DIR!\engine\setup_workbuddy.py" --install-dir "!INSTALL_DIR!" --nas-root "%NAS_ROOT%"
if !errorlevel! neq 0 goto :SETUP_FAIL

echo.
echo [步骤 4/6] 正在验证本地 GPU 与 PyTorch CUDA 环境...
"!INSTALL_DIR!\GPT-SoVITS\.venv\Scripts\python.exe" -c "import torch; print('  GPT-SoVITS PyTorch:', torch.__version__, '| CUDA 可用:', torch.cuda.is_available(), '| 设备:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"

echo.
echo [步骤 5/6] 正在从 NAS 同步最新音色模型包到本机...
"!LOCAL_PY!" "!INSTALL_DIR!\engine\model_sync.py" --nas-root "%NAS_ROOT%" --local-models "!INSTALL_DIR!\models"

echo.
echo [步骤 6/6] 正在向主机与 NAS 台账上报本机安装与硬件信息...
"!LOCAL_PY!" "!INSTALL_DIR!\engine\hw_check_and_report.py" --install-dir "!INSTALL_DIR!" --nas-root "%NAS_ROOT%" --engines "!ENGINES!" --status active --event install

echo.
echo ======================================================================
echo   安装完成！请重启 WorkBuddy 使 MCP 工具与技能生效。
echo.
echo   重启 WorkBuddy 后可直接对它说：
echo     “同步一下最新音色，再帮我核对【钉钉/飞书】多维表格并批量配音”
echo ======================================================================
pause
exit /b 0

:COPY_FAIL
echo [错误] 文件同步失败，请检查网络连接或目标盘剩余空间！
pause
exit /b 1

:SETUP_FAIL
echo [错误] WorkBuddy 自动配置失败，请截图联系管理员排查。
pause
exit /b 1
"""

UNINSTALL_CLIENT_BAT = r"""@echo off
setlocal EnableDelayedExpansion
set "NAS_ROOT=%~dp0"
if "%NAS_ROOT:~-1%"=="\" set "NAS_ROOT=%NAS_ROOT:~0,-1%"

echo ======================================================================
echo   卸载 WorkBuddy 本地 AI 配音端
echo ======================================================================
echo.

set "NAS_PY="
for /d %%D in ("%NAS_ROOT%\runtime\python\cpython-3.10*") do (
    if exist "%%~fD\python.exe" set "NAS_PY=%%~fD\python.exe"
)

if defined NAS_PY (
    "%NAS_PY%" "%NAS_ROOT%\runtime\engine\setup_workbuddy.py" --uninstall
    "%NAS_PY%" "%NAS_ROOT%\runtime\engine\hw_check_and_report.py" --nas-root "%NAS_ROOT%" --status uninstalled --event uninstall
)

echo.
echo [完成] 已从 WorkBuddy 移除 ai-voice-dubbing MCP 与技能，并更新主机台账。
echo 如需释放磁盘空间，可手动删除本机的 D:\AI_Voice_Local 文件夹。
pause
"""

USER_GUIDE_MD = """# WorkBuddy 本地 GPU 批量配音端 — 使用说明

本工具让你在**自己的电脑上直接调用本机 GPU**，配合 **WorkBuddy** 读取钉钉 / 飞书多维表格，完成台词比对、增量同步主机训练的最新音色模型、批量生成整句 48kHz WAV 配音。

---

## 一、一键安装

1. 打开局域网共享目录：`<SHARED_STORAGE_ROOT>`
2. 双击 **`双击安装_WorkBuddy本地配音端.bat`**。
3. 安装脚本会自动完成：
   - **本机硬件排查**（显卡型号、显存大小、驱动版本、空间检测并给出适配评级）；
   - **多线程同步精简本地推理引擎**（默认装到 `D:\\AI_Voice_Local`，可选仅装整句引擎约 12GB 或双引擎约 21GB）；
   - **自动配置 WorkBuddy**：注册本地 MCP 工具 `ai-voice-dubbing` 并安装 `dubbing-batch-producer` 技能；
   - **自动同步全部最新音色模型**；
   - **自动向主机台账上报装机信息**。
4. 安装完成后，**重启 WorkBuddy** 即可生效。

---

## 二、在 WorkBuddy 中日常批量配音

重启 WorkBuddy 后，直接用自然语言发指令即可，例如：

> “先同步一下最新音色，然后读取钉钉/飞书多维表格《XX 第 12 集配音表》，核对哪些句子需要新增或重做，确认后帮我批量生成到 `D:\\Dubbing\\EP12`。”

标准流程（WorkBuddy 会按内置技能自动引导你）：
1. **访问确认**：读取钉钉 / 飞书多维表格前，WorkBuddy 会先向你确认表格来源与筛选范围。
2. **同步音色**：自动从 NAS 增量拉取管理员新训的角色与情绪参考（仅几秒）。
3. **差异比对**：把多维表与输出目录的 `dubbing_manifest.json` 逐条对比，列出 **新增 / 改词 / 模型升级 / 缺失 / 可跳过** 明细表，等你确认后才开始生成。
4. **本地 GPU 批量生成**：自动按角色分组连续跑（不反复重载模型），输出 48kHz 24-bit WAV，并标注超长预警。
5. **命名规则**：文件命名支持灵活模板（如 `{ep}_{shot}_{seq:03d}_{char}.wav`），随时可在对话中指定。
6. **释放显存**：空闲 5 分钟会自动卸载显存；也可以随时对 WorkBuddy 说“释放配音显存”。

---

## 三、后续更新模型或引擎

* **管理员发布了新角色 / 新音色**：无需重装，在 WorkBuddy 里说一句 **“同步最新音色”** 即可秒级增量更新。
* **管理员更新了引擎代码**：重新双击一次 `双击安装_WorkBuddy本地配音端.bat`，增量同步几秒钟即可覆盖升级。
"""


def run_robocopy(src: Path, dst: Path, extra_args: list[str] | None = None) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    cmd = [
        "robocopy",
        str(src),
        str(dst),
        "/MIR",
        "/MT:16",
        "/R:2",
        "/W:2",
        "/NFL",
        "/NDL",
        "/NP",
        "/NJH",
    ]
    if extra_args:
        cmd.extend(extra_args)
    print(f"[SYNC] {src} -> {dst}", flush=True)
    res = subprocess.run(cmd)
    # Robocopy exit codes 0..7 are success; >= 8 indicates failure
    if res.returncode >= 8:
        raise RuntimeError(f"robocopy failed (exit={res.returncode}): {src} -> {dst}")


def sync_runtime(nas_root: str = DEFAULT_NAS_ROOT, include_rvc: bool = True, engine_only: bool = False) -> None:
    nas_path = Path(nas_root)
    runtime_dst = nas_path / "runtime"
    runtime_dst.mkdir(parents=True, exist_ok=True)

    # 1) Always sync engine scripts + WorkBuddy skill
    run_robocopy(ENGINE_SRC, runtime_dst / "engine", ["/XD", "__pycache__"])

    if not engine_only:
        # 2) Sync concrete portable CPython directories (skip symlink dirs to avoid SMB issues)
        py_src_root = AI_VOICE_ROOT / "python"
        py_dst_root = runtime_dst / "python"
        py_dst_root.mkdir(parents=True, exist_ok=True)
        for sub in py_src_root.iterdir():
            if sub.is_dir() and not sub.is_symlink() and sub.name.startswith("cpython-"):
                run_robocopy(sub, py_dst_root / sub.name, ["/XD", "__pycache__"])

        # 3) Sync single ffmpeg.exe
        ff_dst = runtime_dst / "tools" / "ffmpeg" / "bin"
        ff_dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(AI_VOICE_ROOT / "tools" / "ffmpeg" / "bin" / "ffmpeg.exe", ff_dst / "ffmpeg.exe")

        # 4) Sync trimmed GPT-SoVITS inference runtime (exclude 16GB logs & user weights)
        run_robocopy(
            AI_VOICE_ROOT / "GPT-SoVITS",
            runtime_dst / "GPT-SoVITS",
            [
                "/XD",
                "logs",
                "TEMP",
                ".git",
                "__pycache__",
                "GPT_weights",
                "GPT_weights_v2",
                "GPT_weights_v2Pro",
                "GPT_weights_v2ProPlus",
                "GPT_weights_v3",
                "GPT_weights_v4",
                "SoVITS_weights",
                "SoVITS_weights_v2",
                "SoVITS_weights_v2Pro",
                "SoVITS_weights_v2ProPlus",
                "SoVITS_weights_v3",
                "SoVITS_weights_v4",
                "output",
            ],
        )

        # 5) Sync trimmed Applio RVC inference runtime (exclude 6GB logs)
        if include_rvc:
            run_robocopy(
                AI_VOICE_ROOT / "Applio",
                runtime_dst / "Applio",
                [
                    "/XD",
                    "logs",
                    ".git",
                    "__pycache__",
                    "TEMP",
                    "assets\\audios",
                ],
            )

    # 6) Write NAS root installer/uninstaller (.bat in CRLF + GBK) & user guide
    quick_fix_bat = r"""@echo off
setlocal EnableDelayedExpansion
set "NAS_ROOT=%~dp0"
if "%NAS_ROOT:~-1%"=="\" set "NAS_ROOT=%NAS_ROOT:~0,-1%"
set "RUNTIME_SRC=%NAS_ROOT%\runtime"

echo ======================================================================
echo   快速更新引擎与 WorkBuddy 技能注册（已装好底座的电脑专用，仅需 3 秒）
echo ======================================================================
echo.

set "DEFAULT_DIR=D:\AI_Voice_Local"
if not exist "D:\AI_Voice_Local" if exist "C:\AI_Voice_Local" set "DEFAULT_DIR=C:\AI_Voice_Local"
set /p "INSTALL_DIR=本机安装路径 [%DEFAULT_DIR%]: "
if "!INSTALL_DIR!"=="" set "INSTALL_DIR=%DEFAULT_DIR%"

if not exist "!INSTALL_DIR!\GPT-SoVITS" (
    echo [错误] 未在 !INSTALL_DIR! 找到已安装的推理底座，请运行「双击安装_WorkBuddy本地配音端.bat」。
    pause
    exit /b 1
)

echo [1/3] 正在增量更新 engine 脚本...
robocopy "%RUNTIME_SRC%\engine" "!INSTALL_DIR!\engine" /MIR /MT:8 /R:2 /W:2 /NFL /NDL /NJH /NJS
if !errorlevel! geq 8 (
    echo [错误] 同步 engine 失败！
    pause
    exit /b 1
)

set "LOCAL_PY="
for /d %%D in ("!INSTALL_DIR!\python\cpython-3.10*") do (
    if exist "%%~fD\python.exe" set "LOCAL_PY=%%~fD\python.exe"
)

echo [2/3] 正在生成 voice_cli.bat 并刷新 WorkBuddy 技能与缓存...
"!LOCAL_PY!" "!INSTALL_DIR!\engine\setup_workbuddy.py" --install-dir "!INSTALL_DIR!" --nas-root "%NAS_ROOT%" --skip-relocate

echo [3/3] 正在自测本机配音 CLI ...
call "!INSTALL_DIR!\voice_cli.bat" check

echo.
echo ======================================================================
echo   更新完成！请【彻底退出并重启 WorkBuddy】（注意右下角托盘也要退出）
echo   重启后在 WorkBuddy 新建对话，直接输入：
echo     /dubbing-batch-producer 检查本机配音环境和可用音色
echo ======================================================================
pause
"""
    (nas_path / "双击安装_WorkBuddy本地配音端.bat").write_bytes(
        INSTALL_CLIENT_BAT.replace("\r\n", "\n").replace("\n", "\r\n").encode("gbk")
    )
    (nas_path / "双击快速更新WorkBuddy技能_3秒.bat").write_bytes(
        quick_fix_bat.replace("\r\n", "\n").replace("\n", "\r\n").encode("gbk")
    )
    (nas_path / "双击卸载_WorkBuddy本地配音端.bat").write_bytes(
        UNINSTALL_CLIENT_BAT.replace("\r\n", "\n").replace("\n", "\r\n").encode("gbk")
    )
    (nas_path / "使用说明_WorkBuddy批量配音.md").write_text(USER_GUIDE_MD, encoding="utf-8")
    (nas_path / "clients" / "registry").mkdir(parents=True, exist_ok=True)
    print(f"\n[完成] 推理底座与安装脚本已同步到: {nas_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync trimmed runtime to NAS")
    parser.add_argument("--nas-root", default=DEFAULT_NAS_ROOT)
    parser.add_argument("--skip-rvc", action="store_true")
    parser.add_argument("--engine-only", action="store_true", help="Only update engine scripts & installers")
    args = parser.parse_args()
    sync_runtime(nas_root=args.nas_root, include_rvc=not args.skip_rvc, engine_only=args.engine_only)


if __name__ == "__main__":
    main()
