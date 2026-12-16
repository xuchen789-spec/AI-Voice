"""Zero-dependency STDIO MCP Server for WorkBuddy (ai-voice-dubbing).

Implements Model Context Protocol JSON-RPC 2.0 over stdin/stdout (supporting both
newline-delimited JSON and Content-Length framing) using only the Python standard library.
Heavy ML engines run lazily in dedicated worker subprocesses on the user's local GPU.
"""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path
from typing import Any

ENGINE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ENGINE_DIR))

from dubbing_engine import DubbingEngine

SERVER_INFO = {
    "name": "ai-voice-dubbing",
    "version": "1.0.0",
}

TOOLS: list[dict[str, Any]] = [
    {
        "name": "check_environment",
        "description": "检查本机 GPU/显存、已安装的本地推理引擎、本地音色数量及 NAS 分发中心连通状态。",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "sync_voice_models",
        "description": "从局域网 NAS 分发中心增量同步最新训练的音色模型与情绪参考音频到本机。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project": {"type": "string", "description": "可选，只同步指定项目名"},
                "force": {"type": "boolean", "description": "是否强制全量覆盖同步，默认 false"},
            },
        },
    },
    {
        "name": "list_local_voices",
        "description": "列出本机已同步的所有项目、角色 ID/别名、支持引擎 (GSV/RVC) 及可用情绪参考音频列表。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project": {"type": "string", "description": "可选，只列出指定项目"},
            },
        },
    },
    {
        "name": "diff_dubbing_plan",
        "description": "将从钉钉/飞书多维表格读取的配音记录与本地输出目录及 dubbing_manifest.json 比对，识别新增、台词/情绪变更、模型升级、文件缺失与可跳过项，供用户确认后再批量生成。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "records": {
                    "type": "array",
                    "description": "标准化后的台词记录列表",
                    "items": {
                        "type": "object",
                        "properties": {
                            "record_id": {"type": "string", "description": "多维表记录 ID 或镜头唯一编号"},
                            "char": {"type": "string", "description": "角色名或角色 ID"},
                            "text": {"type": "string", "description": "要配音的台词文本"},
                            "emotion": {"type": "string", "description": "可选，情绪/风格标签"},
                            "speed": {"type": "number", "description": "可选，语速，默认 1.0"},
                            "temperature": {"type": "number", "description": "可选，采样温度，默认 0.8"},
                            "ep": {"type": "string", "description": "可选，集数（用于文件名模板）"},
                            "shot": {"type": "string", "description": "可选，镜头号（用于文件名模板）"},
                            "seq": {"type": "integer", "description": "可选，序号"},
                            "target_duration": {"type": "number", "description": "可选，目标参考时长(秒)"},
                            "extra": {"type": "object", "description": "可选，其他自定义字段用于命名模板"},
                        },
                        "required": ["record_id", "char", "text"],
                    },
                },
                "output_dir": {"type": "string", "description": "本批音频输出目录绝对路径"},
                "naming_template": {
                    "type": "string",
                    "description": "可选，文件名模板，如 '{ep}_{shot}_{seq:03d}_{char}.wav'",
                },
                "project": {"type": "string", "description": "可选，限定角色所属项目名"},
            },
            "required": ["records", "output_dir"],
        },
    },
    {
        "name": "batch_synthesize",
        "description": "调用本机 GPU (GPT-SoVITS v2ProPlus) 批量生成整句 48kHz 24-bit WAV 配音，自动按角色分组热推理、记录 manifest 断点续跑并检查时长。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "tasks": {
                    "type": "array",
                    "description": "待生成任务列表（结构同 diff_dubbing_plan.records）",
                    "items": {"type": "object"},
                },
                "output_dir": {"type": "string", "description": "输出目录绝对路径"},
                "naming_template": {"type": "string", "description": "可选，文件名模板"},
                "project": {"type": "string", "description": "可选，限定角色所属项目名"},
                "skip_unchanged": {"type": "boolean", "description": "是否跳过内容一致且文件已存在的条目，默认 true"},
                "rerun_model_updated": {"type": "boolean", "description": "模型版本升级时是否重新生成，默认 false"},
            },
            "required": ["tasks", "output_dir"],
        },
    },
    {
        "name": "batch_rvc_convert",
        "description": "调用本机 GPU (Applio RVC 48kHz) 批量转换已有音频文件的音色（用于真人代念夸张语气或 AI 粗配音轨换声）。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "tasks": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "input_path": {"type": "string", "description": "源音频绝对路径"},
                            "char": {"type": "string", "description": "目标角色名或 ID"},
                            "output_name": {"type": "string", "description": "可选，输出文件名"},
                            "pitch": {"type": "integer", "description": "可选，音调半音调节，默认 0"},
                            "index_rate": {"type": "number", "description": "可选，索引比例，默认 0.65"},
                        },
                        "required": ["input_path", "char"],
                    },
                },
                "output_dir": {"type": "string", "description": "输出目录绝对路径"},
                "project": {"type": "string", "description": "可选，限定角色所属项目名"},
            },
            "required": ["tasks", "output_dir"],
        },
    },
    {
        "name": "unload_vram",
        "description": "立即卸载本机常驻的 AI 配音模型进程，释放 GPU 显存。",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


def _read_message(stdin_buf) -> tuple[dict[str, Any] | None, str]:
    """Read one JSON-RPC message; auto-detects NDJSON vs Content-Length framing."""
    while True:
        line = stdin_buf.readline()
        if not line:
            return None, "ndjson"
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.lower().startswith(b"content-length:"):
            length = int(stripped.split(b":", 1)[1].strip())
            # Consume remaining headers until blank line
            while True:
                h = stdin_buf.readline()
                if not h or h in (b"\r\n", b"\n"):
                    break
            body = stdin_buf.read(length)
            return json.loads(body.decode("utf-8")), "lsp"
        return json.loads(stripped.decode("utf-8")), "ndjson"


def _write_message(stdout_buf, payload: dict[str, Any], framing: str) -> None:
    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    if framing == "lsp":
        header = f"Content-Length: {len(raw)}\r\n\r\n".encode("ascii")
        stdout_buf.write(header + raw)
    else:
        stdout_buf.write(raw + b"\n")
    stdout_buf.flush()


def main() -> None:
    engine = DubbingEngine()
    stdin_buf = sys.stdin.buffer
    stdout_buf = sys.stdout.buffer

    while True:
        try:
            msg, framing = _read_message(stdin_buf)
        except Exception as exc:
            sys.stderr.write(f"[MCP parse error] {exc}\n")
            sys.stderr.flush()
            continue

        if msg is None:
            break

        req_id = msg.get("id")
        method = msg.get("method", "")
        params = msg.get("params") or {}

        # Notifications have no id and expect no response
        if req_id is None:
            continue

        try:
            if method == "initialize":
                proto_ver = params.get("protocolVersion") or "2024-11-05"
                result = {
                    "protocolVersion": proto_ver,
                    "capabilities": {"tools": {}},
                    "serverInfo": SERVER_INFO,
                }
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": TOOLS}
            elif method == "tools/call":
                tool_name = params.get("name", "")
                args = params.get("arguments") or {}
                if tool_name == "check_environment":
                    data = engine.check_environment()
                elif tool_name == "sync_voice_models":
                    data = engine.sync_voice_models(
                        project=args.get("project"),
                        force=bool(args.get("force", False)),
                    )
                elif tool_name == "list_local_voices":
                    data = engine.list_local_voices(project=args.get("project"))
                elif tool_name == "diff_dubbing_plan":
                    data = engine.diff_dubbing_plan(
                        records=args.get("records") or [],
                        output_dir=args["output_dir"],
                        naming_template=args.get("naming_template"),
                        project=args.get("project"),
                    )
                elif tool_name == "batch_synthesize":
                    data = engine.batch_synthesize(
                        tasks=args.get("tasks") or [],
                        output_dir=args["output_dir"],
                        naming_template=args.get("naming_template"),
                        project=args.get("project"),
                        skip_unchanged=bool(args.get("skip_unchanged", True)),
                        rerun_model_updated=bool(args.get("rerun_model_updated", False)),
                    )
                elif tool_name == "batch_rvc_convert":
                    data = engine.batch_rvc_convert(
                        tasks=args.get("tasks") or [],
                        output_dir=args["output_dir"],
                        project=args.get("project"),
                    )
                elif tool_name == "unload_vram":
                    data = engine.unload_vram()
                else:
                    raise ValueError(f"Unknown tool: {tool_name}")

                result = {
                    "content": [
                        {
                            "type": "text",
                            "text": json.dumps(data, ensure_ascii=False, indent=2),
                        }
                    ],
                    "isError": False,
                }
            else:
                _write_message(
                    stdout_buf,
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {"code": -32601, "message": f"Method not found: {method}"},
                    },
                    framing,
                )
                continue

            _write_message(
                stdout_buf,
                {"jsonrpc": "2.0", "id": req_id, "result": result},
                framing,
            )
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            if method == "tools/call":
                _write_message(
                    stdout_buf,
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "content": [{"type": "text", "text": f"Error: {exc}"}],
                            "isError": True,
                        },
                    },
                    framing,
                )
            else:
                _write_message(
                    stdout_buf,
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {"code": -32000, "message": str(exc)},
                    },
                    framing,
                )

    engine.unload_vram()


if __name__ == "__main__":
    main()
