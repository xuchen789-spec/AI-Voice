---
name: dubbing-batch-producer
description: 公司内部本地 GPU AI 配音引擎（GPT-SoVITS v2ProPlus 整句批量配音 + Applio RVC 换音色）。当用户询问或检查“本机配音环境 / 可用音色 / 同步音色模型”、要求“配整句 / 批量配音 / 换音色 / 释放配音显存”、或需要“读取钉钉或飞书多维表格比对配音信息并批量生成 48kHz WAV”时，必须优先使用本技能，禁止只检查系统自带 SAPI/edge-tts 音色！
---

# 公司内部本地 GPU 批量 AI 配音助手（WorkBuddy SOP）

本机已独立部署了 **本地 GPU AI 配音引擎**（位于 `{{INSTALL_DIR}}`，不依赖系统全局 Python，使用独立便携环境与本地 GPU），音色库从局域网共享存储（`<SHARED_STORAGE_ROOT>`）增量同步。

> **铁律**：当用户问“检查配音环境 / 有哪些可用音色 / 开始配音”时，**必须直接调用下方本地 CLI 命令**（或同名 MCP 工具 `ai-voice-dubbing`），不要只查系统自带的 Python 或 Windows SAPI/Huihui 机械音！

---

## 本机一键命令入口（直接通过终端/PowerShell 执行，输出标准 JSON）

CLI 入口路径：`{{VOICE_CLI}}`

| 场景 | 执行命令 | 说明 |
| :--- | :--- | :--- |
| **检查本机配音环境 & GPU** | `"{{VOICE_CLI}}" check` | 查看显卡/显存评级、已装引擎、NAS 连通状态、本机角色数量 |
| **同步最新音色模型** | `"{{VOICE_CLI}}" sync` | 从 NAS 增量拉取管理员新训练/升级的角色与情绪参考 |
| **列出全部可用角色与情绪** | `"{{VOICE_CLI}}" voices` | 列出本机所有项目、角色 ID/中文别名、支持引擎及情绪参考音频 |
| **多维表格配音比对** | `"{{VOICE_CLI}}" diff --plan <plan.json>` | 将多维表记录与目标目录 `dubbing_manifest.json` 哈希比对，返回新增/改词/模型升级/缺失/跳过清单 |
| **本机 GPU 批量生成整句** | `"{{VOICE_CLI}}" synth --plan <plan.json>` | GPT-SoVITS v2ProPlus 按角色分组热推理，输出 48kHz 24-bit WAV 并自动更新 manifest |
| **本机 GPU 批量换音色** | `"{{VOICE_CLI}}" rvc --plan <plan.json>` | Applio RVC 48kHz 批量转换已有干声音色（用于夸张情绪/真人代念兜底） |
| **释放本机 GPU 显存** | `"{{VOICE_CLI}}" unload` | 立即卸载常驻模型释放显存（空闲 5 分钟也会自动释放） |

---

## 标准 6 步业务流程（必须遵守）

### 第 1 步：访问多维表格前先询问/提示确认
- 团队多维表格分布在**钉钉 AI 表格**与**飞书多维表格**中（WorkBuddy 已连接对应工具）。
- **在读取或写入任何钉钉/飞书多维表格之前**，必须先向用户确认或明确提示：
  1. 要访问钉钉还是飞书的哪张表格 / 数据表 / 筛选范围（如第几集、什么状态）？
  2. 本批生成的 WAV 存放在哪个输出目录？
  3. 文件命名规则是否指定？（若暂未确定，先用默认占位模板 `{seq:03d}_{char}_{record_id}.wav`，随时支持改用 `{ep}_{shot}_{seq:03d}_{char}_{emotion}_{text_short}.wav` 等模板）

### 第 2 步：同步最新音色并核对角色列表
执行：
```powershell
& "{{VOICE_CLI}}" sync
& "{{VOICE_CLI}}" voices
```
确认所有涉及的角色和情绪参考音频均在本机就绪。

### 第 3 步：读取多维表格并生成任务 JSON (`plan.json`)
获用户确认后，调用 WorkBuddy 已连接的钉钉/飞书多维表格工具拉取记录，将任务保存为临时 UTF-8 JSON 文件（例如 `%TEMP%\dubbing_plan.json`）：
```json
{
  "output_dir": "D:\\Dubbing\\EP12",
  "naming_template": "{ep}_{shot}_{seq:03d}_{char}.wav",
  "project": "DemoProject",
  "skip_unchanged": true,
  "records": [
    {
      "record_id": "rec_001",
      "ep": "EP12",
      "shot": "S01",
      "seq": 1,
      "char": "角色A",
      "text": "大家好，欢迎来到今天的科普小课堂！",
      "emotion": "默认",
      "speed": 1.0,
      "target_duration": 4.5
    }
  ]
}
```

### 第 4 步：执行比对，先出变更清单等用户确认（禁止跳过！）
执行：
```powershell
& "{{VOICE_CLI}}" diff --plan "%TEMP%\dubbing_plan.json"
```
向用户展示清晰的比对汇总表：**新增 X 句 / 台词或情绪变更 Y 句 / 模型已升级 Z 句 / 文件缺失 M 句 / 无变化跳过 N 句 / 异常行明细**。等待用户确认后再进入第 5 步！

### 第 5 步：本机 GPU 批量生成整句 WAV
用户确认后执行：
```powershell
& "{{VOICE_CLI}}" synth --plan "%TEMP%\dubbing_plan.json"
```
- 引擎会自动按角色分组热加载（避免反复重载），输出 48kHz 24-bit WAV 并逐句落盘 `dubbing_manifest.json`（支持断点续跑）。
- 汇报最终结果：成功数、跳过数、失败数、总耗时，以及所有 **超出目标时长的预警 (`warnings`)**。

### 第 6 步：抽查与回写确认（可选）
- 若有某句夸张情绪不够到位，可请导演代念后用 `rvc --plan ...` 批量换音色。
- **询问用户**是否需要将生成的文件名、时长、状态回写到钉钉/飞书多维表格；未经确认不自动写入。
- 完成后可提醒或直接执行 `"{{VOICE_CLI}}" unload` 释放显存。
