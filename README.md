# AI-Voice — 私有化多端 AI 配音生产中台

面向动画与视频后期团队的**私有化局域网 AI 配音生产架构**。采用 **「中心训练与资产发布 + 共享存储分发 + 双形态业务接入」** 设计，在同一套模型资产仓上同时打通 **DaVinci Resolve 原生精修（C/S 集中算力）** 与 **AI Agent 表格批量出片（边缘本地 GPU）** 两条生产管线。

---

## 一、核心架构图

```mermaid
flowchart TB
    subgraph L1["1. 离线洗练与训练层（中心算力节点）"]
        A1["原始人声 + 剧本文档"] --> A2["VAD 切句 & 声纹聚类分拣"]
        A2 --> A3["剧本对齐去错字 / 去串音"]
        A3 --> A4["双引擎微调训练<br/>GPT-SoVITS v2ProPlus + Applio RVC"]
        A4 --> A5["SHA256 指纹校验 & 增量版本发布"]
    end

    subgraph L2["2. 标准化资产与分发层（NAS / 共享存储）"]
        B1["模型仓 models/&lt;project&gt;/&lt;role&gt;/<br/>权重 + 多情绪参考音 + catalog.json"]
        B2["绿色便携推理底座 runtime/<br/>独立 Python + FFmpeg + 一键安装器"]
    end

    subgraph L3A["3A. 批量生产端（Agent / 边缘本地 GPU）"]
        C1["多维表格 / 稿件源"] --> C2["CLI / STDIO MCP Server<br/>6 步人机确认 SOP"]
        C2 --> C3["本机热守护进程 (:17865)<br/>内容哈希 Diff · 断点续跑 · 时长预警"]
    end

    subgraph L3B["3B. NLE 精修端（达芬奇 C/S 集中算力）"]
        D1["DaVinci Resolve Fusion UI<br/>Win / macOS 零依赖客户端"] -->|"HTTP JSON + Base64 WAV"| D2["局域网推理服务 (:7865)<br/>多项目发现 · 帧精准回填轨道"]
    end

    subgraph L4["4. 统一推理内核 & 生产级护航层"]
        E1["子进程隔离 Worker<br/>stdin/stdout JSON-Lines"]
        E2["中文语音前置增强<br/>数字规整 · 生僻/多音字纠偏 · 特殊片段混拼"]
        E3["显存治理 & 广播交付<br/>引擎互斥 · 闲置自动释放 · 48kHz 24-bit WAV"]
    end

    A5 --> B1
    A5 --> B2
    B1 -->|"增量同步"| C3
    B2 -->|"一键部署"| C3
    B1 --> D2
    C3 --> E1
    D2 --> E1
    E1 --- E2 --- E3
```

---

## 二、核心设计理念

1. **双引擎互补，兼顾效率与表演上限**
   * **文字合成（GPT-SoVITS v2ProPlus）**：承接约 80% 常规整句生成、改错字、补台词场景，支持按情绪参考音频动态匹配语境。
   * **音色转换（Applio / RVC 48kHz）**：承接约 20% 夸张情绪、复杂节奏与严格卡口型场景，通过真人代念再换音色，100% 保留原始气口与口型时长。
2. **双模式算力分工，消除排队与环境门槛**
   * **批量出片走边缘本地 GPU**：通过共享存储增量同步模型到各带独显办公机，大批量任务不挤占中心单机算力。
   * **剪辑修音走 C/S 集中算力**：剪辑机（支持 Windows / macOS）无需安装 PyTorch/CUDA，通过零依赖轻量插件直连中心推理主机。
3. **生产级隔离与显存治理**
   * 两套推理引擎分别运行在独立便携虚拟环境中，通过长驻 `stdin/stdout JSON-Lines` 子进程通信，彻底避免依赖冲突。
   * 引擎互斥加载 + 默认空闲 300 秒自动释放显存（支持随时手动 `/unload`），防止与剪辑软件争抢 GPU 显存。

---

## 三、五大分层模块

| 模块目录 | 核心职责 | 关键文件 |
| :--- | :--- | :--- |
| `pipeline/` | 离线数据洗练（Silero VAD + FunASR 声纹聚类）、数据集构建、模型微调与单句命令行修音 | `split_speakers.py`, `finalize_datasets.py`, `train_gsv.py`, `patch_voice.py` |
| `hub_admin/` | 中心资产发布（SHA256 校验与 `catalog.json` 维护）、精简运行时同步至共享存储、客户端遥测巡检 | `publish_models.py`, `sync_runtime_to_nas.py`, `view_clients.py` |
| `resolve_bridge/` | DaVinci Resolve 原生 Fusion 面板客户端（零第三方依赖）、局域网 HTTP 推理服务端与跨平台安装包构建 | `voice_server.py`, `resolve_ui.py`, `gsv_worker.py`, `build_client_package.py` |
| `workbuddy_hub/` | Agent 批量生产中台：增量哈希 `diff`、分组热推理、断点续跑清单、本机守护进程、CLI 与标准 STDIO MCP Server | `dubbing_engine.py`, `local_daemon.py`, `voice_cli.py`, `mcp_server.py`, `SKILL.md` |
| `config/` | 脱敏配置模板（本地运行配置、达芬奇客户端配置、角色映射模板） | `local_config.example.json`, `roles_map.example.json` |

### 统一推理内核亮点
* **数字与符号中文归一化**：在多语种切分前将数字、百分比、数值区间转为中文表达，防止误读英文。
* **无侵入读音纠偏**：内置生僻字与多音字词组读音替换表，仅修正 TTS 输入读音，不污染原稿文本与字幕。
* **混合原声拼接**：支持在选择题等结构化文本中自动混合拼接原声字母素材，消除电音杂音。
* **广播级统一输出**：全链路输出 48kHz 24-bit PCM WAV，直接对接后期混音工程。

---

## 四、硬件与平台支持矩阵

本架构按节点职责解耦硬件需求，支持 **Windows / Linux (NVIDIA CUDA)** 与 **macOS (Apple Silicon M1–M4)** 混合组网：

| 节点角色 | Windows / Linux (NVIDIA CUDA) | macOS (Apple Silicon M1–M4) | CPU-Only / Intel Mac |
| :--- | :--- | :--- | :--- |
| **达芬奇精修客户端** (`resolve_bridge`) | ✅ 原生支持（零 GPU 依赖） | ✅ **原生支持（零 GPU 依赖）** | ✅ 原生支持 |
| **中心训练与资产发布** (`pipeline` / `hub_admin`) | ✅ **推荐主力**（CUDA + AMP 加速） | ⚠️ 实验性（不建议用于主力微调） | ❌ 不推荐 |
| **本地批量推理：微调 GPT-SoVITS / RVC** | ✅ **生产级支持**（FP16 极速） | ⚠️ 支持推理（PyTorch MPS + CPU 回退，需适配环境） | ❌ 速度过慢 |
| **本地批量推理：新一代开源 TTS 扩展** (IndexTTS / Qwen3-TTS / CosyVoice) | ✅ **生产级支持**（CUDA） | ✅ **推荐走 MLX 后端**（`mlx-audio` / `mlx-indextts` 原生加速） | ❌ 速度过慢 |

### 显存 / 统一内存配置建议

| 运行档位 | NVIDIA 独立显存 (VRAM) | Apple Silicon 统一内存 (Unified Memory) | 适用场景 |
| :--- | :--- | :--- | :--- |
| **轻量客户端** | 无要求（核显即可） | 8 GB+ | 仅运行 DaVinci Resolve 精修桥接客户端（调用局域网算力主机） |
| **单引擎批量节点** | 8 GB（如 RTX 3060 / 4060） | 16 GB（M1 / M2 / M3 / M4） | 运行单个本地推理引擎；开启闲置自动释放，避免与重度剪辑并行 |
| **全能推理与训练主机** | **12–16 GB+**（推荐 16 GB） | **24–32 GB+**（M Pro / Max，仅建议用于推理与剪辑） | 流畅运行全系引擎、双引擎切换及中心化微调训练（训练强烈建议 NVIDIA CUDA） |

> **Apple Silicon (M 系列) 最佳实践**：
> 1. 团队混合组网推荐 **“NVIDIA 主机负责训练与达芬奇 C/S 服务，M 系列 Mac 剪辑机零依赖接入客户端”**。
> 2. 若在 M 系列 Mac 上独立跑离线批量推理，建议对 GPT-SoVITS 设置 `PYTORCH_ENABLE_MPS_FALLBACK=1` 并关闭 FP16 防止梯度/数值溢出；接入新一代开源模型时优先选择 **MLX** 原生后端。

---

## 五、快速配置与启动

### 1. 环境准备
* 在项目根目录准备外部推理内核（本仓库不包含第三方模型权重与虚拟环境）：
  * `./GPT-SoVITS/`（GPT-SoVITS v2ProPlus 及独立 `.venv`）
  * `./Applio/`（Applio RVC 及独立 `.venv`）
  * `ffmpeg` / `ffprobe`（系统 PATH 或 `./tools/ffmpeg/bin/`）
* 复制模板并按实际环境修改（切勿提交真实内网配置）：
  * `config/local_config.example.json` → `local_config.json`
  * `resolve_bridge/client_config.example.json` → `resolve_bridge/client_config.json`
  * `hub_admin/roles_map.example.json` → `hub_admin/roles_map.json`

### 2. 常用环境变量
```bash
export AI_VOICE_BASE="/path/to/AI_Voice"
export AI_VOICE_NAS_ROOT="/path/to/shared/AI_Voice"
export AI_VOICE_SERVER_URL="http://<SERVER_HOST>:7865"
export AI_VOICE_ADMIN_URL="http://<SERVER_HOST>:7865/client/report"
```

### 3. 启动各模块
* **达芬奇推理服务端**：
  ```bash
  python -u resolve_bridge/voice_server.py --host 0.0.0.0 --port 7865 --idle-unload 300
  ```
* **本地批量配音 CLI**（自动拉起 `127.0.0.1:17865` 热守护进程）：
  ```bash
  python -u workbuddy_hub/engine/voice_cli.py check
  python -u workbuddy_hub/engine/voice_cli.py sync
  python -u workbuddy_hub/engine/voice_cli.py voices
  python -u workbuddy_hub/engine/voice_cli.py diff --plan plan.json
  python -u workbuddy_hub/engine/voice_cli.py synth --plan plan.json
  ```
* **STDIO MCP Server**（供 Claude / WorkBuddy / 兼容 Agent 客户端挂载）：
  ```bash
  python -u workbuddy_hub/engine/mcp_server.py
  ```

---

## 六、目录结构

```text
AI-Voice/
├── config/
│   └── local_config.example.json
├── hub_admin/
│   ├── publish_models.py
│   ├── roles_map.example.json
│   ├── sync_runtime_to_nas.py
│   └── view_clients.py
├── pipeline/
│   ├── finalize_datasets.py
│   ├── patch_voice.py
│   ├── split_speakers.py
│   └── train_gsv.py
├── resolve_bridge/
│   ├── AI_Voice_Bridge.py
│   ├── build_client_package.py
│   ├── client_config.example.json
│   ├── gsv_worker.py
│   ├── resolve_ui.py
│   └── voice_server.py
├── workbuddy_hub/
│   └── engine/
│       ├── dubbing_engine.py
│       ├── gsv_worker.py
│       ├── hw_check_and_report.py
│       ├── local_daemon.py
│       ├── mcp_server.py
│       ├── model_sync.py
│       ├── rvc_worker.py
│       ├── setup_workbuddy.py
│       ├── voice_cli.py
│       └── skill/
│           └── dubbing-batch-producer/
│               └── SKILL.md
├── .gitignore
├── LICENSE
└── README.md
```

---

## 七、开源协议与免责声明

* **本仓库代码**：采用 [MIT License](./LICENSE) 开源，可自由用于学习、二次开发与商业项目集成。
* **第三方依赖与模型权重**：本架构仅提供编排、桥接、数据洗练与资产分发胶水层，不包含任何第三方预训练权重或角色音频资产；部署时所集成的外部引擎（如 GPT-SoVITS、Applio / RVC、FunASR、Silero VAD 及可选的新一代 TTS 模型）需各自遵守对应项目的开源协议与权重商用条款。
* **声音合规提示**：使用声音克隆或音色转换能力前，请务必获得原声权利人的明确授权，并遵守当地法律法规及发布平台的合成内容标识规范。

