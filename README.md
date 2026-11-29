# Industrial-Voice-Guard

**面向工业现场的轻量化离线语音识别管线与七道安全闸门 OPC UA 语音操作员**

*A Lightweight Offline Industrial ASR Pipeline & Safety-Gated OPC UA Voice Operator*

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![Protocol](https://img.shields.io/badge/Protocol-OPC_UA-00897B.svg)](docs/opcua_protocol.md)
[![Offline](https://img.shields.io/badge/Deployment-100%25_Offline-2E7D32.svg)](docs/architecture.md)
[![CI](https://img.shields.io/badge/Tests-Pytest_CI-orange.svg)](.github/workflows/ci.yml)
[![LINUX DO](https://img.shields.io/badge/Community-LINUX_DO-2D3748.svg)](https://linux.do/)

---

## 项目简介

**Industrial-Voice-Guard** 是一套面向工业制造与自动化产线场景的开源语音交互与安全控制软件系统。针对真实工业现场**强背景噪声、中英文混合专业术语、严格断网离线运行、以及严禁误触发物理设备**四大痛点，本项目构建了从底层语音识别微调部署到上层工业安全决策闭环的完整开源栈：

1. **轻量化可插拔四段式工业 ASR 管线（`industrial_asr`）**：
   `音频 -> 多引擎 ASR (SenseVoice / Paraformer / Whisper LoRA / ONNX) -> 标点恢复 (ct-punc) -> 结构化工业知识库与规则规范化 -> 受限本地 LLM 纠错 (Qwen2.5-1.5B GGUF，可选)`，支持全链路离线训练、微调、量化导出与基准评测。
2. **七道安全决策闸门 OPC UA 工控语音操作员（`industrial_asr.voice_operator`）**：
   集成了 PySide6 工业桌面控制台、Gradio Web 控制台、独立 ASR Sidecar 推理服务（含 CUDA Kernel 实测探测自动降级 CPU）、三级离线 TTS 容错播报、**七道安全闸门（执行 / 二次确认 / 拒绝 / 重说）**、**非执行路径零写入红线自查**与**两轮状态快照重读验证**。
3. **内置纯 Python 虚拟 PLC OPC UA 仿真桩（`mock_plc_server.py`）**：
   无需任何商业 PLC 硬件或闭源仿真器，一条命令即可启动标准 OPC UA 虚拟产线服务端并实时注入急停、安全门、光幕、堵料等故障，实现 **5 分钟开箱完整复现**。

---

## 核心特性

- **听得准（领域自适应轻量化 ASR）**：支持 SenseVoice-Small / Paraformer-Large / Whisper-Medium LoRA / INT8 ONNX 多后端统一抽象接口与 CTC 后验句级置信度估计，配中文优先+英文完整回退路由与外置近音词纠错表。
- **懂得对（免重训热扩展 NLU）**：16 类工业动作词表、否定词、近音词与确认白名单全部外置在 `config.yaml`，支持中文数字（`cn2an`）、中英混合口语与“绝对调速 / 相对调速 / 单独加减速时间”严格语义边界。
- **判得安全（七道硬性安全闸门）**：
  - 闸门 ① 置信度过滤 → 闸门 ② 否定词优先拦截 → 闸门 ③ 意图解析与只读状态问答 → 闸门 ④ 本地参数越界拦截 → 闸门 ⑤ 实时设备联锁前置检查 → 闸门 ⑥ 高风险两轮状态快照确认 → 闸门 ⑦ 三阶段原子写入（元数据 → 参数 → 单独触发位最后写）。
  - 任何拒绝、重说、确认第一轮路径均严格保证 **`IVSO/Commands/*` 零写入**，并实时在 UI 写入指示灯与 `records.jsonl` 审计日志中显式核验。
- **跑得稳（工业现场级工程容错）**：独立后台控制租约心跳线程、CUDA Kernel 实测探测失败自动降级 CPU、三级离线 TTS 播报兜底（隔离子进程 SAPI → 限时进程内 SAPI → 11 条固定安全短语 WAV 缓存）。

---

## 系统架构

```text
                       ┌────────────────────────────────────────────────────────────┐
                       │          Module A: 四段式离线工业 ASR 引擎                 │
  16kHz 麦克风/WAV ───►│  ① 可插拔 ASR (SenseVoice / Paraformer / Whisper / ONNX)   │
                       │  ② 标点恢复 (ct-punc / 原生标点)                           │
                       │  ③ 共享工业知识库 + 规则规范化 (术语 / 错误码 / 数字)      │
                       │  ④ 受限本地 LLM 纠错 + 输出校验器 (可选, 自动降级)         │
                       └───────────────────────────┬────────────────────────────────┘
                                                   │ (识别文本 + CTC 句级置信度)
                                                   ▼
                       ┌────────────────────────────────────────────────────────────┐
                       │         Module B: 七道安全决策闸门 & 工控控制台            │
                       │  ①置信度 ─► ②否定 ─► ③意图/问答 ─► ④越界 ─► ⑤联锁 ─► ⑥确认 │
                       │  · PySide6 桌面控制台 / Gradio Web UI / 零写入指示灯       │
                       │  · 两轮状态快照重读验证 · 三级离线 TTS 诚实播报            │
                       └───────────────────────────┬────────────────────────────────┘
                                                   │ 通用 OPC UA 安全客户端 (opcua_client.py)
                                                   │ 三阶段原子写 + 独立租约心跳 + 写审计账本
                                                   ▼
                       ┌────────────────────────────────────────────────────────────┐
                       │   标准 OPC UA Server (内置 Mock PLC 仿真桩 或 现场真实 PLC) │
                       └────────────────────────────────────────────────────────────┘
```

更完整的模块设计与安全状态机说明见 [docs/architecture.md](docs/architecture.md) 与 [docs/opcua_protocol.md](docs/opcua_protocol.md)。

---

## 控制台运行效果与实验数据

### PySide6 工控语音安全控制台实景

| 1. 连接与待机状态 | 2. 只读状态问答（零写入） | 3. 高风险参数二次确认 |
| :---: | :---: | :---: |
| ![连接与待机](docs/assets/ui_01_standby.png) | ![状态问答](docs/assets/ui_02_status_qa.png) | ![高风险确认](docs/assets/ui_03_high_risk_confirm.png) |

| 4. 确认重读后执行 | 5. 安全启动执行闭环 | 6. 急停/联锁安全拒绝（零写入） |
| :---: | :---: | :---: |
| ![确认后执行](docs/assets/ui_04_confirmed_exec.png) | ![安全启动](docs/assets/ui_05_safe_start.png) | ![安全拒绝](docs/assets/ui_06_safe_reject.png) |

### 工业 ASR 模型多维度对比

在 **16,216 条统一测试集**（AISHELL-1 / KeSpeech / 自建工业语料按说话人与来源严格隔离）与 **344 条工业域专项测试集**上，对三条微调技术路线进行头对头实测对比：

| 模型路线 | 参数量 / 体积 | 统一集 CER | 统一集 WER | 工业域 CER | 工业关键词召回 | 实时率 RTF | 综合定位 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **SenseVoice-Small（工业微调，主选）** | ~234M / ONNX 0.87 GB | **15.23%** | **4.43%** | **13.48%** | **68.75%**（统一集 69.88%） | 0.0819（实时链路 **0.031**） | 原生标点 + ITN，精度/速度/体积综合最优 |
| **Paraformer-Large（工业 LoRA）** | ~220M / ~944 MB | 15.81% | 5.06% | 29.49% | ~36%（统一集 38.55%） | **0.0205** | 极致低延迟对照路线 |
| **Whisper-Medium（工业 LoRA）** | 769M / CT2 ~750 MB | 16.07% | 14.58% | 20.51% | ~46%（统一集 47.34%） | 0.1863 | 多语种强鲁棒性兜底路线 |

> **工程部署轻量化成果**：通过将推理框架由 PyTorch 替换为 `onnxruntime`（CPU 运行时 4.99 GB → 0.31 GB）并融合导出 ONNX 模型（3.49 GB → 0.87 GB），Windows 离线免安装包体积由 **8.86 GB 压减至 ONNX CPU 版 1.35 GB（缩减 85%，ZIP 压缩包 1.00 GB）与 ONNX GPU 版 3.55 GB（缩减 60%，ZIP 压缩包 2.90 GB）**，可在无 Python 环境、完全断网的工控机上双击即启。

| 识别准确率与关键词召回对比 | 推理实时率（RTF）对比 |
| :---: | :---: |
| ![模型指标对比](docs/assets/fig_metrics.png) | ![RTF对比](docs/assets/fig_rtf.png) |

---

## 预编译免安装包与微调模型权重下载

本 Git 仓库仅托管纯净源代码、配置与测试（< 5 MB）。预编译 Windows 免安装程序包与微调后的三套工业 ASR 模型权重通过外部大文件通道分发：

### 1. Windows 离线免安装程序包（双击即启，无需 Python 环境）

| 交付包 | 推理后端 | 解压 / 压缩体积 | GitHub Releases | Google Drive 镜像 |
| :--- | :--- | :---: | :---: | :---: |
| **Industrial-Voice-Guard ONNX CPU 轻量离线包（推荐体验）** | ONNX Runtime CPU + SenseVoice 工业微调（无 CUDA 依赖） | 1.35 GB / 1.00 GB | [GitHub Release v1.0.0](https://github.com/ANCUTEONION/Industrial-Voice-Guard/releases/tag/v1.0.0) | [Google Drive](https://drive.google.com/file/d/1enz1WUGzFeDdlb6eBn4wbGmOkPXkwO7b/view?usp=sharing) |
| **Industrial-Voice-Guard ONNX GPU 加速离线包** | ONNX Runtime GPU + 内置 CUDA 运行时（含 CPU 备用启动） | 3.55 GB / 2.90 GB | — | [Google Drive](https://drive.google.com/file/d/1w1M6WkVeGb6qZcU_JKa07L-SWq5C0KNb/view?usp=sharing) |

**官方发布包 SHA-256 校验和**：

```text
21e1dba38d93559d312162312b8a50a236916cce6bb0deaef60baeb98237a9f9  Industrial-Voice-Guard-v1.0.0-win64-onnx-cpu.zip
3edc7ef53610ff37ba8e7da38c5c681a5ac3f8acbc24994209b1f1ffb74e12f3  Industrial-Voice-Guard-v1.0.0-win64-onnx-gpu.zip
```

> 使用方式：下载解压至不含中文与空格的本地路径 → 若无外部 PLC，先双击 `1_Start_Mock_PLC.bat` 启动内置虚拟 PLC → 再双击 `2_Start_Voice_Console*.bat` 启动主控制台即可完全离线体验（对接现场真机只需修改 `app/config/config.yaml` 中的 `opcua.endpoint`）。如需从源码重新构建免安装包，请参见 [`packaging/`](packaging/) 目录下的 PyInstaller 规格与组装脚本。

### 2. 三套工业领域微调 ASR 模型权重

| 模型权重 | 上游基座与原协议 | 权重形态 | 放置路径（相对于仓库根） | Google Drive 镜像 |
| :--- | :--- | :--- | :--- | :---: |
| **SenseVoice-Small 工业微调（推荐主选）** | `iic/SenseVoiceSmall` (Apache-2.0) | PyTorch Checkpoint / 导出 ONNX | `outputs/models/funasr/sensevoice-industrial-finetune/` | [Google Drive](https://drive.google.com/file/d/1aAbBq7WzMFzPDLwLLtFOoD3UGuFiU4J-/view?usp=sharing) |
| **Paraformer-Large 工业 LoRA** | `iic/paraformer-large` (MIT) | LoRA / FunASR Checkpoint | `outputs/models/funasr/paraformer-industrial-lora/` | [Google Drive](https://drive.google.com/file/d/1vwWRCX8JOlR1xrjH4jrc3UZAdS3de2-z/view?usp=sharing) |
| **Whisper-Medium 工业 LoRA** | `openai/whisper-medium` (MIT) | PEFT LoRA / CTranslate2 INT8 | `outputs/models/whisper-medium-industrial-lora-stage2/` | [Google Drive](https://drive.google.com/file/d/1ovLx12C9mVf1WgxfNelnY4kOVcFySdbm/view?usp=sharing) |

> **权重合规声明**：上述三套衍生权重均严格遵循上游基座开源协议（Apache-2.0 / MIT）发布；因微调语料包含公开中文开源数据集（AISHELL-1、KeSpeech）与自建工业合成语料，权重仅供**学术研究、技术交流与非商业用途**，本分发不包含任何第三方原始音频数据集。

---

## 5 分钟快速上手

### 1. 安装依赖

```bash
git clone <repository-url>
cd Industrial-Voice-Guard

# 安装核心安全引擎与测试依赖
pip install -e ".[dev]"

# 若需启动 PySide6 桌面控制台 / Gradio Web 界面，追加 ui 依赖组
pip install -e ".[ui,dev]"
```

### 2. 零硬件一键体验：7 道安全闸门全流程演练（无需麦克风与外部 PLC）

```bash
python scripts/run_voice_console.py --mode demo
```

该命令使用内置内存 PLC 仿真器在 2 秒内依次演示：状态问答（零写入）→ 安全启动 → 普通调速 → 高风险调速 85%（触发二次确认）→ 确认执行 → 否定句式拦截 → 参数越界 150% 拦截 → 低置信度重说 → 急停注入安全拒绝。

### 3. 启动内置虚拟 PLC OPC UA Server + 桌面/Web 控制台联调

**终端 1 — 启动内置虚拟 PLC（支持实时故障注入）**：

```bash
python scripts/run_mock_plc.py
# 启动后可在 mock-plc> 提示符中实时测试：
#   estop on / off       触发或释放急停
#   door open / close    打开或关闭安全门
#   jam on / off         注入或清除可逆堵料报警
#   mode manual / auto   切换手动 / 自动模式
#   status               查看实时状态与控制租约
```

**终端 2 — 启动工控语音控制台（任选一种）**：

```bash
# PySide6 工业桌面控制台（带零写入指示灯与 100 条决策审计表）
python scripts/run_voice_console.py --mode qt

# Gradio Web 控制台
python scripts/run_voice_console.py --mode web

# 命令行键盘交互模式（无需加载 ASR 模型即可联调全部控制链路）
python scripts/run_voice_console.py --mode cli --asr keyboard
```

> **对接真实工业 PLC**：只需修改 [industrial_asr/voice_operator/config.yaml](industrial_asr/voice_operator/config.yaml) 中的 `opcua.endpoint` 与 `opcua.namespace_uri`，无需修改任何业务代码。

### 4. 运行自动化回归测试

```bash
pytest -q
```

---

## 工业 ASR 微调、推理与导出（可选模块）

安装训练或推理依赖（`pip install -e ".[infer]"` 或 `pip install -e ".[train]"`）后，可运行完整的工业语音模型构建与评测流程：

```bash
# 四段式管线批量推理（SenseVoice / Whisper / Paraformer 可在 YAML 中一键切换）
python scripts/transcribe_four_stage.py \
  --manifest voice_datasets/manifests/valid_industrial.jsonl \
  --audio-root voice_datasets/processed \
  --config configs/four_stage_pipeline.yaml \
  --output outputs/four_stage/predictions.jsonl

# 多维指标评估（CER / WER / 工业关键词召回率 / RTF）
python scripts/eval_four_stage.py \
  --predictions outputs/four_stage/predictions.jsonl \
  --keyword-dict data/terms/industrial_terms.json \
  --output outputs/four_stage/summary.json

# Whisper LoRA 合并与 faster-whisper CTranslate2 量化导出
python scripts/merge_lora.py --config configs/quantize_medium.yaml
python scripts/export_faster_whisper.py --config configs/quantize_medium.yaml
```

---

## 项目目录结构

```text
Industrial-Voice-Guard/
├── industrial_asr/
│   ├── asr_backend/          # 多引擎 ASR 抽象（SenseVoice / Paraformer / Whisper / ONNX）
│   ├── audio/                # 音频格式转换与工控噪声增强
│   ├── data/                 # 数据集构建与 Manifest 预处理
│   ├── eval/                 # CER / WER / 关键词召回 / 评测报告
│   ├── inference/            # 推理封装与术语规范化
│   ├── knowledge/            # 结构化工业知识库与 Top-K 证据检索器
│   ├── pipeline/             # 四段式可插拔推理管线与自动降级链
│   ├── postprocess/          # 标点恢复、规则引擎、受限本地 LLM 纠错与输出验证器
│   ├── terms/                # 工业术语库、别名策略与词源扩展
│   ├── training/             # Whisper LoRA / 伪标签训练模块
│   └── voice_operator/       # 工控语音安全操作员核心子系统
│       ├── protocol_schema.py    # 声明式 OPC UA 节点与 16 类指令参数规则
│       ├── safety_models.py      # 设备状态快照、回执、报警一致性与无状态安全规则引擎
│       ├── opcua_client.py       # 通用 OPC UA 安全客户端、租约心跳与写审计账本
│       ├── mock_plc_server.py    # 内置纯 Python 虚拟 PLC 状态机与 OPC UA 服务端
│       ├── voice_loop.py         # 七道安全决策闸门、NLU 意图边界与三级 TTS 容错
│       ├── qt_ui.py / web_ui.py  # PySide6 桌面安全控制台与 Gradio Web 控制台
│       ├── asr_server.py         # 独立 ASR Sidecar 服务（含 CUDA Kernel 实测降级）
│       └── language_router.py    # 中英混合语音路由与整句回退策略
├── configs/                  # 训练、四段式管线、工业术语表与多后端配置
├── packaging/                # Windows ONNX 免安装离线包 PyInstaller 规格与组装脚本
├── scripts/                  # 虚拟 PLC、控制台入口、训练/评测/ONNX/CT2 导出脚本
├── tests/                    # 90+ 自动化单元测试文件（覆盖安全闸门、协议、管线与评测）
├── docs/                     # 系统架构、OPC UA 协议规范与可视化展示素材
├── tts_cache/                # 11 条离线安全关键短语 WAV 兜底缓存
├── LICENSE / NOTICE          # Apache-2.0 许可证与第三方组件许可声明
├── SECURITY.md               # 工业安全边界声明与安全漏洞反馈政策
├── CONTRIBUTING.md           # 开源贡献指南
└── CHANGELOG.md              # 版本演进记录
```

---

## 开源许可与第三方依赖声明

- 本项目全部原创源代码基于 **[Apache License 2.0](LICENSE)** 开源发布。
- 本仓库**不包含**任何第三方商业仿真器、闭源文档或预训练模型权重二进制文件。
- 项目集成的第三方开源库与外部预训练模型许可证清单详见 [NOTICE](NOTICE) 文件（其中 `PySide6` 与 `asyncua` 均采用外部动态安装与导入方式，遵循 LGPL-3.0 合规要求）。

## AI 辅助开发声明

本项目在架构设计、安全决策规则定义、测试验收与真机联调均由项目作者主导完成；开发过程中合理使用了 AI 编程助手辅助生成部分样板代码、单元测试用例与文档整理，所有 AI 辅助生成的代码均经过人工逐行审查、自动化单元测试回归与模拟/实机验证后方可合入。

---

## 社区交流与友情链接

- 感谢并认可 [LINUX DO](https://linux.do/) 开源与技术交流社区，欢迎各位社区朋友体验项目、反馈问题与共同完善。
