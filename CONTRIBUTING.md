# Contributing to Industrial-Voice-Guard

感谢您关注并参与 **Industrial-Voice-Guard** 开源项目！我们欢迎在工业语音识别模型适配、后处理术语知识库、OPC UA 设备协议扩展、安全决策测试与界面交互方面的任何改进。

## 1. 开发环境搭建

```bash
# 1. 克隆仓库
git clone <repository-url>
cd Industrial-Voice-Guard

# 2. 创建 Python 3.10+ 环境并安装核心与测试依赖
pip install -e ".[ui,dev]"

# 3. 运行离线闭环演示（无需麦克风、模型权重或外部 PLC）
python scripts/run_voice_console.py --mode demo

# 4. 运行自动化单元测试
pytest -q
```

## 2. 扩展新工业指令或术语（免重训）

新增现场设备指令别名或 ASR 近音词纠正规则时，无需重新训练模型：

1. 在 `industrial_asr/voice_operator/config.yaml` 的 `terms` 或 `asr_homophones` 中补充词条；
2. 在 `tests/test_parse_intent.py` 中添加对应的正向与边界否定测试用例；
3. 运行 `pytest tests/test_parse_intent.py tests/test_opcua_client_and_mock_plc.py -q` 验证零误触发。

## 3. 提交规范与 Pull Request 流程

1. 从 `main` 分支切出功能分支：`feat/<topic>`、`fix/<topic>` 或 `docs/<topic>`；
2. Commit Message 推荐遵循 Conventional Commits（例如 `feat(safety): add ramp single-param validation`、`fix(tts): bound in-process SAPI timeout`）；
3. **安全红线要求**：任何涉及 `voice_loop.py`、`safety_models.py` 或 `opcua_client.py` 的改动，必须附带覆盖“非执行路径零写入（`command_write_count == 0`）”的单元测试；
4. 提交 PR 前确保所有测试通过，且不包含任何硬编码绝对路径、私人凭据或大型模型权重文件。

## 4. 问题反馈（Issues）

提交 Bug 报告时，建议附上：
- 操作系统与 Python/PyTorch 版本；
- 复现步骤、输入语音文本（或音频参数）与期望决策；
- `records.jsonl` 中的结构化审计记录片段（脱敏后）。
