# 系统架构与安全设计说明

本文档详细阐述 **Industrial-Voice-Guard** 的双层核心架构：**四段式离线工业语音识别引擎**与**七道安全决策闸门工控操作员**。

---

## 1. 四段式可插拔离线工业 ASR 管线

针对工业场景中普遍存在的设备底噪、中英文混合术语（如 `ACOPOStrak`、`ParID`、`AutoCycle`）、错误码口语数字和无网络离线部署需求，系统将语音识别解耦为 4 个独立可测试、可单独关闭、支持自动降级的阶段：

```text
音频 (16kHz mono WAV / 麦克风流)
  │
  ▼
[Stage 1] 可插拔 ASR 后端 (industrial_asr/asr_backend/)
  ├── SenseVoiceBackend  (~234M, 原生中文标点 + ITN + CTC 后验置信度)
  ├── ParaformerBackend  (~220M, 非自回归快速推理)
  ├── WhisperBackend     (Whisper-Medium + Stage-2 LoRA / CTranslate2 INT8)
  └── OnnxBackend        (轻量化 ONNX Runtime 离线推理)
  │
  ▼
[Stage 2] 标点恢复 (industrial_asr/postprocess/punctuation.py)
  · SenseVoice 自动跳过；Whisper/Paraformer 启用 ct-punc 轻量标点恢复
  │
  ▼
[Stage 3] 结构化工业知识库 + 规则后处理 (industrial_asr/knowledge/, postprocess/rules.py)
  · 按优先级执行：错误码数字归一化 → 工业术语标准形 → 上下文数字保护（保留“一台/一下”）→ 简繁统一
  · 附带审计记录 rule_changes，确保每处改写可追溯
  │
  ▼
[Stage 4] 受限本地 LLM 纠错（可选, industrial_asr/postprocess/llm_corrector.py）
  · 本地 Qwen2.5-1.5B-Instruct (GGUF int4, llama-cpp-python)
  · 仅注入当前句 Top-K 工业术语证据包，绝不开放全文自由改写
  · Validator 强校验：空输出、多行输出、长度变化 >30%、无证据改写均自动拒绝并降级回 Stage 3
```

### 降级链原则

任意后处理阶段发生加载失败、推理超时或验证器拦截时，管线自动回退到上一阶段输出（`LLM -> Rule -> Punctuation -> ASR`），确保工业现场持续可用不崩溃。

---

## 2. 七道安全决策闸门与零写入保障

工控语音控制的核心难点不在于“发得出命令”，而在于**“在不该动的时候绝对不能误写入 PLC”**。`industrial_asr/voice_operator/voice_loop.py` 与 `safety_models.py` 严格按以下顺序执行 7 道闸门：

| 闸门 | 检查内容 | 决策动作 | PLC 写入数 | 设计意义 |
| :---: | :--- | :---: | :---: | :--- |
| **①** | ASR 句级置信度 `< 0.75` 或空文本 | **重说** | **0** | 过滤噪声、含糊发音与背景人声干扰 |
| **②** | 否定词检测（如“不要启动”“先别调速”） | **拒绝** | **0** | 必须早于参数校验，绝不猜测或反向执行 |
| **③** | 意图解析 / 状态问询分流 | **问答 / 重说** | **0** | 问句走只读分支，永不申请租约或落为控制指令 |
| **④** | 本地参数完整性与范围校验（含相对调速推算） | **拒绝** | **0** | 越界参数在客户端写前拦下，给出中文范围指引 |
| **⑤** | 实时设备状态与安全联锁检查 | **拒绝** | **0** | 区分启动前置、运行中调速、停稳检查与堵料恢复 |
| **⑥** | 高风险动作两轮确认 + 状态快照重读比对 | **确认** | **0（首轮）** | 首轮仅挂起内存事务；二轮重读全部联锁，漂移即作废 |
| **⑦** | 三阶段原子 OPC UA 下发 + 诚实回执播报 | **执行** | 写入并审计 | 仅 `code==0 && mechanical_outcome==1` 播报“已完成” |

### 独立工程安全增强

1. **三阶段原子写时序（`opcua_client.py`）**：严格按 `元数据 (RequestId/SafetyConfirmed) -> 参数节点 -> 触发位 Trigger=True（单独最后写）` 顺序下发，杜绝 PLC 在参数未就绪时读取旧参数。
2. **两轮确认状态漂移保护**：等待确认的 30 秒窗口内，若急停、安全门、光幕、驱动器就绪、报警、模式、方向、当前设定值、堵料等任一前提发生变化，即便操作员说“确认”也会立即作废事务并保持零写入。
3. **独立租约心跳线程**：心跳在后台守护线程独立递增 `ClientHeartbeat`，与语音采集/ASR 推理线程彻底隔离，避免长音频推理导致控制租约超时丢失。
4. **三级离线 TTS 容错**：
   - Tier 1：每次动态播报启用独立子进程合成播放（单次异常可回收，绝不累积中毒）；
   - Tier 2：进程内 SAPI 置于限时守护线程，超时即熔断禁用；
   - Tier 3：11 条关键安全短语预置离线 WAV 缓存（`tts_cache/`），极端环境下仍保证关键安全告警可外放。
5. **CUDA Kernel 实测探测降级（`asr_server.py`）**：启动时执行轻量 CUDA Tensor 乘加实测代替仅查 `torch.cuda.is_available()`，防止驱动/架构不匹配导致“启动正常、首次推理崩溃”。
