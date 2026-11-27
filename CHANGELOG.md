# Changelog

All notable changes to **Industrial-Voice-Guard** are documented in this file.

## [1.0.0] - 2026-11-27

### Added
- **Clean-room Generic OPC UA Safety Stack**:
  - `protocol_schema.py`: Declarative typed parameter/command specifications for 16 industrial control actions and localized operator diagnostic catalogs.
  - `safety_models.py`: Decoupled `StatusSnapshot`, `CommandResult`, `Capabilities`, `AlarmList`, and stateless `SafetyRuleEngine`.
  - `opcua_client.py`: Thread-safe `IndustrialOpcUaClient` enforcing dynamic namespace URI resolution, monotonic `RequestId` synchronization, independent background lease heartbeat, atomic 3-phase command writes, and write audit ledger.
- **Built-in Virtual PLC Simulator (`mock_plc_server.py` & `scripts/run_mock_plc.py`)**:
  - Zero-hardware-dependency OPC UA server + `InMemoryOpcUaClient` with interactive fault injection (`estop`, `door`, `curtain`, `jam`, `overload`, `mode`) for reproducible out-of-the-box evaluation.
- **Unified Launcher (`scripts/run_voice_console.py`)**:
  - Added `--mode demo | qt | web | cli` entry point including a 2-second self-contained 7-gate safety walkthrough.
- **Open-Source Governance & CI**:
  - Added `LICENSE` (Apache-2.0), `NOTICE`, `SECURITY.md`, `CONTRIBUTING.md`, `docs/architecture.md`, `docs/opcua_protocol.md`, and `.github/workflows/ci.yml`.
- **End-to-End Safety Tests**:
  - Added `tests/test_opcua_client_and_mock_plc.py` verifying lease enforcement, 3-phase trigger-last ordering, interlock blocking, high-risk confirmation, and jam recovery.

### Changed
- Removed all environment-specific absolute paths, private helper scripts, and temporary presentation artifacts; generalized all configuration files for cross-machine portability.

---

## [0.9.0] - 2026-09-10

### Added
- **CUDA Blackwell Runtime Probe & Fallback**: Added active CUDA tensor kernel verification in `asr_server.py` to detect unsupported GPU architectures at startup and gracefully fall back to CPU instead of crashing on first inference.
- **Single-Parameter `ApplyRamp` & Dual-Threshold Confirmation**: Allowed setting acceleration or deceleration time independently while reporting all triggered risk thresholds together in confirmation prompts.
- **Relative Speed Before/After Speech Feedback**: Captured pre-execution state snapshots to report explicit before/after speed transitions.

### Fixed
- **3-Tier Offline TTS Resilience**: Fixed Windows COM message-pump hangs in in-process `pyttsx3` via bounded daemon threads + poisoning circuit breaker, isolated subprocess synthesis, and guaranteed 11-phrase offline WAV fallback.
- **Command Intent Boundary Hardening**: Separated absolute speed (`ApplySpeed`), relative speed delta (`ApplySpeedDelta`), and ramp timing (`ApplyRamp`) with dedicated noun-first markers and `rfind` parsing.
- **Operator Feedback Clarity**: Eliminated raw variable names from rejection messages, replacing them with Chinese parameter names, valid bounds, and actionable next-step guidance.

---

## [0.6.0] - 2026-08-23

### Added
- **7-Gate Safety Decision Engine (`voice_loop.py`)**: Enforced strict gate ordering (`Confidence -> Negation -> Intent/QA -> Bounds -> Interlocks -> Confirmation -> Dispatch`) with zero-write auditing on all non-execution paths.
- **Two-Round Snapshot Re-Verification**: Added full interlock snapshot comparison on confirmation round to cancel transactions automatically whenever equipment state drifts.
- **PySide6 Industrial Control Console (`qt_ui.py`)**: Added real-time PLC telemetry cards, confidence bar, color-coded zero-write indicator, 100-entry decision audit table, push-to-talk silence auto-stop, and bilingual English fallback routing.
- **SenseVoice CTC Posterior Confidence & ONNX Backend**: Added CTC-based utterance confidence estimation and ONNX inference support (`onnx_backend.py`, `onnx_frontend.py`).

---

## [0.3.0] - 2026-07-05

### Added
- **Four-Stage Pluggable Industrial ASR Pipeline**: Implemented `audio -> ASR (Whisper | SenseVoice | Paraformer) -> ct-punc -> RuleNormalizer -> Constrained Local LLM (Qwen2.5-1.5B GGUF)` with stage-by-stage automatic fallback.
- **Structured Industrial Knowledge Base**: Implemented schema-driven terminology storage (`industrial_asr/knowledge/`), top-k evidence retrieval, and strict LLM output validator rejecting hallucinations or >30% length drift.
- **Head-to-Head ASR Benchmark Suite**: Added reproducible evaluation scripts across Whisper-Medium LoRA, SenseVoice-Small, and Paraformer-Large.

---

## [0.1.0] - 2026-06-06

### Added
- Initial industrial ASR training and evaluation framework based on Whisper-Medium LoRA fine-tuning, CTranslate2 (`faster-whisper`) quantization export, industrial keyword recall metrics, and dataset manifest builders.
