# Security & Industrial Safety Policy

## 1. Safety-Critical Scope & Hard-Interlock Disclaimer

**Industrial-Voice-Guard** implements software-side safety gating for voice-driven human-machine interaction (HMI) over OPC UA:

- **Zero-Write Guarantee on Non-Execution Paths**: Low-confidence utterances (Gate 1), explicit negations (Gate 2), unparsed speech (Gate 3), out-of-range parameters (Gate 4), failed safety preconditions (Gate 5), and first-round high-risk confirmation prompts (Gate 6) **must never write to any `IVSO/Commands/*` node**.
- **Two-Round Snapshot Re-Verification**: Every high-risk command (`ApplySpeed >= 80%`, `ApplyDirection`, `JogReverse`, `ApplyRamp` below risk thresholds, reverse `Start`, high-risk `JogStart`) captures an equipment snapshot on Round 1 and re-reads all interlocks on Round 2; any state drift cancels the transaction with zero writes.
- **No Auto-Retry on Unknown Outcomes**: When a command receipt times out (`ResultOrigin == 2`), the client never retries automatically and explicitly instructs the operator to inspect physical equipment state.

> **Important Industrial Safety Notice**: Software voice gating is a **defense-in-depth supervisory layer** and **never** replaces certified hardware safety PLCs, physical E-Stop loops, safety door interlocks, or light curtains (IEC 61508 / ISO 13849). Always enforce hard safety interlocks inside the PLC.

## 2. Network & Deployment Hardening

- **Offline-First Operation**: Core ASR inference, punctuation restoration, rule normalization, intent parsing, and TTS fallback run 100% offline with zero external API calls.
- **OPC UA Transport Security**: Local simulation defaults to `security_policy: None` on `127.0.0.1:4840`. For factory LAN deployments, restrict OPC UA endpoints to isolated OT VLANs and enable `Basic256Sha256` / `SignAndEncrypt` with client certificates.
- **No Secrets in Configuration**: Never commit API keys, SMTP credentials, or private certificates into `configs/`. Use environment variables for optional scripts.

## 3. Reporting Security or Safety Gate Bugs

If you discover a safety-gate bypass (e.g. a malformed utterance causing unintended OPC UA command writes) or security vulnerability:

1. Please **do not** disclose exploitable industrial bypasses publicly before a fix is available.
2. Open a private security advisory in the repository (or contact the maintainers directly via the repository contact email).
3. Include the exact utterance/input, equipment `StatusSnapshot`, expected decision, and observed `write_log` trace so we can add a permanent regression test.
