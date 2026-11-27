# 通用工业 OPC UA 协议与内置虚拟 PLC 说明

**Industrial-Voice-Guard** 通过标准 OPC UA（IEC 62541）与下游 PLC 或网关通信，实现了传输层、安全规则引擎与设备仿真的完整解耦。

---

## 1. 地址空间节点规范

所有节点均通过配置的 `opcua.namespace_uri`（默认 `urn:industrial-voice-guard:opcua:v1`）在连接时动态解析 Namespace Index，绝不硬编码索引号。

| 节点分组 | 权限 | 核心节点 | 用途 |
| :--- | :---: | :--- | :--- |
| `IVSO/Bridge/*` | 只读 | `BridgeState`, `SouthboundConnected`, `SouthboundWatchdogOk`, `SouthboundDataAgeMs` | 链路健康、看门狗与数据新鲜度（超过 2000ms 判为不可信） |
| `IVSO/Session/*` | 读写 | `AcquireControl`, `ReleaseControl`, `ClientHeartbeat`, `HasControl`, `LeaseRemainingMs` | 独占控制租约申请、6 秒看门狗心跳续租与主动释放 |
| `IVSO/Status/*` | 只读 | `InterfaceVersion`, `EquipmentState`, `Running`, `Mode`, `SpeedActual`, `SpeedSetpointActive`, `EStopActive`, `DoorClosed`, `LightCurtainClear`, `DriveReady`, `JamDetected`, `Alarm` | 设备运行遥测与物理安全联锁实时快照 |
| `IVSO/Capabilities/*` | 只读 | `Supports*`, `MinSpeedPercent`, `MaxSpeedPercent`, `ConfirmSpeedPercent` | 下游设备能力掩码与高风险阈值动态下发 |
| `IVSO/Alarms/*` | 只读 | `Active`, `ActiveCodes`, `ActiveSeverities`, `ActiveTexts`, `ResetPermitted` | 活动报警并行数组（客户端强制校验数组等长一致性） |
| `IVSO/Commands/*` | 只写 | `RequestId`, `InteractionId`, `SafetyConfirmed`, 参数节点及 16 类布尔触发位 | 命令下发（受写审计账本 `command_writes` 全程监控） |
| `IVSO/Result/*` | 只读 | `LastRequestId`, `LastResultCode`, `ForwardedToPLC`, `BlockedReason`, `MechanicalOutcome`, `ResultOrigin` | 与 `RequestId` 严格匹配的异步执行回执 |

---

## 2. 支持的 16 类工业控制指令

| 指令名 | 中文含义 | 参数与合法范围 | 二次确认策略 |
| :--- | :--- | :--- | :--- |
| `Start` | 启动 | 无 | 反转方向启动时需确认 |
| `Stop` | 停止 | 无 | 直接执行 |
| `QuickStop` | 快速停车 | 无 | 直接执行（优先中断待确认事务） |
| `Reset` | 复位报警 | 无 | 需 `ResetPermitted == True` |
| `Acknowledge` | 确认报警 | `AckAlarmCode` (0–65535) | 直接执行 |
| `ApplySpeed` | 调整转速 | `SpeedSetpoint` (10–100%) | 目标转速 ≥ 80% 需确认 |
| `ApplySpeedDelta` | 相对调速 | `SpeedDelta` (-50 ~ +50) | 推算结果 ≥ 80% 需确认 |
| `ApplyRamp` | 调加减速 | `AccelerationTimeMs` (500–10000ms), `DecelerationTimeMs` (300–10000ms)，支持单独设置 | 加速 < 1000ms 或减速 < 500ms 需确认 |
| `ApplyDirection` | 换向 | `DirectionSetpoint` (0=正转, 1=反转) | 停稳前置 + 始终需确认 |
| `JogStart` | 点动 | `JogDirection` (0/1), `JogSpeed` (5–20%), `JogDurationMs` (100–2000ms) | 手动停稳前置；反转或时长 > 1000ms 需确认 |
| `JogReverse` | 反向点动 | 无 | 仅手动模式 + 可逆堵料报警 + 始终需确认 |
| `IndexMove` | 定长移动 | `IndexTarget` (0/1/2), `IndexTimeoutMs` (500–10000ms), `IndexDistanceMm` (1–2000mm，仅 Target=2) | 停稳前置 |
| `AutoCycleStart/Pause/Resume/Stop` | 自动循环控制 | 无 | 直接执行 |

---

## 3. 内置虚拟 PLC 服务端使用指南

无需外接实体 PLC，可直接运行内置的纯 Python OPC UA 仿真服务端：

```bash
python scripts/run_mock_plc.py --endpoint opc.tcp://127.0.0.1:4840
```

服务端内置交互式故障注入控制台，支持以下实时命令：
- `estop on` / `estop off`：按下或释放急停（触发 Alarm 101，立刻强制停机并拦截一切运动指令）；
- `door open` / `door close`：打开或关闭安全门（触发 Alarm 103）；
- `curtain block` / `curtain clear`：遮挡或清除安全光幕（触发 Alarm 105）；
- `jam on` / `jam off`：注入或清除可逆输送堵料故障（Alarm 301，可演练手动模式下 `JogReverse` 恢复流程）；
- `overload on` / `overload off`：注入或清除驱动过载报警（Alarm 201）；
- `mode manual` / `mode auto`：切换手动 / 自动运行模式；
- `status`：查看设备状态、速度、安全联锁与控制租约状态。

---

## 4. 切换到真实工业 PLC

将软件从本地虚拟 PLC 切换到真实产线 OPC UA Server 时，只需修改 [industrial_asr/voice_operator/config.yaml](industrial_asr/voice_operator/config.yaml)：

```yaml
opcua:
  endpoint: "opc.tcp://<your-plc-ip>:4840"
  namespace_uri: "<your-plc-namespace-uri>"
```

若现场启用加密通信，请同步配置 `security_policy` 与 `security_mode` 并在独立 OT 网段部署。
