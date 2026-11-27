#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""工业语音安全操作员的 Gradio 控制台(P3)。"""

import argparse
import math
import sys
import threading
from contextlib import nullcontext
from html import escape as _esc

import yaml

try:
    from .voice_loop import (
        VoiceOperator, init_asr, init_tts, load_lexicon, shutdown_tts,
    )
    from .ivso_client import IvsoClient, PARAM_ZH, param_display_text
except ImportError:
    from voice_loop import VoiceOperator, init_asr, init_tts, load_lexicon, shutdown_tts
    from ivso_client import IvsoClient, PARAM_ZH, param_display_text


class WebSession(object):
    """本机单用户控制会话。所有控制与刷新操作共用同一把锁。"""

    def __init__(self, config_path, threshold=0.75):
        self.config_path = config_path
        self.threshold = threshold
        self.confirmation_timeout_s = _read_confirmation_timeout(config_path)
        self.client = IvsoClient.from_config(config_path)
        self.operator = None
        self.connected = False
        self.error = None
        self.state_error = None
        self.last_snapshot = None
        self.refresh_cache = {}
        self.lock = threading.RLock()

    def start(self):
        """连接 Bridge、取得租约并创建决策器；失败时保留可重试界面。"""
        with self.lock:
            try:
                if self.client.connected:
                    self.client.disconnect()
                self.client.connect()
                self.client.acquire_control()
                self.operator = VoiceOperator(
                    self.client,
                    log_path=None,
                    threshold=self.threshold,
                    confirmation_timeout_s=self.confirmation_timeout_s,
                )
                self.connected = True
                self.error = None
                self.state_error = None
                try:
                    self.last_snapshot = self.client.snapshot()
                except Exception as exc:
                    self.last_snapshot = None
                    self.state_error = str(exc)
            except Exception as exc:
                try:
                    self.client.disconnect()
                except Exception:
                    pass
                self.operator = None
                self.connected = False
                self.last_snapshot = None
                self.error = str(exc)

    def stop(self):
        with self.lock:
            try:
                if self.client.connected:
                    self.client.disconnect()
            except Exception:
                pass
            finally:
                self.connected = False


_SESSION = None


def _read_config(config_path):
    try:
        with open(config_path, "r", encoding="utf-8") as handle:
            return yaml.safe_load(handle) or {}
    except Exception:
        return {}


def _read_threshold(config_path):
    return float(_read_config(config_path).get("asr", {}).get(
        "confidence_threshold", 0.75))


def _read_confirmation_timeout(config_path):
    return max(float(_read_config(config_path).get("safety", {}).get(
        "confirmation_timeout_s", 30.0)), 1.0)


def _session_guard(session):
    lock = getattr(session, "lock", None)
    return lock if lock is not None else nullcontext()


def _refresh_cache(session):
    cache = getattr(session, "refresh_cache", None)
    if cache is None:
        cache = {}
        session.refresh_cache = cache
    return cache


_CSS = r"""
:root {
  --ivso-ink: #dce9f5;
  --ivso-muted: #8094a8;
  --ivso-panel: rgba(13, 28, 45, .94);
  --ivso-line: rgba(126, 164, 190, .16);
  --ivso-cyan: #25c2d8;
  --ivso-green: #35d07f;
  --ivso-amber: #f2b84b;
  --ivso-red: #ff667a;
}
body, .gradio-container {
  background: radial-gradient(circle at 85% 0%, #123956 0, #071522 34%, #050e17 100%) !important;
  color: var(--ivso-ink) !important;
}
.gradio-container { max-width: 1480px !important; padding: 22px 26px 32px !important; }
footer { display: none !important; }
#ivso-header { margin-bottom: 14px; }
.ivso-hero { display:flex; justify-content:space-between; align-items:flex-end; gap:24px; }
.ivso-kicker { color:var(--ivso-cyan); font:700 11px/1.3 ui-monospace,Consolas,monospace;
  letter-spacing:2.2px; text-transform:uppercase; margin-bottom:7px; }
.ivso-hero h1 { margin:0; color:#f3f8fc; font-size:30px; letter-spacing:-.7px; }
.ivso-hero p { margin:6px 0 0; color:var(--ivso-muted); font-size:13px; }
.ivso-live { color:#9db1c4; font:600 12px/1.4 ui-monospace,Consolas,monospace; }
.ivso-live::before { content:""; display:inline-block; width:7px; height:7px; border-radius:50%;
  background:var(--ivso-cyan); margin-right:8px; box-shadow:0 0 12px var(--ivso-cyan); }
.ivso-shell, .ivso-card { background:var(--ivso-panel); border:1px solid var(--ivso-line);
  border-radius:16px; box-shadow:0 18px 50px rgba(0,0,0,.18); }
.ivso-shell { padding:12px 15px; }
.ivso-card { padding:17px 18px; margin-bottom:12px; }
.ivso-section-title { display:flex; align-items:center; justify-content:space-between; color:#eef6fc;
  font-size:13px; font-weight:750; letter-spacing:.2px; margin:0 0 13px; }
.ivso-section-title span { color:#668096; font:600 10px/1 ui-monospace,Consolas,monospace; letter-spacing:1.4px; }
.ivso-muted { color:var(--ivso-muted); }
.ivso-status { display:flex; align-items:center; gap:10px; min-height:36px; }
.ivso-status-copy { min-width:0; }
.ivso-status-main { font-weight:750; color:#edf6fc; }
.ivso-status-sub { color:var(--ivso-muted); font:500 11px/1.5 ui-monospace,Consolas,monospace;
  overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
.ivso-dot { width:10px; height:10px; flex:0 0 auto; border-radius:50%; }
.ivso-dot-ok { background:var(--ivso-green); box-shadow:0 0 15px rgba(53,208,127,.7); }
.ivso-dot-bad { background:var(--ivso-red); box-shadow:0 0 15px rgba(255,102,122,.65); }
.ivso-dot-warn { background:var(--ivso-amber); box-shadow:0 0 15px rgba(242,184,75,.55); }
.ivso-write { min-height:44px; border-radius:12px; display:flex; align-items:center; gap:11px;
  padding:9px 13px; font-weight:760; font-size:13px; }
.ivso-write small { display:block; font-weight:500; opacity:.72; margin-top:1px; }
.ivso-write-safe { color:#aaf2cb; border:1px solid rgba(53,208,127,.28); background:rgba(53,208,127,.09); }
.ivso-write-fired { color:#ffd3d9; border:1px solid rgba(255,102,122,.35); background:rgba(255,102,122,.12); }
.ivso-lamp { width:13px; height:13px; flex:0 0 auto; border-radius:50%; background:currentColor;
  box-shadow:0 0 16px currentColor; }
.ivso-decision { position:relative; overflow:hidden; min-height:190px; }
.ivso-decision::before { content:""; position:absolute; left:0; top:0; bottom:0; width:4px; background:var(--decision); }
.ivso-action { display:flex; align-items:center; gap:12px; color:var(--decision); font-size:28px;
  font-weight:830; letter-spacing:-.4px; margin:4px 0 8px; }
.ivso-action-icon { display:grid; place-items:center; width:42px; height:42px; border-radius:12px;
  background:color-mix(in srgb, var(--decision) 13%, transparent); font-size:20px; }
.ivso-reason { color:#b9c9d7; font-size:13px; line-height:1.65; min-height:42px; }
.ivso-asr { margin-top:14px; padding:12px 13px; border-radius:11px; background:rgba(2,10,17,.42);
  border:1px solid rgba(126,164,190,.11); color:#edf7fd; font-size:15px; }
.ivso-asr-meta { display:flex; justify-content:space-between; color:var(--ivso-muted); font-size:10px;
  text-transform:uppercase; letter-spacing:1px; margin-bottom:6px; }
.ivso-meta-grid { display:grid; grid-template-columns:repeat(3,1fr); gap:8px; margin-top:12px; }
.ivso-meta { padding:9px 10px; border-radius:10px; background:rgba(126,164,190,.06); }
.ivso-meta .k { color:#71899d; font-size:10px; margin-bottom:3px; }
.ivso-meta .v { color:#d8e7f2; font:650 12px/1.35 ui-monospace,Consolas,monospace; overflow-wrap:anywhere; }
.ivso-feedback { display:flex; gap:10px; align-items:flex-start; color:#cad9e5; line-height:1.65; font-size:13px; }
.ivso-feedback-mark { color:var(--ivso-cyan); font-size:18px; line-height:1.2; }
.ivso-state-head { display:flex; align-items:center; justify-content:space-between; margin-bottom:13px; }
.ivso-badge { border-radius:999px; padding:5px 9px; font-size:11px; font-weight:750; }
.ivso-badge-ok { color:#9eebc1; background:rgba(53,208,127,.12); }
.ivso-badge-bad { color:#ffc0ca; background:rgba(255,102,122,.13); }
.ivso-badge-idle { color:#c2d0db; background:rgba(126,164,190,.1); }
.ivso-state-name { color:#edf6fc; font-weight:760; font-size:17px; }
.ivso-metrics { display:grid; grid-template-columns:1fr 1fr; gap:8px; }
.ivso-metric { min-height:58px; padding:10px 11px; border-radius:11px; background:rgba(2,10,17,.34);
  border:1px solid rgba(126,164,190,.10); }
.ivso-metric .k { color:#71899d; font-size:10px; margin-bottom:4px; }
.ivso-metric .v { color:#e1edf6; font-size:14px; font-weight:730; }
.ivso-pending { border:1px solid rgba(242,184,75,.34); background:rgba(242,184,75,.10);
  color:#f7d997; padding:12px 13px; border-radius:12px; font-size:12px; line-height:1.55; margin-top:10px; }
.ivso-pending strong { color:#ffe6ad; }
.ivso-banner { border-radius:11px; padding:11px 13px; font-size:12px; font-weight:650; }
.ivso-banner-ok { color:#a8efc9; background:rgba(53,208,127,.08); border:1px solid rgba(53,208,127,.2); }
.ivso-banner-bad { color:#ffbdc7; background:rgba(255,102,122,.1); border:1px solid rgba(255,102,122,.28); }
#ivso-ptt { min-height:54px; font-size:16px; font-weight:800; }
#ivso-ptt button { background:linear-gradient(135deg,#16a4bb,#167b9c) !important; border:none !important;
  box-shadow:0 10px 28px rgba(22,164,187,.20); }
#ivso-command textarea { background:rgba(2,10,17,.48) !important; color:#edf6fc !important;
  border-color:rgba(126,164,190,.18) !important; }
#ivso-history { border:1px solid var(--ivso-line) !important; border-radius:14px !important; overflow:hidden; }
#ivso-history table, #ivso-history th, #ivso-history td { background:#0b1b2a !important; color:#cbdbe7 !important; }
#ivso-history th { color:#7f9ab0 !important; font-size:11px !important; }
.ivso-helper { color:#6f879a; font-size:11px; line-height:1.55; margin-top:7px; }
@media (max-width: 900px) {
  .gradio-container { padding:15px !important; }
  .ivso-hero { align-items:flex-start; flex-direction:column; gap:10px; }
  .ivso-meta-grid { grid-template-columns:1fr; }
}
"""


_STATE_ZH = {
    0: "离线", 10: "已停止", 20: "待机就绪", 30: "启动中", 40: "运行中",
    50: "停止中", 60: "故障", 70: "联锁保护", 80: "急停状态", 90: "快速停车",
}

_DECISION_STYLES = {
    "执行": ("#35d07f", "▶"),
    "确认": ("#f2b84b", "?"),
    "拒绝": ("#ff667a", "×"),
    "重说": ("#ee8f4d", "↻"),
    "问答": ("#25c2d8", "i"),
    "异常": ("#c58cff", "!"),
}

_COMMAND_ZH = {
    "Start": "启动", "Stop": "停止", "QuickStop": "快速停车",
    "ApplySpeed": "设定转速", "ApplyDirection": "换向",
    "JogStart": "点动", "JogReverse": "反向点动", "Reset": "复位",
    "Acknowledge": "确认报警", "AutoCycleStart": "启动自动循环",
    "AutoCycleStop": "停止自动循环", "AutoCyclePause": "暂停自动循环",
    "AutoCycleResume": "恢复自动循环",
}


def _command_name(command):
    if not command:
        return "—"
    return "%s · %s" % (_COMMAND_ZH.get(command, command), command)


def _format_params(params):
    if not params:
        return "—"
    # 参数名/枚举值用中文含义展示(05 速查表第 1 节),避免
    # 「JogDirection=1」这类裸变量值。
    return ", ".join(
        "%s=%s" % (PARAM_ZH.get(key, key), param_display_text(key, value))
        for key, value in params.items())


def _normalise_confidence(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(value):
        return 0.0
    return min(max(value, 0.0), 1.0)


def format_write_indicator(written):
    if written:
        return ('<div class="ivso-write ivso-write-fired ivso-light-red"><span class="ivso-lamp"></span>'
                '<div>本轮发生控制写入<small>命令已下发，请核对设备响应</small></div></div>')
    return ('<div class="ivso-write ivso-write-safe ivso-light-green"><span class="ivso-lamp"></span>'
            '<div>本轮保持零写入<small>未触发任何设备命令</small></div></div>')


def format_state(snap):
    if snap is None:
        return ('<div class="ivso-card"><div class="ivso-section-title">实时设备状态'
                '<span>PLC TELEMETRY</span></div><div class="ivso-muted">'
                '未连接或尚未取得可信状态，请检查 Bridge。</div></div>')
    state_zh = _STATE_ZH.get(snap.equipment_state, "未知(%s)" % snap.equipment_state)
    if snap.estop_active or snap.alarm:
        badge_cls, badge_text = "ivso-badge-bad", "需处理"
    elif snap.running:
        badge_cls, badge_text = "ivso-badge-ok", "正常运行"
    else:
        badge_cls, badge_text = "ivso-badge-idle", "安全静止"
    actual = "%.0f%%" % snap.speed_actual if snap.speed_actual is not None else "—"
    setpoint = "%s%%" % snap.speed_setpoint_active if snap.speed_setpoint_active is not None else "—"
    values = (
        ("实际转速", actual), ("目标转速", setpoint),
        ("急停回路", "已触发" if snap.estop_active else "未激活 / 正常"),
        ("安全门", "已关闭" if snap.door_closed else "未关闭"),
        ("报警状态", "有报警" if snap.alarm else "无报警"),
        ("数据质量", "可信" if snap.data_trustworthy else "不可信"),
    )
    metrics = "".join(
        '<div class="ivso-metric"><div class="k">%s</div><div class="v">%s</div></div>'
        % (_esc(key), _esc(value)) for key, value in values)
    return ('<div class="ivso-card"><div class="ivso-section-title">实时设备状态'
            '<span>PLC TELEMETRY</span></div><div class="ivso-state-head">'
            '<div class="ivso-state-name">%s</div><div class="ivso-badge %s">%s</div>'
            '</div><div class="ivso-metrics">%s</div></div>'
            % (_esc(state_zh), badge_cls, badge_text, metrics))


def format_decision(record):
    if record is None:
        return ('<div class="ivso-card ivso-decision" style="--decision:#527087">'
                '<div class="ivso-section-title">安全决策中枢<span>DECISION CORE</span></div>'
                '<div class="ivso-action"><span class="ivso-action-icon">·</span>等待输入</div>'
                '<div class="ivso-reason">系统会在这里解释识别结果、安全闸门与执行原因。</div>'
                '<div class="ivso-asr"><div class="ivso-asr-meta"><span>识别文本</span>'
                '<span>CONFIDENCE —</span></div><span class="ivso-muted">尚无输入</span></div></div>')
    decision = record.get("decision", {})
    intent = record.get("intent", {})
    asr = record.get("asr", {})
    action = str(decision.get("action") or "异常")
    color, icon = _DECISION_STYLES.get(action, ("#8fa5b7", "·"))
    confidence = _normalise_confidence(asr.get("confidence"))
    text = str(asr.get("text") or "")
    text_html = _esc(text) if text else '<span class="ivso-muted">未识别到有效语音</span>'
    return (
        '<div class="ivso-card ivso-decision" style="--decision:%s">'
        '<div class="ivso-section-title">安全决策中枢<span>DECISION CORE</span></div>'
        '<div class="ivso-action"><span class="ivso-action-icon">%s</span>%s</div>'
        '<div class="ivso-reason">%s</div>'
        '<div class="ivso-asr"><div class="ivso-asr-meta"><span>识别文本</span>'
        '<span>CONFIDENCE %.1f%%</span></div>%s</div>'
        '<div class="ivso-meta-grid">'
        '<div class="ivso-meta"><div class="k">解析命令</div><div class="v">%s</div></div>'
        '<div class="ivso-meta"><div class="k">参数</div><div class="v">%s</div></div>'
        '<div class="ivso-meta"><div class="k">风险等级</div><div class="v">%s</div></div>'
        '</div></div>'
    ) % (
        color, icon, _esc(action), _esc(str(decision.get("reason") or "未提供原因")),
        confidence * 100, text_html, _esc(_command_name(intent.get("command"))),
        _esc(_format_params(intent.get("params") or {})),
        _esc(str(decision.get("risk_level") or "—")),
    )


def format_feedback(record):
    feedback = str((record or {}).get("feedback") or "等待输入与系统反馈…")
    return ('<div class="ivso-card"><div class="ivso-section-title">语音反馈'
            '<span>OPERATOR FEEDBACK</span></div><div class="ivso-feedback">'
            '<span class="ivso-feedback-mark">◖</span><div>%s</div></div></div>'
            % _esc(feedback))


def format_pending(operator):
    if operator is None or operator.pending is None:
        return ""
    import time
    pending = operator.pending
    created_at = pending.get("created_at") if isinstance(pending, dict) else pending.created_at
    command = pending.get("command") if isinstance(pending, dict) else pending.command
    params = pending.get("params") if isinstance(pending, dict) else pending.params
    timeout_s = float(getattr(operator, "confirmation_timeout_s", 30.0))
    elapsed = time.time() - created_at if created_at is not None else 0.0
    remaining = max(0, int(math.ceil(timeout_s - elapsed)))
    return ('<div class="ivso-pending"><strong>高风险操作等待确认 · %d 秒</strong><br>'
            '%s（%s）<br>请选择“确认执行”或“取消操作”，也可直接下达新的完整指令。</div>'
            % (remaining, _esc(_command_name(command)), _esc(_format_params(params))))


def format_history(records):
    headers = ["时间", "识别文本", "决策", "命令", "理由", "写入"]
    rows = []
    for record in reversed(records[-100:]):
        decision = record.get("decision", {})
        intent = record.get("intent", {})
        rows.append([
            record.get("timestamp", ""), record.get("asr", {}).get("text", ""),
            decision.get("action", ""), _COMMAND_ZH.get(intent.get("command"), intent.get("command") or ""),
            decision.get("reason", ""), "是" if record.get("opcua", {}).get("written") else "否",
        ])
    return rows, headers


def format_selfcheck(records):
    invalid = [record for record in records
               if record.get("decision", {}).get("action") in ("拒绝", "重说", "确认", "问答")
               and record.get("opcua", {}).get("written")]
    if invalid:
        return ('<div class="ivso-banner ivso-banner-bad">自查未通过 · 安全审计发现 '
                '%d 条非执行决策发生了控制写入</div>' % len(invalid))
    return ('<div class="ivso-banner ivso-banner-ok">自查通过 · 安全审计通过 · %d 条决策中，'
            '所有非执行分支均保持零写入</div>' % len(records))


def format_status(session):
    endpoint = _esc(str(getattr(session.client, "endpoint", "—")))
    if session.connected and getattr(session, "state_error", None):
        return ('<div class="ivso-status"><span class="ivso-dot ivso-dot-warn"></span>'
                '<div class="ivso-status-copy"><div class="ivso-status-main">连接正常 · 状态读取异常</div>'
                '<div class="ivso-status-sub">%s</div></div></div>'
                % _esc(str(session.state_error)))
    if session.connected:
        return ('<div class="ivso-status"><span class="ivso-dot ivso-dot-ok"></span>'
                '<div class="ivso-status-copy"><div class="ivso-status-main">Bridge 已连接 · 控制租约有效</div>'
                '<div class="ivso-status-sub">%s</div></div></div>' % endpoint)
    return ('<div class="ivso-status"><span class="ivso-dot ivso-dot-bad"></span>'
            '<div class="ivso-status-copy"><div class="ivso-status-main">Bridge 未连接</div>'
            '<div class="ivso-status-sub">%s</div></div></div>'
            % _esc(str(getattr(session, "error", None) or "请启动仿真并重新连接")))


def _latest_record(session):
    records = session.operator.records if session.operator else []
    return records[-1] if records else None


def _business_bundle(session, record=None):
    records = session.operator.records if session.operator else []
    if record is None:
        record = records[-1] if records else None
    rows, _ = format_history(records)
    written = bool(record and record.get("opcua", {}).get("written"))
    return (
        format_decision(record), format_feedback(record), format_write_indicator(written),
        format_pending(session.operator), rows, format_selfcheck(records), format_status(session),
    )


def _error_record(text, confidence, message, written=False):
    return {
        "timestamp": "", "asr": {"text": text, "confidence": confidence},
        "intent": {"command": None, "params": {}, "negation": False, "is_query": False},
        "decision": {"action": "异常", "reason": message, "risk_level": "—"},
        "opcua": {"written": bool(written), "request_id": None},
        "feedback": message,
    }


def _dispatch(session, text, confidence):
    """分发一条输入，返回七个兼容业务输出。"""
    with _session_guard(session):
        if not session.connected or session.operator is None:
            return _err_bundle(session, "未连接到 Bridge")
        text = str(text or "").strip()
        confidence = _normalise_confidence(confidence)
        try:
            session.operator.handle(text, confidence)
        except Exception as exc:
            written = bool(getattr(session.client, "command_write_count", 0))
            record = _error_record(text, confidence, "处理异常:%s" % exc, written)
            session.operator.records.append(record)
        return _business_bundle(session)


def handle_text(session, text):
    text = str(text or "").strip()
    if not text:
        return _err_bundle(session, "请输入指令文本") + ("",)
    return _dispatch(session, text, 1.0) + ("",)


def handle_ptt(session):
    if not session.connected or session.operator is None:
        return _err_bundle(session, "未连接到 Bridge")
    try:
        import industrial_asr.voice_operator.voice_loop as voice_loop
        if voice_loop._ASR is None:
            return _err_bundle(session, "ASR 未初始化")
        audio = voice_loop._record_utterance()
        if audio is None:
            return _dispatch(session, "", 0.0)
        result = voice_loop._ASR.transcribe_array(audio)
        return _dispatch(session, result.text, result.logprob_mean)
    except Exception as exc:
        return _err_bundle(session, "采音或识别失败:%s" % exc)


def _err_bundle(session, message):
    records = session.operator.records if session.operator else []
    rows, _ = format_history(records)
    record = _error_record("", 0.0, message)
    return (
        format_decision(record), format_feedback(record), format_write_indicator(False),
        format_pending(session.operator) if session.operator else "", rows,
        format_selfcheck(records), format_status(session),
    )


def _read_state(session):
    if not session.connected:
        return None
    try:
        snapshot = session.client.snapshot()
        session.last_snapshot = snapshot
        session.state_error = None
        return snapshot
    except Exception as exc:
        session.state_error = str(exc)
        return getattr(session, "last_snapshot", None)


def refresh_state(session):
    with _session_guard(session):
        state_html = format_state(_read_state(session))
        status_html = format_status(session)
        cache = _refresh_cache(session)
        cache["state"] = state_html
        cache["status"] = status_html
        return state_html, status_html


_PERIODIC_KEYS = (
    "state", "status", "pending", "decision",
    "feedback", "history", "selfcheck", "write",
)


def _periodic_payload(session, state_html=None):
    if state_html is None:
        state_html = format_state(getattr(session, "last_snapshot", None))
    bundle = _business_bundle(session)
    return (
        state_html, bundle[6], bundle[3], bundle[0],
        bundle[1], bundle[4], bundle[5], bundle[2],
    )


def _cache_periodic_payload(session, payload):
    cache = _refresh_cache(session)
    cache.update(zip(_PERIODIC_KEYS, payload))


def _skip_update():
    import gradio as gr
    return gr.skip()


def refresh_periodic(session):
    """差量同步状态与确认超时；未变化组件不触发前端 DOM 重绘。"""
    with _session_guard(session):
        if session.operator is not None:
            session.operator.expire_pending()
        state_html = format_state(_read_state(session))
        payload = _periodic_payload(session, state_html)
        cache = _refresh_cache(session)
        result = []
        for key, value in zip(_PERIODIC_KEYS, payload):
            if cache.get(key) == value:
                result.append(_skip_update())
            else:
                cache[key] = value
                result.append(value)
        return tuple(result)


def reconnect(session):
    session.stop()
    session.start()
    with _session_guard(session):
        try:
            session.client.reset_write_log()
        except Exception:
            pass
        bundle = _business_bundle(session)
        result = bundle + (format_state(_read_state(session)),)
        _cache_periodic_payload(
            session,
            (result[7], result[6], result[3], result[0],
             result[1], result[4], result[5], result[2]),
        )
        return result


def _dispatch_with_state(session, text, confidence=1.0):
    bundle = _dispatch(session, text, confidence)
    state_html, _ = refresh_state(session)
    result = bundle + (state_html,)
    _cache_periodic_payload(
        session,
        (result[7], result[6], result[3], result[0],
         result[1], result[4], result[5], result[2]),
    )
    return result


def _handle_text_with_state(session, text):
    result = handle_text(session, text)
    state_html, _ = refresh_state(session)
    output = result[:7] + (state_html, result[7])
    _cache_periodic_payload(
        session,
        (output[7], output[6], output[3], output[0],
         output[1], output[4], output[5], output[2]),
    )
    return output


def _handle_ptt_with_state(session):
    result = handle_ptt(session)
    state_html, _ = refresh_state(session)
    output = result + (state_html,)
    _cache_periodic_payload(
        session,
        (output[7], output[6], output[3], output[0],
         output[1], output[4], output[5], output[2]),
    )
    return output


def build_ui(session):
    import gradio as gr

    theme = gr.themes.Base(primary_hue="cyan", neutral_hue="slate")
    with gr.Blocks(title="IVSO 工业语音安全控制台", theme=theme, css=_CSS) as demo:
        gr.HTML(
            '<div class="ivso-hero" id="ivso-header"><div><div class="ivso-kicker">'
            'Industrial Voice Safety Operator</div><h1>工业语音安全控制台</h1>'
            '<p>语音识别 / 七级安全闸门 / OPC UA 可审计控制</p></div>'
            '<div class="ivso-live">LOCAL CONTROL STATION · P3</div></div>')

        with gr.Row(elem_classes="ivso-shell"):
            with gr.Column(scale=5, min_width=320):
                status_html = gr.HTML(format_status(session))
            with gr.Column(scale=2, min_width=150):
                reconnect_button = gr.Button("重新连接 Bridge", size="sm")
            with gr.Column(scale=4, min_width=280):
                write_html = gr.HTML(format_write_indicator(False))

        with gr.Row(equal_height=False):
            with gr.Column(scale=4, min_width=300):
                with gr.Group(elem_classes="ivso-card"):
                    gr.HTML('<div class="ivso-section-title">操作员输入<span>VOICE / TEXT</span></div>')
                    ptt_button = gr.Button(
                        "点击开始说话", variant="primary", elem_id="ivso-ptt")
                    gr.HTML('<div class="ivso-helper">检测到语音后开始录制；停顿 1.2 秒自动结束。'
                            '10 秒未检测到人声会安全退出。</div>')
                    text_input = gr.Textbox(
                        label="文本演示通道", placeholder="例如：把转速调到 85",
                        lines=2, elem_id="ivso-command")
                    submit_button = gr.Button("提交安全决策", variant="secondary")
                    with gr.Row():
                        confirm_button = gr.Button("确认执行", size="sm")
                        cancel_button = gr.Button("取消操作", size="sm")
                    pending_html = gr.HTML(format_pending(session.operator))
                    gr.Examples(
                        examples=[["启动电机"], ["把转速调到 60"],
                                  ["把转速调到 85"], ["现在转速多少"],
                                  ["不要启动"]],
                        inputs=text_input, label="演示指令",
                    )

            with gr.Column(scale=6, min_width=420):
                decision_html = gr.HTML(format_decision(None))
                feedback_html = gr.HTML(format_feedback(None))

            with gr.Column(scale=4, min_width=300):
                state_html = gr.HTML(format_state(getattr(session, "last_snapshot", None)))
                refresh_button = gr.Button("刷新设备状态", size="sm")
                gr.HTML(
                    '<div class="ivso-card"><div class="ivso-section-title">安全原则'
                    '<span>FAIL SAFE</span></div><div class="ivso-helper">'
                    '低置信度、否定表述、参数越界和状态不可信均保持零写入；'
                    '高风险动作必须明确确认，确认期间状态变化即作废。</div></div>')

        with gr.Row():
            with gr.Column():
                gr.HTML('<div class="ivso-section-title">决策审计轨迹<span>LAST 100 EVENTS</span></div>')
                history = gr.Dataframe(
                    value=format_history(session.operator.records if session.operator else [])[0],
                    headers=format_history([])[1], interactive=False, wrap=True,
                    max_height=330, elem_id="ivso-history", label=None,
                )
                selfcheck_html = gr.HTML(format_selfcheck(
                    session.operator.records if session.operator else []))

        business_outputs = [decision_html, feedback_html, write_html, pending_html,
                            history, selfcheck_html, status_html]
        action_outputs = business_outputs + [state_html]
        text_outputs = action_outputs + [text_input]
        concurrency = {"concurrency_id": "ivso-session", "concurrency_limit": 1}

        ptt_button.click(
            fn=lambda: _handle_ptt_with_state(session),
            outputs=action_outputs, show_progress="full", **concurrency)
        submit_button.click(
            fn=lambda value: _handle_text_with_state(session, value), inputs=text_input,
            outputs=text_outputs, show_progress="minimal", **concurrency)
        text_input.submit(
            fn=lambda value: _handle_text_with_state(session, value), inputs=text_input,
            outputs=text_outputs, show_progress="minimal", **concurrency)
        confirm_button.click(
            fn=lambda: _dispatch_with_state(session, "确认"), outputs=action_outputs,
            show_progress="minimal", **concurrency)
        cancel_button.click(
            fn=lambda: _dispatch_with_state(session, "取消"), outputs=action_outputs,
            show_progress="minimal", **concurrency)
        refresh_button.click(
            fn=lambda: refresh_state(session), outputs=[state_html, status_html],
            show_progress="hidden", **concurrency)
        reconnect_button.click(
            fn=lambda: reconnect(session), outputs=business_outputs + [state_html],
            show_progress="minimal", **concurrency)

        timer = gr.Timer(value=2.0)
        timer.tick(
            fn=lambda: refresh_periodic(session),
            outputs=[state_html, status_html, pending_html, decision_html, feedback_html,
                     history, selfcheck_html, write_html],
            trigger_mode="always_last", show_progress="hidden", **concurrency)

        _cache_periodic_payload(
            session,
            (format_state(getattr(session, "last_snapshot", None)),
             format_status(session), format_pending(session.operator),
             format_decision(None), format_feedback(None),
             format_history(session.operator.records if session.operator else [])[0],
             format_selfcheck(session.operator.records if session.operator else []),
             format_write_indicator(False)),
        )

    return demo


def main():
    parser = argparse.ArgumentParser(description="工业语音安全操作员 Gradio 控制台")
    parser.add_argument("--config", default="industrial_asr/voice_operator/config.yaml")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="生成公网链接")
    parser.add_argument("--no-browser", action="store_true", help="不自动打开浏览器")
    args = parser.parse_args()

    global _SESSION
    print("=" * 66)
    print("  IVSO 工业语音安全控制台 (P3)")
    print("=" * 66)
    load_lexicon(args.config)
    init_asr(args.config)
    init_tts(background=True, config_path=args.config)

    _SESSION = WebSession(args.config, threshold=_read_threshold(args.config))
    _SESSION.start()
    if _SESSION.connected:
        print("已连接并取得控制租约:%s" % _SESSION.client.endpoint)
    else:
        print("未连接:%s (可在界面中重试)" % (_SESSION.error or "未知原因"))

    demo = build_ui(_SESSION)
    try:
        demo.launch(
            server_name=args.host, server_port=args.port, share=args.share,
            inbrowser=not args.no_browser, prevent_thread_lock=False,
        )
    finally:
        _SESSION.stop()
        shutdown_tts()
    return 0


if __name__ == "__main__":
    sys.exit(main())
