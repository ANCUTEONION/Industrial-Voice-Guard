# Copyright 2026 Industrial-Voice-Guard Contributors
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0

"""Generic OPC UA safety client with control lease management and write auditing.

Key safety invariants enforced at the transport layer:
1. Dynamic namespace index resolution by URI (never hardcoded).
2. Strict three-phase write ordering: envelope -> parameters -> trigger bit last.
3. Monotonic RequestId synchronization across client restarts.
4. Independent background lease heartbeat thread isolated from ASR inference.
5. Complete write audit ledger distinguishing management writes from command writes.
"""

from __future__ import annotations

import datetime
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .protocol_schema import (
    COMMAND_REGISTRY,
    DEFAULT_ENDPOINT,
    DEFAULT_NAMESPACE_URI,
    HEARTBEAT_INTERVAL_S,
    RESULT_TIMEOUT_S,
    WRITABLE_NODE_TYPE_TAGS,
    coerce_scalar,
    resolve_variant_type,
)
from .safety_models import (
    AlarmList,
    Capabilities,
    CommandResult,
    CommandTimeoutError,
    CommandValidationError,
    ControlLeaseError,
    DeviceNotReadyError,
    OperatorProtocolError,
    SafetyRuleEngine,
    StatusSnapshot,
)


class IndustrialOpcUaClient:
    """Thread-safe OPC UA client for safety-gated industrial voice control."""

    def __init__(
        self,
        endpoint: str = DEFAULT_ENDPOINT,
        namespace_uri: str = DEFAULT_NAMESPACE_URI,
        connect_timeout: float = 5.0,
        result_timeout: float = RESULT_TIMEOUT_S,
        request_id_base: int = 1000,
        verbose: bool = True,
    ) -> None:
        self.endpoint = endpoint
        self.namespace_uri = namespace_uri
        self.connect_timeout = connect_timeout
        self.result_timeout = result_timeout
        self.verbose = verbose

        self._client: Any = None
        self._ns_index: Optional[int] = None
        self._node_cache: Dict[str, Any] = {}
        self._io_lock = threading.RLock()

        self._request_id: int = request_id_base
        self._heartbeat_seq: int = 0
        self._heartbeat_thread: Optional[threading.Thread] = None
        self._heartbeat_stop = threading.Event()

        self._capabilities: Optional[Capabilities] = None
        self.write_log: List[Dict[str, Any]] = []
        self.on_write: Optional[Callable[[str, Any], None]] = None

    @classmethod
    def from_config(cls, path: str = "config.yaml", **overrides: Any) -> "IndustrialOpcUaClient":
        """Instantiate the client from an external YAML configuration file."""
        import yaml

        with open(path, "r", encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh) or {}
        opcua_cfg = cfg.get("opcua", {})
        params: Dict[str, Any] = {
            "endpoint": opcua_cfg.get("endpoint", DEFAULT_ENDPOINT),
            "namespace_uri": opcua_cfg.get("namespace_uri", DEFAULT_NAMESPACE_URI),
            "connect_timeout": float(opcua_cfg.get("connect_timeout_s", 5.0)),
            "result_timeout": float(opcua_cfg.get("result_timeout_s", RESULT_TIMEOUT_S)),
        }
        params.update(overrides)
        return cls(**params)

    def __enter__(self) -> "IndustrialOpcUaClient":
        self.connect()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.disconnect()

    def _emit(self, message: str) -> None:
        if self.verbose:
            print(message)

    # ------------------------------------------------------------------
    # Connection lifecycle
    # ------------------------------------------------------------------

    def connect(self) -> None:
        """Connect to the OPC UA server, resolve namespace, verify version, and sync state."""
        from asyncua.sync import Client

        client = Client(url=self.endpoint, timeout=self.connect_timeout)
        client.connect()
        self._client = client

        try:
            namespaces = client.get_namespace_array()
            if self.namespace_uri not in namespaces:
                raise DeviceNotReadyError(
                    f"OPC UA namespace '{self.namespace_uri}' was not found on {self.endpoint}. "
                    f"Available namespaces: {namespaces}"
                )
            self._ns_index = namespaces.index(self.namespace_uri)

            iface_ver = self.read("IVSO/Status/InterfaceVersion")
            major = str(iface_ver).split(".")[0] if iface_ver else ""
            if major != "1":
                raise DeviceNotReadyError(
                    f"Unsupported OPC UA interface major version: {iface_ver!r} (expected 1.x)."
                )
        except Exception:
            self._safe_close_transport()
            raise

        # Continue monotonic RequestId from server state to avoid duplicate collisions
        try:
            server_last_id = int(self.read("IVSO/Result/LastRequestId") or 0)
            if server_last_id > self._request_id:
                self._request_id = server_last_id
                self._emit(
                    f"[OPC UA] Synchronized RequestId to {server_last_id}; "
                    f"next command will use {server_last_id + 1}"
                )
        except Exception as err:
            self._emit(f"[OPC UA] RequestId synchronization skipped: {err}")

        self._capabilities = self.read_capabilities()
        self._emit(
            f"[OPC UA] Connected to {self.endpoint} "
            f"(ns={self._ns_index}, InterfaceVersion={iface_ver})"
        )

    def _safe_close_transport(self) -> None:
        if self._client is not None:
            try:
                self._client.disconnect()
            except Exception:
                pass
            self._client = None
        self._ns_index = None
        self._node_cache.clear()

    def disconnect(self) -> None:
        """Stop background heartbeat, release active lease, and disconnect cleanly."""
        self.stop_heartbeat()
        if self._client is not None:
            try:
                if self.has_control():
                    self.release_control()
            except Exception:
                pass
            self._safe_close_transport()

    @property
    def connected(self) -> bool:
        return self._client is not None

    @property
    def namespace_index(self) -> Optional[int]:
        return self._ns_index

    # ------------------------------------------------------------------
    # Low-level typed node I/O
    # ------------------------------------------------------------------

    def _resolve_node(self, node_path: str) -> Any:
        if self._client is None or self._ns_index is None:
            raise OperatorProtocolError("OPC UA client is not connected; call connect() first.")
        node = self._node_cache.get(node_path)
        if node is None:
            from asyncua import ua

            node = self._client.get_node(
                ua.NodeId(node_path, self._ns_index, ua.NodeIdType.String)
            )
            self._node_cache[node_path] = node
        return node

    def read(self, node_path: str) -> Any:
        """Read a single OPC UA node value."""
        with self._io_lock:
            return self._resolve_node(node_path).read_value()

    def read_many(self, node_paths: Sequence[str]) -> Dict[str, Any]:
        """Batch-read multiple nodes; gracefully degrade missing nodes to ``None``."""
        with self._io_lock:
            nodes = [self._resolve_node(p) for p in node_paths]
            try:
                raw_values = list(self._client.read_values(nodes))
            except Exception:
                raw_values = []
                for node in nodes:
                    try:
                        raw_values.append(node.read_value())
                    except Exception:
                        raw_values.append(None)
            return dict(zip(node_paths, raw_values))

    def write(self, node_path: str, value: Any) -> None:
        """Write a strictly typed scalar value and record it in the audit ledger."""
        tag = WRITABLE_NODE_TYPE_TAGS.get(node_path)
        if tag is None:
            raise CommandValidationError(
                f"Node '{node_path}' is not in the writable allowlist."
            )
        coerced = coerce_scalar(value, tag)
        vtype = resolve_variant_type(tag)
        from asyncua import ua

        # Write value-only DataValue (omitting StatusCode/timestamps for strict PLC compatibility)
        data_value = ua.DataValue(Value=ua.Variant(coerced, vtype), StatusCode=None)
        with self._io_lock:
            self._resolve_node(node_path).write_attribute(ua.AttributeIds.Value, data_value)

        entry = {
            "at": datetime.datetime.now().isoformat(),
            "node": node_path,
            "value": coerced.isoformat() if isinstance(coerced, datetime.datetime) else coerced,
        }
        self.write_log.append(entry)
        if self.on_write is not None:
            self.on_write(node_path, coerced)

    # ------------------------------------------------------------------
    # Control lease & background heartbeat
    # ------------------------------------------------------------------

    def acquire_control(self, timeout: float = 5.0, start_heartbeat: bool = True) -> bool:
        """Acquire exclusive voice control lease via a clean rising edge."""
        if not self.has_control():
            self.write("IVSO/Session/AcquireControl", False)
            time.sleep(0.25)
        self.write("IVSO/Session/AcquireControl", True)

        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.read("IVSO/Session/HasControl") is True:
                if start_heartbeat:
                    self.start_heartbeat()
                self._emit("[OPC UA] Control lease acquired.")
                return True
            time.sleep(0.1)

        raise ControlLeaseError(
            "Timed out acquiring OPC UA control lease. Another client may hold the lease; "
            "retry after the watchdog lease expires."
        )

    def release_control(self) -> None:
        """Stop heartbeat and release the active control lease."""
        self.stop_heartbeat()
        try:
            self.write("IVSO/Session/ReleaseControl", True)
            self._emit("[OPC UA] Control lease released.")
        except Exception:
            pass

    def has_control(self) -> bool:
        try:
            return self.read("IVSO/Session/HasControl") is True
        except Exception:
            return False

    def lease_remaining_ms(self) -> Optional[int]:
        try:
            return self.read("IVSO/Session/LeaseRemainingMs")
        except Exception:
            return None

    def start_heartbeat(self) -> None:
        """Launch a daemon worker that periodically increments ClientHeartbeat."""
        if self._heartbeat_thread is not None and self._heartbeat_thread.is_alive():
            return
        self._heartbeat_stop.clear()
        self._heartbeat_thread = threading.Thread(
            target=self._heartbeat_worker,
            name="ivg-opcua-heartbeat",
            daemon=True,
        )
        self._heartbeat_thread.start()

    def stop_heartbeat(self) -> None:
        self._heartbeat_stop.set()
        worker = self._heartbeat_thread
        if worker is not None and worker.is_alive():
            worker.join(timeout=HEARTBEAT_INTERVAL_S + 1.0)
        self._heartbeat_thread = None

    def _heartbeat_worker(self) -> None:
        while not self._heartbeat_stop.is_set():
            try:
                self._heartbeat_seq = (self._heartbeat_seq + 1) % 0xFFFFFFFF
                self.write("IVSO/Session/ClientHeartbeat", self._heartbeat_seq)
            except Exception as err:
                self._emit(f"[OPC UA] Heartbeat write warning: {err}")
            self._heartbeat_stop.wait(HEARTBEAT_INTERVAL_S)

    # ------------------------------------------------------------------
    # Telemetry & alarm queries
    # ------------------------------------------------------------------

    def snapshot(self) -> StatusSnapshot:
        """Perform a live uncached read of all equipment status and interlock nodes."""
        paths = [path for _attr, path in StatusSnapshot.FIELDS]
        return StatusSnapshot(self.read_many(paths))

    def read_capabilities(self) -> Capabilities:
        paths = [path for _attr, path in Capabilities.FIELDS]
        return Capabilities(self.read_many(paths))

    @property
    def capabilities(self) -> Capabilities:
        caps = getattr(self, "_capabilities", None)
        if caps is None:
            caps = self.read_capabilities()
            self._capabilities = caps
        return caps

    def read_alarms(self) -> AlarmList:
        return AlarmList(self.read_many(AlarmList.ALARM_NODES))

    def read_result(self, command: str = "") -> CommandResult:
        paths = [path for _attr, path in CommandResult.FIELDS]
        return CommandResult(self.read_many(paths), command=command)

    # ------------------------------------------------------------------
    # Safety policy delegation (compatible with headless unit tests)
    # ------------------------------------------------------------------

    def validate_params(
        self, command: str, params: Optional[Dict[str, Any]] = None
    ) -> Optional[str]:
        return SafetyRuleEngine.validate_parameters(
            command,
            params,
            capabilities_provider=lambda: self.capabilities,
            snapshot_provider=self.snapshot,
        )

    def requires_confirmation(
        self,
        command: str,
        params: Optional[Dict[str, Any]] = None,
        snapshot: Optional[StatusSnapshot] = None,
    ) -> Tuple[bool, str]:
        return SafetyRuleEngine.assess_confirmation(
            command,
            params,
            confirm_speed_percent=self.capabilities.confirm_speed_percent,
            snapshot=snapshot,
            snapshot_provider=self.snapshot,
        )

    # ------------------------------------------------------------------
    # Atomic three-phase command dispatch
    # ------------------------------------------------------------------

    def next_request_id(self) -> int:
        self._request_id += 1
        return self._request_id

    def send_command(
        self,
        command: str,
        params: Optional[Dict[str, Any]] = None,
        safety_confirmed: bool = False,
        interaction_id: Optional[str] = None,
        confirmation_session_id: Optional[str] = None,
        require_healthy: bool = True,
        timeout: Optional[float] = None,
    ) -> CommandResult:
        """Validate preconditions, write command in 3 strict phases, and await receipt."""
        args = dict(params or {})
        spec = COMMAND_REGISTRY.get(command)
        if spec is None:
            available = ", ".join(sorted(COMMAND_REGISTRY))
            raise CommandValidationError(f"Unknown command '{command}'. Available: {available}")

        if not self.capabilities.supports(command):
            raise CommandValidationError(f"当前配置不支持 {command}（{spec.label_zh}）")

        validation_error = self.validate_params(command, args)
        if validation_error is not None:
            raise CommandValidationError(validation_error)

        if require_healthy:
            snap = self.snapshot()
            if not snap.data_trustworthy:
                reasons = "；".join(snap.blocking_reasons()[:3])
                raise DeviceNotReadyError(f"当前无法确认设备状态，拒绝下发指令：{reasons}")

        if not self.has_control():
            raise ControlLeaseError("没有控制租约，请先调用 acquire_control()")

        request_id = self.next_request_id()
        corr_id = (interaction_id or f"voice-{request_id}")[:64]

        # Phase 1: command envelope metadata
        self.write("IVSO/Commands/RequestId", request_id)
        self.write("IVSO/Commands/InteractionId", corr_id)
        self.write("IVSO/Commands/ClientCommandTime", datetime.datetime.utcnow())
        self.write("IVSO/Commands/SafetyConfirmed", bool(safety_confirmed))
        if confirmation_session_id:
            self.write("IVSO/Commands/ConfirmationSessionId", confirmation_session_id[:64])

        # Phase 2: command payload parameters
        for param_name, param_val in args.items():
            self.write(f"IVSO/Commands/{param_name}", param_val)

        # Phase 3: trigger node written individually and last
        self.write(f"IVSO/Commands/{command}", True)

        # Await correlated receipt matching request_id
        wait_limit = timeout if timeout is not None else self.result_timeout
        deadline = time.monotonic() + wait_limit
        while time.monotonic() < deadline:
            if self.read("IVSO/Result/LastRequestId") == request_id:
                return self.read_result(command=command)
            time.sleep(0.05)

        raise CommandTimeoutError(
            f"等待 RequestId={request_id} 的回执超时。结果未知，禁止自动重发，请核对设备实际状态。"
        )

    def wait_until(
        self,
        predicate: Callable[[StatusSnapshot], bool],
        timeout: float = 10.0,
        stable_for: float = 0.0,
        interval: float = 0.2,
    ) -> bool:
        """Poll snapshots until ``predicate`` holds continuously for ``stable_for`` seconds."""
        deadline = time.monotonic() + timeout
        stable_since: Optional[float] = None
        while time.monotonic() < deadline:
            snap = self.snapshot()
            if predicate(snap):
                if stable_for <= 0:
                    return True
                now = time.monotonic()
                if stable_since is None:
                    stable_since = now
                elif now - stable_since >= stable_for:
                    return True
            else:
                stable_since = None
            time.sleep(interval)
        return False

    # ------------------------------------------------------------------
    # Write audit ledger helpers
    # ------------------------------------------------------------------

    def reset_write_log(self) -> None:
        self.write_log = []

    @property
    def write_count(self) -> int:
        return len(self.write_log)

    @property
    def command_writes(self) -> List[Dict[str, Any]]:
        """Return only safety-sensitive writes under ``IVSO/Commands/*``."""
        return [entry for entry in self.write_log if entry["node"].startswith("IVSO/Commands/")]

    @property
    def command_write_count(self) -> int:
        return len(self.command_writes)


# Backward-compatible class alias
IvsoClient = IndustrialOpcUaClient
