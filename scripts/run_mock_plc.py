#!/usr/bin/env python3
# Copyright 2026 Industrial-Voice-Guard Contributors
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0

"""Launch the built-in Mock PLC OPC UA Server with interactive fault injection CLI.

Usage:
    python scripts/run_mock_plc.py
    python scripts/run_mock_plc.py --endpoint opc.tcp://127.0.0.1:4840
"""

from __future__ import annotations

import argparse
import asyncio
import threading

from industrial_asr.voice_operator.mock_plc_server import MockPlcOpcUaServer, PlcStateMachine
from industrial_asr.voice_operator.protocol_schema import DEFAULT_ENDPOINT, DEFAULT_NAMESPACE_URI

HELP_TEXT = """
Interactive Mock PLC Fault-Injection Commands:
  status                 Show current PLC state, speed, interlocks, alarms, and lease
  estop on | off         Activate or release Emergency Stop interlock
  door open | close      Open or close safety door interlock
  curtain block | clear  Block or clear light curtain interlock
  jam on | off           Inject or clear reversible conveyor jam fault (Alarm 301)
  overload on | off      Inject or clear drive overload fault (Alarm 201)
  mode auto | manual     Switch PLC mode between Auto (0) and Manual (1)
  help                   Show this help message
  quit / exit            Stop server and exit
""".strip()


def _cli_loop(plc: PlcStateMachine, loop: asyncio.AbstractEventLoop, server: MockPlcOpcUaServer) -> None:
    print(HELP_TEXT)
    print(f"\n[Mock PLC] {plc.status_summary()}")
    while True:
        try:
            raw = input("mock-plc> ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            break
        if not raw:
            continue
        tokens = raw.split()
        cmd = tokens[0]
        arg = tokens[1] if len(tokens) > 1 else ""

        if cmd in ("quit", "exit"):
            break
        if cmd == "help":
            print(HELP_TEXT)
        elif cmd == "status":
            print(plc.status_summary())
        elif cmd == "estop" and arg in ("on", "off"):
            plc.inject_estop(arg == "on")
            print(plc.status_summary())
        elif cmd == "door" and arg in ("open", "close"):
            plc.inject_door(arg == "close")
            print(plc.status_summary())
        elif cmd == "curtain" and arg in ("block", "clear"):
            plc.inject_light_curtain(arg == "clear")
            print(plc.status_summary())
        elif cmd == "jam" and arg in ("on", "off"):
            plc.inject_jam(arg == "on")
            print(plc.status_summary())
        elif cmd == "overload" and arg in ("on", "off"):
            plc.inject_overload(arg == "on")
            print(plc.status_summary())
        elif cmd == "mode" and arg in ("auto", "manual"):
            plc.set_mode(0 if arg == "auto" else 1)
            print(plc.status_summary())
        else:
            print("Unknown command. Type 'help' for usage.")

    loop.call_soon_threadsafe(server.request_stop)


async def _run(args: argparse.Namespace) -> None:
    plc = PlcStateMachine()
    server = MockPlcOpcUaServer(
        endpoint=args.endpoint,
        namespace_uri=args.namespace_uri,
        plc=plc,
    )
    print(f"[Mock PLC] Starting OPC UA Server at {args.endpoint} (ns={args.namespace_uri})")
    if not args.no_cli:
        loop = asyncio.get_running_loop()
        cli_thread = threading.Thread(target=_cli_loop, args=(plc, loop, server), daemon=True)
        cli_thread.start()
    await server.serve()
    print("[Mock PLC] Server stopped cleanly.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Industrial-Voice-Guard Mock PLC OPC UA Server")
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT, help="OPC UA server endpoint URL")
    parser.add_argument("--namespace-uri", default=DEFAULT_NAMESPACE_URI, help="OPC UA namespace URI")
    parser.add_argument("--no-cli", action="store_true", help="Run headless without interactive CLI")
    args = parser.parse_args()
    try:
        asyncio.run(_run(args))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
