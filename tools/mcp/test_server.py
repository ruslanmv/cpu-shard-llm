"""Protocol and safety tests for the cpu-shard-llm MCP server (no network)."""

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

from tools.mcp import server

ROOT = Path(__file__).resolve().parents[2]


class McpServerTest(unittest.TestCase):
    def call(self, name, arguments=None, http_mode=False):
        reply = server.handle({"jsonrpc": "2.0", "id": 7, "method": "tools/call",
                               "params": {"name": name, "arguments": arguments or {}}}, http_mode)
        return reply["result"]

    def test_initialize_echoes_protocol_and_lists_tools(self):
        reply = server.handle({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                               "params": {"protocolVersion": "2025-03-26"}})
        self.assertEqual(reply["result"]["protocolVersion"], "2025-03-26")
        tools = server.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})["result"]["tools"]
        names = {t["name"] for t in tools}
        self.assertTrue({"report", "quality_check", "configure", "pause"} <= names)
        for tool in tools:
            self.assertEqual(tool["inputSchema"]["type"], "object")

    def test_notification_gets_no_reply_and_unknown_method_errors(self):
        self.assertIsNone(server.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}))
        self.assertEqual(server.handle({"jsonrpc": "2.0", "id": 3, "method": "nope"})["error"]["code"], -32601)

    def test_changes_are_dry_runs_without_apply(self):
        with mock.patch.object(server, "run", return_value="plan") as run:
            result = self.call("pause", {"owner": "someone"})
        self.assertFalse(result["isError"])
        self.assertNotIn("--apply", run.call_args.args[0])

    def test_http_mode_refuses_apply_unless_allowed(self):
        with mock.patch.dict(os.environ, {"MCP_ALLOW_APPLY": ""}), mock.patch.object(server, "run") as run:
            result = self.call("pause", {"owner": "someone", "apply": True}, http_mode=True)
        self.assertTrue(result["isError"])
        run.assert_not_called()

    def test_read_result_stays_inside_results(self):
        result = self.call("read_result", {"file": "../../CLAUDE.md"})
        self.assertTrue(result["isError"])

    def test_stdio_round_trip(self):
        lines = [{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
                 {"jsonrpc": "2.0", "method": "notifications/initialized"},
                 {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "list_results", "arguments": {}}}]
        out = subprocess.run([sys.executable, "tools/mcp/server.py"], cwd=ROOT, text=True, capture_output=True,
                             input="\n".join(json.dumps(m) for m in lines) + "\n", timeout=60).stdout.splitlines()
        self.assertEqual([json.loads(l)["id"] for l in out], [1, 2])


if __name__ == "__main__":
    unittest.main()
