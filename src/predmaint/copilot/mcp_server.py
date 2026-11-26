"""
The fleet tools as a Model Context Protocol server, so any MCP client (Claude Desktop, Claude Code, an IDE agent)
can ask the live platform the same questions the built-in copilot can. Read-only: nothing here changes the fleet,
the models or the data.

    uv run predmaint mcp                                   stdio, for desktop clients
    uv run predmaint mcp --transport streamable-http       HTTP on port 8020
"""

from mcp.server import MCPServer

from predmaint.copilot.tools import FleetTools, registry
from predmaint.models.costs import COST
from predmaint.serving.decisions import ACTIONS, WINDOWS

INSTRUCTIONS = (
    "Live predictive maintenance for a fleet of SCANIA trucks (Component X). Start with fleet_overview, drill into "
    "a truck with truck_status, use explain_decision for why a truck got its recommendation and plan_workshop for "
    "capacity questions. All figures come from the running platform; time is in SCANIA's anonymised time steps."
)


def build(tools: FleetTools | None = None) -> MCPServer:
    server = MCPServer(name="predmaint-fleet", instructions=INSTRUCTIONS, version="2.0.0")
    for name, fn in registry(tools or FleetTools()).items():
        server.add_tool(fn, name=name)

    @server.resource("predmaint://cost-matrix", name="cost-matrix", mime_type="text/markdown")
    def cost_matrix() -> str:
        """SCANIA's cost of each decision: rows are the true window, columns the decision."""
        header = "| true window \\ decision | " + " | ".join(ACTIONS) + " |"
        rows = [f"| {WINDOWS[i]} | " + " | ".join(f"{c:.0f}" for c in COST[i]) + " |" for i in range(len(WINDOWS))]
        return "\n".join([header, "|" + " --- |" * (len(ACTIONS) + 1), *rows])

    return server


def run(transport: str = "stdio", port: int = 8020) -> None:
    server = build()
    if transport == "stdio":
        server.run("stdio")
    else:
        server.run("streamable-http", port=port)
