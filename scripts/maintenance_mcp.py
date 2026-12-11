"""Local MCP server. The parent process supplies the authenticated operator."""

import os
from typing import Any

from mcp.server.fastmcp import FastMCP

from scripts import maintenance


server = FastMCP("MaintiDoc maintenance")


def operator() -> maintenance.Operator:
    return maintenance.Operator.model_validate_json(os.environ["MAINTIDOC_MCP_OPERATOR"])


@server.tool()
def get_equipment_history(equipment_id: str) -> dict[str, Any]:
    operator().require(equipment_id)
    return {"equipment_id": equipment_id, "interventions": maintenance.HISTORY[equipment_id]}


@server.tool()
def get_open_tickets(equipment_id: str) -> dict[str, Any]:
    return {"equipment_id": equipment_id, "tickets": maintenance.open_tickets(operator(), equipment_id)}


@server.tool()
def create_ticket(equipment_id: str, title: str, description: str, approval_token: str) -> dict[str, Any]:
    draft = maintenance.Draft(equipment_id=equipment_id, title=title, description=description)
    return maintenance.create_ticket(operator(), draft, approval_token)


if __name__ == "__main__":
    server.run(transport="stdio")
