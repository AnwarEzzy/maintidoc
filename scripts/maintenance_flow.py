"""MCP client and LangGraph workflow for a technician's explicit decision."""

import os
import sys
from datetime import timedelta
from typing import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from scripts.maintenance import (
    Draft, Operator, TicketConflict, cancel, get_request, issue_approval, prepare,
)


async def call_maintenance(operator: Operator, name: str, **arguments) -> dict:
    env = {"MAINTIDOC_MCP_OPERATOR": operator.model_dump_json(include=set(Operator.model_fields))}
    for key in ("MAINTIDOC_APPROVAL_SECRET", "MAINTIDOC_TICKET_DB"):
        if key in os.environ:
            env[key] = os.environ[key]
    params = StdioServerParameters(
        command=sys.executable, args=["-m", "scripts.maintenance_mcp"], env=env,
    )
    async with stdio_client(params) as (reader, writer):
        async with ClientSession(reader, writer, read_timeout_seconds=timedelta(seconds=15)) as session:
            await session.initialize()
            result = await session.call_tool(name, arguments)
    if result.isError or result.structuredContent is None:
        raise RuntimeError("Le service de maintenance a refusé l’opération.")
    return result.structuredContent


class TicketState(TypedDict):
    request: dict
    decision: str


def ticket_graph(operator: Operator):
    def wait_for_operator(state: TicketState):
        decision = interrupt(state["request"])
        if decision not in {"approve", "cancel"}:
            raise ValueError("Décision inconnue.")
        return {"decision": decision}

    async def create(state: TicketState):
        request = state["request"]
        draft = Draft.model_validate({key: request[key] for key in Draft.model_fields})
        approval = issue_approval(operator, request["id"], draft)
        result = await call_maintenance(
            operator, "create_ticket", **draft.model_dump(), approval_token=approval,
        )
        return {"request": result}

    def discard(state: TicketState):
        return {"request": cancel(operator, state["request"]["id"])}

    graph = StateGraph(TicketState)
    graph.add_node("wait_for_operator", wait_for_operator)
    graph.add_node("create", create)
    graph.add_node("discard", discard)
    graph.add_edge(START, "wait_for_operator")
    graph.add_conditional_edges(
        "wait_for_operator", lambda state: state["decision"], {"approve": "create", "cancel": "discard"},
    )
    graph.add_edge("create", END)
    graph.add_edge("discard", END)
    return graph.compile(checkpointer=InMemorySaver())


async def pause(operator: Operator, request: dict):
    # Reload the immutable draft from SQLite, including after a server restart.
    graph = ticket_graph(operator)
    config = {"configurable": {"thread_id": request["id"]}}
    state = await graph.ainvoke({"request": request}, config)
    if not state.get("__interrupt__"):
        raise RuntimeError("Le brouillon n’a pas atteint l’étape de validation.")
    return graph, config


async def begin_ticket(operator: Operator, draft: Draft) -> dict:
    request = prepare(operator, draft)
    await pause(operator, request)
    return request


async def decide_ticket(operator: Operator, request_id: str, decision: str) -> dict:
    if decision not in {"approve", "cancel"}:
        raise ValueError("Décision inconnue.")
    request = get_request(operator, request_id)
    if decision == "approve":
        operator.require(request["equipment_id"], approve=True)
    if request["status"] != "pending":
        expected = "created" if decision == "approve" else "cancelled"
        if request["status"] != expected:
            raise TicketConflict("Une autre décision a déjà été enregistrée.")
        return request
    graph, config = await pause(operator, request)
    result = await graph.ainvoke(Command(resume=decision), config)
    return result["request"]
