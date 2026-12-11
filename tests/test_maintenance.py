import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from scripts.maintenance import (
    AccessDenied, Draft, Operator, TicketConflict, create_ticket, issue_approval, open_tickets, prepare,
)
from scripts.maintenance_flow import begin_ticket, call_maintenance, decide_ticket


class MaintenanceTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temp = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, {
            "MAINTIDOC_TICKET_DB": str(Path(temp) / "tickets.sqlite3"),
            "MAINTIDOC_APPROVAL_SECRET": "a" * 40,
        }))
        self.operator = Operator(id="lea", equipment=["MX-10"], can_approve=True)
        self.reader = Operator(id="sam", equipment=["MX-10"])
        self.draft = Draft(equipment_id="MX-10", title="Contrôle du panneau", description="Vérifier le voyant.")

    async def test_real_mcp_reads_and_human_approval_is_idempotent(self):
        history = await call_maintenance(self.operator, "get_equipment_history", equipment_id="MX-10")
        self.assertEqual(history["interventions"][-1]["reference"], "INT-127")
        request = await begin_ticket(self.operator, self.draft)
        self.assertEqual(request["status"], "pending")
        current = await call_maintenance(self.operator, "get_open_tickets", equipment_id="MX-10")
        self.assertEqual(current["tickets"], [])
        with self.assertRaises(AccessDenied):
            await decide_ticket(self.reader, request["id"], "approve")
        approved = await decide_ticket(self.operator, request["id"], "approve")
        repeated = await decide_ticket(self.operator, request["id"], "approve")
        self.assertEqual(approved, repeated)
        self.assertEqual(approved["status"], "created")
        self.assertEqual(len(open_tickets(self.operator, "MX-10")), 1)

    async def test_permissions_are_checked_inside_mcp(self):
        with self.assertRaisesRegex(RuntimeError, "refusé"):
            await call_maintenance(self.operator, "get_equipment_history", equipment_id="CP-20")

    async def test_cancel_prevents_creation(self):
        request = await begin_ticket(self.reader, self.draft)
        with self.assertRaises(AccessDenied):
            await decide_ticket(self.reader, request["id"], "approve")
        result = await decide_ticket(self.reader, request["id"], "cancel")
        self.assertEqual(result["status"], "cancelled")
        request = await begin_ticket(self.operator, self.draft)
        await decide_ticket(self.operator, request["id"], "cancel")
        with self.assertRaises(TicketConflict):
            await decide_ticket(self.operator, request["id"], "approve")

    def test_signature_binds_exact_content_and_identity(self):
        request = prepare(self.operator, self.draft)
        token = issue_approval(self.operator, request["id"], self.draft)
        changed = self.draft.model_copy(update={"title": "Autre objet"})
        with self.assertRaises(AccessDenied):
            create_ticket(self.operator, changed, token)
        other = self.operator.model_copy(update={"id": "other"})
        with self.assertRaises(AccessDenied):
            create_ticket(other, self.draft, token)
        self.assertEqual(open_tickets(self.operator, "MX-10"), [])

    def test_concurrent_retries_create_one_ticket(self):
        request = prepare(self.operator, self.draft)
        token = issue_approval(self.operator, request["id"], self.draft)
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(
                lambda _: create_ticket(self.operator, self.draft, token), range(8),
            ))
        self.assertEqual({result["id"] for result in results}, {request["id"]})
        self.assertTrue(all(result["status"] == "created" for result in results))
        self.assertEqual(len(open_tickets(self.operator, "MX-10")), 1)

    def test_expired_approval_is_rejected(self):
        request = prepare(self.operator, self.draft)
        with patch("scripts.maintenance.time.time", return_value=1):
            token = issue_approval(self.operator, request["id"], self.draft)
        with self.assertRaises(AccessDenied):
            create_ticket(self.operator, self.draft, token)
