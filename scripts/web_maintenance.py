"""Streamlit sign-in and ticket review using the authenticated API."""

import os

import httpx
import streamlit as st


def request(method: str, path: str, **kwargs):
    url = os.getenv("MAINTIDOC_API_URL", "http://127.0.0.1:8000")
    token = st.session_state.get("maintidoc_token", "")
    with httpx.Client(base_url=url, timeout=660, trust_env=False) as client:
        response = client.request(method, path, headers={"Authorization": f"Bearer {token}"}, **kwargs)
    response.raise_for_status()
    return response.json()


def sign_in() -> dict | None:
    if st.session_state.get("maintidoc_token"):
        try:
            identity = request("GET", "/me")
            if st.button("Se déconnecter", width="stretch"):
                st.session_state.clear()
                st.rerun()
            return identity
        except httpx.HTTPStatusError as error:
            if error.response.status_code != 401:
                st.warning("La connexion est momentanément indisponible.")
                return None
            st.session_state.clear()
        except httpx.RequestError:
            st.warning("Le service de connexion est indisponible.")
            return None
    with st.form("maintidoc_sign_in", clear_on_submit=True):
        token = st.text_input("Clé d’accès", type="password")
        if st.form_submit_button("Se connecter", width="stretch"):
            st.session_state["maintidoc_token"] = token.strip()
            st.rerun()
    return None


def show_maintenance(identity: dict):
    if not identity["equipment"]:
        return
    with st.expander("Interventions et tickets"):
        equipment = st.selectbox("Équipement", identity["equipment"])
        try:
            if st.button("Consulter l’historique", width="stretch"):
                result = request("GET", f"/equipment/{equipment}/history")
                st.session_state["maintenance_history"] = (equipment, result["interventions"])
            history = st.session_state.get("maintenance_history")
            if history and history[0] == equipment:
                for item in history[1]:
                    st.text(f"{item['date']} · {item['reference']}\n{item['summary']}")
            if st.button("Voir les tickets ouverts", width="stretch"):
                result = request("GET", f"/equipment/{equipment}/tickets")
                st.session_state["maintenance_open"] = (equipment, result["tickets"])
            tickets = st.session_state.get("maintenance_open")
            if tickets and tickets[0] == equipment:
                if not tickets[1]:
                    st.caption("Aucun ticket ouvert.")
                for ticket in tickets[1]:
                    st.text(f"{ticket['title']}\n{ticket['id']}")
            with st.form("draft_ticket"):
                title = st.text_input("Objet", max_chars=120)
                description = st.text_area("Description", max_chars=1800)
                if st.form_submit_button("Préparer le brouillon", width="stretch"):
                    st.session_state["maintenance_draft"] = request("POST", "/tickets", json={
                        "equipment_id": equipment, "title": title, "description": description,
                    })
            draft = st.session_state.get("maintenance_draft")
            if draft:
                st.text(f"{draft['equipment_id']} · {draft['title']}\n\n{draft['description']}")
                st.caption(f"Référence {draft['id']}")
                if draft["status"] == "pending":
                    approved = identity["can_approve"] and st.button("Approuver et créer", type="primary")
                    cancelled = st.button("Annuler le brouillon")
                    if approved or cancelled:
                        decision = "approve" if approved else "cancel"
                        st.session_state["maintenance_draft"] = request("POST", f"/tickets/{draft['id']}/{decision}")
                        st.session_state.pop("maintenance_open", None)
                        st.rerun()
                else:
                    st.success("Ticket créé." if draft["status"] == "created" else "Brouillon annulé.")
        except httpx.HTTPStatusError as error:
            if error.response.status_code == 422:
                st.warning("Renseignez l’objet et la description du ticket.")
            else:
                st.warning("L’opération a été refusée ou le service est indisponible.")
        except httpx.RequestError:
            st.warning("Le service de maintenance est indisponible.")
