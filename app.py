"""Streamlit client: upload a PDF, index it, and ask the scoped LangChain agent."""

import logging
import os
import base64
import threading
from html import escape
from pathlib import Path

import pymupdf
import streamlit as st
from PIL import Image

from scripts.agent import answer_with_agent
from scripts.ingest_pdf import ingest_pdf
from scripts.library import list_documents, local_asset, source_pdf
from scripts.photo import MAX_PHOTO_MB, InvalidPhoto, prepare_photo
from scripts.photo_rag import PHOTO_QUESTION, answer_about_photo
from scripts.web_maintenance import request, show_maintenance, sign_in


st.set_page_config(page_title="MaintiDoc", layout="wide")
st.html(Path(__file__).with_name("ui") / "atelier.css")

SOURCE_LABELS = {
    "pdf_text": "Extrait du PDF",
    "visual_description": "Description automatique",
    "visual_reference": "Visuel retrouvé",
}


def suggested_questions(document_name):
    if document_name == "maintenance_demo.pdf":
        return (
            "Que signifie le voyant STATUS orange du MX-10 ?",
            "Quels libellés sont visibles sur le panneau de commande ?",
            "Montre l’image du panneau de commande MX-10.",
        )
    if "attention is all you need" in document_name.lower():
        return (
            "Comment fonctionne l’attention multi-tête ?",
            "Quels libellés sont visibles dans le schéma du Transformer ?",
            "Montre le schéma de l’architecture du Transformer.",
        )
    return (
        "Quels sont les points essentiels de ce document ?",
        "Quels tableaux sont présentés et à quelles pages ?",
        "Montre un schéma important de ce document.",
    )


def queue_question(question):
    st.session_state["suggested_question"] = question


def show_workspace(document_name, secure_web=False):
    if document_name:
        label = "Document consulté"
        title = escape(document_name)
        intro = "Posez une question pour retrouver les passages et les pages qui y répondent."
    else:
        label = "Bibliothèque"
        title = "Consulter un document"
        intro = ("Aucun PDF n’est associé à ce compte." if secure_web
                 else "Ajoutez un PDF dans la barre latérale pour commencer.")
    st.html(f"""
        <section class="md-workspace">
            <div class="md-file-label">{label}</div>
            <h1>{title}</h1>
            <p>{intro}</p>
        </section>
    """)


@st.cache_resource
def workload_lock():
    # Avoid competing VLM/LLM jobs on a small local GPU.
    return threading.Lock()


def display_image(path):
    with Image.open(path) as image:
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, "white")
        st.image(Image.alpha_composite(background, rgba).convert("RGB"), width="stretch")


def display_response(message, message_index, document_name):
    st.markdown(message["content"])
    if message.get("uncertainty"):
        st.caption(message["uncertainty"])
    sources = message.get("sources", [])
    if any(s["source_type"] == "visual_description" for s in sources):
        st.caption("Cette réponse utilise une description automatique d'image, qui peut contenir des erreurs.")
    if sources:
        show_visual = all(source["source_type"] == "visual_reference" for source in sources)
        with st.expander(f"Sources · {len(sources)}", expanded=show_visual):
            for index, source in enumerate(sources):
                source_type = SOURCE_LABELS.get(source["source_type"], "Source")
                st.html(f"""
                    <div class="md-source">
                        <span class="md-source-id">{escape(source['id'])}</span>
                        <div><strong>{escape(document_name)}</strong>
                        <span>Page {escape(str(source['page']))} · {escape(source_type)}</span></div>
                    </div>
                """)
                if source["source_type"] != "visual_reference":
                    st.text(source["text"])
                if source.get("image_path"):
                    try:
                        display_image(local_asset(source["image_path"]))
                    except (ValueError, OSError):
                        logging.warning("Source image unavailable", exc_info=True)
                        st.warning("Le visuel n’est pas disponible. Consultez la page du PDF.")
                pdf_path = source_pdf(source["document"])
                if pdf_path and st.toggle(
                    "Afficher la page originale", key=f"page_{message_index}_{index}",
                ):
                    with pymupdf.open(pdf_path) as pdf:
                        page_number = int(source["page"]) - 1
                        if 0 <= page_number < len(pdf):
                            st.image(pdf[page_number].get_pixmap(dpi=110, alpha=False).tobytes("png"), width="stretch")
                if index + 1 < len(sources):
                    st.divider()


st.session_state.setdefault("messages", [])
with st.sidebar:
    st.html('<div class="md-brand">MaintiDoc</div>')
    secure_web = os.getenv("MAINTIDOC_SECURE_WEB") == "1"
    if secure_web:
        identity = sign_in()
        if identity is None:
            st.title("Connexion à MaintiDoc")
            st.stop()
        show_maintenance(identity)
    try:
        documents = list_documents()
        if secure_web:
            allowed = {doc["id"] for doc in request("GET", "/documents")}
            documents = [doc for doc in documents if doc["document"] in allowed]
    except Exception:
        logging.exception("Document library unavailable")
        documents = []
        st.warning("Les documents sont momentanément indisponibles.")

    names = [d["document"] for d in documents]
    display_names = {d["document"]: d["display_name"] for d in documents}
    selected = st.session_state.get("selected_document")
    library = st.container()

    # Handle uploads before constructing the selection widget, which owns its key.
    if not secure_web:
        with st.expander("Ajouter un PDF", expanded=not names):
            upload = st.file_uploader("Fichier PDF", type=["pdf"], label_visibility="collapsed")
            st.caption("Le PDF doit contenir du texte sélectionnable.")
            if st.button("Préparer le PDF", disabled=upload is None, type="primary", width="stretch"):
                try:
                    with st.spinner("Préparation du PDF… Cela peut prendre quelques minutes."), workload_lock():
                        report = ingest_pdf(upload.getvalue(), upload.name)
                    st.session_state["selected_document"] = report["document"]
                    st.session_state["messages"] = []
                    st.rerun()
                except Exception:
                    logging.exception("PDF ingestion failed")
                    st.error("Le PDF n’a pas pu être préparé. Vérifiez le fichier, puis réessayez.")

    with library:
        if names:
            if selected not in names:
                st.session_state["selected_document"] = names[0]
            selected = st.selectbox(
                "Document à consulter", names,
                format_func=lambda name: display_names[name], key="selected_document",
            )
            pdf_path = source_pdf(selected)
            if pdf_path:
                st.download_button("Télécharger le PDF", pdf_path.read_bytes(),
                                   file_name=display_names[selected], mime="application/pdf", width="stretch")
        else:
            selected = None

    if selected and st.button("Nouvelle conversation", width="stretch"):
        st.session_state["messages"] = []
        st.rerun()

if st.session_state.get("conversation_document") != selected:
    st.session_state["messages"] = []
    st.session_state["conversation_document"] = selected

document_name = display_names.get(selected, "")
show_workspace(document_name, secure_web)

suggestion = st.session_state.pop("suggested_question", None)
if selected and not st.session_state["messages"] and not suggestion:
    with st.container(key="md_starters"):
        st.markdown("### Premières questions")
        for index, prompt in enumerate(suggested_questions(document_name)):
            st.button(prompt, key=f"starter_{index}", width="stretch", type="tertiary",
                      icon=":material/arrow_outward:", on_click=queue_question, args=(prompt,))

for index, message in enumerate(st.session_state["messages"]):
    avatar = ":material/person:" if message["role"] == "user" else ":material/menu_book:"
    with st.chat_message(message["role"], avatar=avatar):
        if message["role"] == "assistant":
            display_response(message, index, document_name)
        else:
            if message.get("photo"):
                st.image(message["photo"], width=320)
            st.write(message["content"])

submission = st.chat_input(
    "Posez une question ou joignez une photo…", disabled=selected is None,
    accept_file=True, file_type=["jpg", "jpeg", "png", "webp"],
    max_upload_size=MAX_PHOTO_MB, max_chars=3000,
)
if selected and (submission or suggestion):
    photo = None
    question = submission.text.strip() if submission else suggestion
    if submission and submission.files:
        try:
            photo = prepare_photo(submission.files[0].getvalue())
        except InvalidPhoto as error:
            st.error(str(error))
            st.stop()
        question = question or PHOTO_QUESTION
    if not question:
        st.stop()

    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state["messages"]]
    turn = {"role": "user", "content": question}
    if photo:
        turn["photo"] = photo
    st.session_state["messages"].append(turn)
    with st.chat_message("user", avatar=":material/person:"):
        if photo:
            st.image(photo, width=320)
        st.write(question)
    with st.chat_message("assistant", avatar=":material/menu_book:"):
        try:
            with st.spinner("Recherche dans le document…"), workload_lock():
                if secure_web:
                    response = request("POST", "/ask", json={
                        "document": selected, "question": question,
                        "photo_base64": base64.b64encode(photo).decode("ascii") if photo else None,
                    })
                elif photo:
                    response = answer_about_photo(question, photo, document=selected)
                else:
                    response = answer_with_agent(question, document=selected, history=history)
            message = {"role": "assistant", "content": response["answer"],
                       "sources": response["sources"], "uncertainty": response.get("uncertainty")}
            st.session_state["messages"].append(message)
            display_response(message, len(st.session_state["messages"]) - 1, document_name)
        except Exception:
            logging.exception("Agent request failed")
            st.error("La recherche n’a pas abouti. Réessayez dans un instant.")
