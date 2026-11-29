"""
What happens when someone attaches an X-ray to a chat or asks a question in it.
The routes in app/chat/routes.py call these; app/chat/store.py saves the result.
"""
import base64
from io import BytesIO
from typing import Optional

from PIL import Image

from app.chat.store import ChatStore
from app.explain import _get_retriever, add_explanation, bundle_to_dict, explain_image
from app.llm.generator import get_generator
from app.llm.prompts import analysis_summary

# Uploads are re-encoded at most this big before saving, so a 10 MB phone
# photo doesn't bloat the chat database. The model still sees the original.
STORED_IMAGE_MAX_SIDE = 1024


def _stored_image(image_bytes: bytes) -> str:
    img = Image.open(BytesIO(image_bytes)).convert("RGB")
    img.thumbnail((STORED_IMAGE_MAX_SIDE, STORED_IMAGE_MAX_SIDE))
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def analyse_image(store: ChatStore, chat: dict, image_bytes: bytes, filename: str,
                  true_label: Optional[str] = None) -> list:
    """
    Run the pipeline on an image and save it as (user image, assistant analysis).
    Only the chat's current audience gets an explanation now; the others are
    written on first view by explain_for_audience().
    """
    chat_id = chat["id"]
    bundle = explain_image(image_bytes, filename=filename, audiences=[chat["audience"]])
    analysis = bundle_to_dict(bundle)
    if true_label:
        analysis["true_label"] = true_label
    user_payload = {"image": _stored_image(image_bytes), "filename": filename, "true_label": true_label}
    title = f"X-ray: {bundle.label} ({bundle.confidence:.0%})"
    return store.add_messages(chat_id, [("user", "image", user_payload),
                                        ("assistant", "analysis", analysis)], title_if_new=title)


def explain_for_audience(store: ChatStore, chat_id: str, message_id: int, audience: str) -> Optional[dict]:
    """Add the `audience` explanation to a saved analysis (no-op if it exists). None if no such analysis."""
    message = store.get_message(chat_id, message_id)
    if message is None or message["kind"] != "analysis":
        return None
    if audience not in message["payload"].get("explanations", {}):
        message["payload"] = add_explanation(message["payload"], audience)
        store.update_message_payload(chat_id, message_id, message["payload"])
    return message


def history_for_llm(messages: list, audience: str) -> list:
    """Stored messages -> plain chat turns. Images become a short note, analyses a summary."""
    turns = []
    for m in messages:
        if m["kind"] == "image":
            turns.append({"role": "user", "content": f"(I uploaded a chest X-ray: {m['payload']['filename']})"})
        elif m["kind"] == "analysis":
            turns.append({"role": "assistant", "content": analysis_summary(m["payload"], audience)})
        elif m["kind"] == "text":
            turns.append({"role": m["role"], "content": m["payload"]["text"]})
    return turns


def evidence_query(question: str, messages: list) -> str:
    """Retrieve on the question plus the latest prediction, so "what now?" still finds pneumonia sources."""
    latest = next((m["payload"]["label"] for m in reversed(messages) if m["kind"] == "analysis"), "")
    return f"{question} {latest} chest x-ray"


def ask(store: ChatStore, chat: dict, question: str) -> list:
    """Answer a follow-up question and save (user text, assistant text)."""
    snippets = _get_retriever().retrieve(evidence_query(question, chat["messages"]), k=3)
    generator = get_generator()
    try:
        text = generator.answer(chat["audience"], history_for_llm(chat["messages"], chat["audience"]),
                                question, snippets)
        writer = generator.name
    except Exception as exc:  # noqa: BLE001
        # Save an honest reply rather than failing the request; the user's
        # question is kept so they can see what didn't get answered.
        print(f"[chat] {generator.name} could not answer ({exc})")
        text = ("I couldn't get an answer from the language model just now "
                f"({'no LLM is configured' if isinstance(exc, NotImplementedError) else 'the request failed'}). "
                "Any analysis above still stands — please try asking again in a moment.")
        writer = "error"
        snippets = []

    citations = [{"index": i, "title": s.title, "source": s.source, "url": s.url}
                 for i, s in enumerate(snippets, start=1)]
    return store.add_messages(chat["id"], [
        ("user", "text", {"text": question}),
        ("assistant", "text", {"text": text, "citations": citations, "writer": writer}),
    ], title_if_new=question)
