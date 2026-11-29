"""
/api/chats routes: list, create, open, rename, delete chats; attach an X-ray;
ask a follow-up question. All plain `def` so slow model/LLM work runs in a
worker thread instead of blocking the server.
"""
from typing import Optional

from fastapi import APIRouter, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app.chat import service
from app.chat.store import ChatStore
from app.explain import AUDIENCES

router = APIRouter(prefix="/api/chats")
_store: Optional[ChatStore] = None


def get_store() -> ChatStore:
    global _store
    if _store is None:
        _store = ChatStore()
    return _store


class NewChat(BaseModel):
    audience: str = "clinician"


class ChatUpdate(BaseModel):
    title: Optional[str] = Field(default=None, min_length=1, max_length=60)
    audience: Optional[str] = None


class SampleRef(BaseModel):
    label: str
    filename: str


class AudienceRef(BaseModel):
    audience: str


class Question(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


def _check_audience(audience: Optional[str]):
    if audience is not None and audience not in AUDIENCES:
        raise HTTPException(422, f"audience must be one of {', '.join(AUDIENCES)}")


def _chat_or_404(chat_id: str) -> dict:
    chat = get_store().get_chat(chat_id)
    if chat is None:
        raise HTTPException(404, "Chat not found")
    return chat


@router.get("")
def list_chats():
    return get_store().list_chats()


@router.post("")
def create_chat(body: NewChat):
    _check_audience(body.audience)
    return get_store().create_chat(body.audience)


@router.get("/{chat_id}")
def get_chat(chat_id: str):
    return _chat_or_404(chat_id)


@router.patch("/{chat_id}")
def update_chat(chat_id: str, body: ChatUpdate):
    _check_audience(body.audience)
    title = body.title.strip() if body.title else None
    if not get_store().update_chat(chat_id, title=title, audience=body.audience):
        raise HTTPException(404, "Chat not found")
    return _chat_or_404(chat_id)


@router.delete("/{chat_id}")
def delete_chat(chat_id: str):
    if not get_store().delete_chat(chat_id):
        raise HTTPException(404, "Chat not found")
    return {"deleted": chat_id}


@router.post("/{chat_id}/upload")
def upload_image(chat_id: str, file: UploadFile = File(...)):
    chat = _chat_or_404(chat_id)
    contents = file.file.read()
    if not contents:
        raise HTTPException(400, "Empty file")
    try:
        return service.analyse_image(get_store(), chat, contents, file.filename or "upload")
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(500, f"Inference failed: {exc}") from exc


@router.post("/{chat_id}/sample")
def analyse_sample(chat_id: str, body: SampleRef):
    from app.main import _sample_path  # main imports this module; import lazily to avoid a cycle
    chat = _chat_or_404(chat_id)
    path = _sample_path(body.label, body.filename)
    return service.analyse_image(get_store(), chat, path.read_bytes(), body.filename, true_label=body.label)


@router.post("/{chat_id}/messages")
def ask(chat_id: str, body: Question):
    chat = _chat_or_404(chat_id)
    return service.ask(get_store(), chat, body.text.strip())


@router.post("/{chat_id}/messages/{message_id}/explanations")
def explain_for_audience(chat_id: str, message_id: int, body: AudienceRef):
    """Write a not-yet-written audience explanation for a saved X-ray analysis."""
    _check_audience(body.audience)
    message = service.explain_for_audience(get_store(), chat_id, message_id, body.audience)
    if message is None:
        raise HTTPException(404, "Analysis not found")
    return message
