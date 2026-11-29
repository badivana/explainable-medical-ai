"""
FastAPI backend for the Explainable Medical AI project.

Routes: /api/health, /api/sample-images (demo X-rays), and /api/chats/...
(saved chats: analysis + follow-up questions, see app/chat/routes.py).

Run with:
    uvicorn app.main:app --reload --port 8000
(from inside backend/, after activating the venv described in README.md)
"""
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

BACKEND_DIR = Path(__file__).resolve().parents[1]
SAMPLE_DIRS = {
    "pneumonia": BACKEND_DIR / "data" / "dataset" / "test" / "pneumonia",
    "normal": BACKEND_DIR / "data" / "dataset" / "test" / "normal",
}

app = FastAPI(title="Explainable Medical AI", version="0.1.0")

# Only the local Vite dev server (5173) and `vite preview` (4173) may call the
# API from a browser; any other website is refused by CORS.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[f"http://{host}:{port}" for host in ("localhost", "127.0.0.1") for port in (5173, 4173)],
    allow_methods=["GET", "POST", "PATCH", "DELETE"],
    allow_headers=["*"],
)

# Saved chats: /api/chats/... (see app/chat/routes.py)
from app.chat.routes import router as chat_router  # noqa: E402

app.include_router(chat_router)


def _sample_path(label: str, filename: str) -> Path:
    """Resolve a bundled sample image, refusing anything that isn't a plain
    filename (e.g. `..\\..\\.env` on Windows, where backslash is a separator)."""
    folder = SAMPLE_DIRS.get(label)
    if folder is None:
        raise HTTPException(404, "Unknown label")
    if "\\" in filename or Path(filename).name != filename or filename in (".", ".."):
        raise HTTPException(404, "Not found")
    path = folder / filename
    if not path.is_file():
        raise HTTPException(404, "Not found")
    return path


@app.get("/api/health")
def health():
    from app.llm.generator import get_generator
    return {
        "status": "ok",
        "explanation_backend": get_generator().name,
    }


@app.get("/api/sample-images")
def list_sample_images():
    """Bundled demo images (with ground-truth labels) so the UI has something
    to try instantly without requiring a real X-ray upload."""
    out = []
    for label, folder in SAMPLE_DIRS.items():
        if not folder.exists():
            continue
        for f in sorted(folder.glob("*")):
            out.append({"id": f"{label}/{f.name}", "true_label": label, "filename": f.name})
    return out


@app.get("/api/sample-images/{label}/{filename}")
def get_sample_image(label: str, filename: str):
    return FileResponse(_sample_path(label, filename))
