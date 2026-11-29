"""
Ties the three layers together: classifier+Grad-CAM -> RAG retrieval ->
audience-specific LLM/template explanation.

Explanations can be written for only some audiences up front (the chat writes
just the one being viewed, which is ~3x faster with an LLM) and added later
with add_explanation(), which rebuilds the same evidence from the stored
citation ids so later explanations cite the same numbered sources.
"""
import base64
from dataclasses import dataclass, field
from io import BytesIO
from typing import List, Optional

from PIL import Image

from app.llm.generator import get_generator
from app.llm.template_generator import GENERATORS as TEMPLATE_GENERATORS
from app.models.inference import PneumoniaExplainer
from app.rag.retriever import EvidenceRetriever, EvidenceSnippet, get_case_citation

AUDIENCES = ("clinician", "patient", "student")
FALLBACK_WRITER = "template (fallback)"

# Result images are stored in chats; this keeps each analysis to ~100 KB.
RESULT_IMAGE_MAX_SIDE = 768

_explainer: Optional[PneumoniaExplainer] = None
_retriever: Optional[EvidenceRetriever] = None


def _get_explainer() -> PneumoniaExplainer:
    global _explainer
    if _explainer is None:
        _explainer = PneumoniaExplainer()
    return _explainer


def _get_retriever() -> EvidenceRetriever:
    global _retriever
    if _retriever is None:
        _retriever = EvidenceRetriever()
    return _retriever


@dataclass
class ExplanationBundle:
    label: str
    confidence: float
    probabilities: dict
    region_summary: str
    overlay_image: Image.Image
    heatmap_image: Image.Image
    explanations: dict  # audience -> text
    citations: List[dict]  # [{index, id, title, source, url, relevance}]
    case_citation: Optional[dict]
    generator_backend: str
    explanation_writers: dict = field(default_factory=dict)  # audience -> generator name that wrote it


def build_evidence_query(label: str, region_summary: str) -> str:
    if label == "pneumonia":
        return f"pneumonia chest x-ray consolidation {region_summary} diagnosis symptoms treatment"
    return f"normal chest x-ray no consolidation {region_summary}"


def write_explanations(label, confidence, probabilities, region_summary, snippets, audiences, generator=None):
    """Returns ({audience: text}, {audience: writer name}). Never raises for an LLM failure."""
    generator = generator or get_generator()
    explanations, writers = {}, {}
    for audience in audiences:
        try:
            explanations[audience] = generator.generate(
                audience, label, confidence, probabilities, region_summary, snippets)
            writers[audience] = generator.name
        except Exception as exc:  # noqa: BLE001
            # A hosted API can fail per-request (network blip, rate limit,
            # expired/invalid key, failed citation check). Rather than failing
            # the whole prediction, fall back to the offline template for this
            # audience and record that, so the UI can say so.
            print(f"[explain] {generator.name} failed for audience={audience} ({exc}); "
                  f"falling back to template for this explanation")
            explanations[audience] = TEMPLATE_GENERATORS[audience](
                label, confidence, probabilities, region_summary, snippets)
            writers[audience] = FALLBACK_WRITER
    return explanations, writers


def explain_image(image_bytes: bytes, filename: str = "", audiences=AUDIENCES,
                  generator=None) -> ExplanationBundle:
    """`generator` overrides the auto-picked backend (evaluate.py uses it for --template-only)."""
    retriever = _get_retriever()
    generator = generator or get_generator()

    pred = _get_explainer().predict(image_bytes)
    snippets: List[EvidenceSnippet] = retriever.retrieve(build_evidence_query(pred.label, pred.region_summary), k=3)
    # Every explanation describes a Grad-CAM heatmap, so the Grad-CAM paper is
    # always relevant evidence even when the pneumonia query doesn't rank it.
    if not any(s.id == "gradcam-method" for s in snippets):
        gradcam = retriever.get("gradcam-method")
        if gradcam is not None:
            snippets.append(gradcam)

    explanations, writers = write_explanations(
        pred.label, pred.confidence, pred.probabilities, pred.region_summary, snippets, audiences, generator)
    backend_used = generator.name
    if FALLBACK_WRITER in writers.values():
        backend_used += " (fell back to template on error for some audiences)"

    return ExplanationBundle(
        label=pred.label,
        confidence=pred.confidence,
        probabilities=pred.probabilities,
        region_summary=pred.region_summary,
        overlay_image=pred.overlay_image,
        heatmap_image=pred.heatmap_image,
        explanations=explanations,
        citations=[{"index": i, "id": s.id, "title": s.title, "source": s.source, "url": s.url,
                    "relevance": round(s.score, 3)} for i, s in enumerate(snippets, start=1)],
        case_citation=get_case_citation(filename) if filename else None,
        generator_backend=backend_used,
        explanation_writers=writers,
    )


def add_explanation(analysis: dict, audience: str) -> dict:
    """
    Write the explanation for one more audience into a stored analysis
    (bundle_to_dict output) and return it. Uses the analysis's own evidence,
    so its [n] markers match the same numbered sources.
    """
    retriever = _get_retriever()
    snippets = [s for s in (retriever.get(c.get("id", "")) for c in analysis.get("citations", [])) if s]
    explanations, writers = write_explanations(
        analysis["label"], analysis["confidence"], analysis["probabilities"], analysis["region_summary"],
        snippets, [audience])
    return {**analysis,
            "explanations": {**analysis.get("explanations", {}), **explanations},
            "writers": {**analysis.get("writers", {}), **writers}}


def image_to_data_url(img: Image.Image, max_side: int = RESULT_IMAGE_MAX_SIDE) -> str:
    img = img.convert("RGB")
    img.thumbnail((max_side, max_side))
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def bundle_to_dict(bundle: ExplanationBundle) -> dict:
    """The JSON shape the frontend renders as a result card (also what chats store)."""
    return {
        "label": bundle.label,
        "confidence": bundle.confidence,
        "probabilities": bundle.probabilities,
        "region_summary": bundle.region_summary,
        "overlay_image": image_to_data_url(bundle.overlay_image),
        "heatmap_image": image_to_data_url(bundle.heatmap_image),
        "explanations": bundle.explanations,
        "writers": bundle.explanation_writers,
        "citations": bundle.citations,
        "case_citation": bundle.case_citation,
        "generator_backend": bundle.generator_backend,
        "audiences": list(AUDIENCES),
    }
