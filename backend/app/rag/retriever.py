"""
Evidence retriever for the RAG layer.

Retrieval strategy: TF-IDF + cosine similarity over a small curated corpus
of real, cited medical sources (see corpus/general_evidence.json and
data/case_selection.json). TF-IDF is used -- rather than a neural sentence
embedding model -- specifically because it runs fully offline with no
model download, which matters in network-restricted environments. If
`sentence-transformers` can reach its model hub at runtime, the retriever
transparently upgrades to embedding-based similarity (usually a bit better
for paraphrased queries); otherwise it silently stays on TF-IDF. Either way
the interface (`retrieve(query, k)`) is identical, so nothing downstream
needs to know or care which backend served the request.
"""
import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

CORPUS_PATH = Path(__file__).resolve().parent / "corpus" / "general_evidence.json"


@dataclass
class EvidenceSnippet:
    id: str
    title: str
    source: str
    url: str
    text: str
    score: float


class EvidenceRetriever:
    def __init__(self, corpus_path: Path = CORPUS_PATH):
        self.corpus = json.loads(corpus_path.read_text(encoding="utf-8"))
        self.texts = [f"{c['title']}. {c['text']}" for c in self.corpus]

        self._embedder = self._try_load_embedder()
        if self._embedder is not None:
            self._doc_vectors = self._embedder.encode(self.texts, normalize_embeddings=True)
        else:
            self._vectorizer = TfidfVectorizer(stop_words="english")
            self._doc_matrix = self._vectorizer.fit_transform(self.texts)

    @staticmethod
    def _try_load_embedder():
        try:
            from sentence_transformers import SentenceTransformer
            return SentenceTransformer("all-MiniLM-L6-v2")
        except Exception:
            return None  # offline / blocked hub / not installed -> fall back to TF-IDF

    def retrieve(self, query: str, k: int = 3, min_score: float = 0.05) -> List[EvidenceSnippet]:
        if self._embedder is not None:
            q_vec = self._embedder.encode([query], normalize_embeddings=True)
            sims = cosine_similarity(q_vec, self._doc_vectors)[0]
        else:
            q_vec = self._vectorizer.transform([query])
            sims = cosine_similarity(q_vec, self._doc_matrix)[0]

        ranked_idx = np.argsort(sims)[::-1][:k]
        results = []
        for idx in ranked_idx:
            if sims[idx] < min_score:
                continue
            c = self.corpus[idx]
            results.append(EvidenceSnippet(
                id=c["id"], title=c["title"], source=c["source"], url=c["url"],
                text=c["text"], score=float(sims[idx]),
            ))
        return results

    def get(self, source_id: str) -> Optional[EvidenceSnippet]:
        """A corpus entry by id, for sources every explanation needs regardless of the query."""
        for c in self.corpus:
            if c["id"] == source_id:
                return EvidenceSnippet(id=c["id"], title=c["title"], source=c["source"], url=c["url"],
                                       text=c["text"], score=0.0)
        return None

    @property
    def backend(self) -> str:
        return "sentence-transformers (all-MiniLM-L6-v2)" if self._embedder is not None else "tfidf"


_case_citations: Optional[dict] = None


def get_case_citation(filename: str) -> Optional[dict]:
    """
    If the given filename is one of the bundled training/demo images, return
    its real originating case citation (DOI/URL/clinical note) from
    data/case_selection.json. Returns None for user-uploaded images that
    aren't part of the bundled dataset.
    """
    global _case_citations
    if _case_citations is None:
        sel_path = Path(__file__).resolve().parents[2] / "data" / "case_selection.json"
        _case_citations = {}
        if sel_path.exists():
            sel = json.loads(sel_path.read_text(encoding="utf-8"))
            for item in sel.get("normal", []) + sel.get("pneumonia", []):
                _case_citations[item["filename"]] = item
    return _case_citations.get(filename)
