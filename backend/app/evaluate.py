"""
Evaluation script covering the three things a report/viva needs to show:

1. Classifier performance on the held-out TEST split (accuracy,
   precision, recall, F1, confusion matrix). The test images are never
   used in training or to pick the checkpoint (train.py uses val for that),
   so this score isn't inflated by model selection.
2. Readability comparison across the three audience explanations
   (Flesch Reading Ease + Flesch-Kincaid Grade Level via `textstat`) --
   this is the quantitative evidence that "audience-specific" is real,
   not just a label: the patient text should score as easier to read
   than the clinician text.
3. Citation-grounding check: every [n] marker inside a generated
   explanation must refer to a citation that was actually retrieved and
   returned alongside it. Because the template/hosted-API/local-HF
   generators are all only given the retrieved snippets to cite, this
   should always pass -- but checking it programmatically is what turns
   "we don't hallucinate citations" from a claim into a tested property.

Usage:
    python -m app.evaluate                   # explanations from the configured backend (e.g. the LLM)
    python -m app.evaluate --template-only   # offline, deterministic, no API calls
Writes backend/reports/evaluation_report.json and prints a summary.
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

from sklearn.metrics import classification_report, confusion_matrix

from app.explain import AUDIENCES, explain_image
from app.models.classifier import CLASS_NAMES

BACKEND_DIR = Path(__file__).resolve().parents[1]
TEST_DIR = BACKEND_DIR / "data" / "dataset" / "test"
REPORT_PATH = BACKEND_DIR / "reports" / "evaluation_report.json"

CITATION_RE = re.compile(r"\[(\d+)]")
WORD_RE = re.compile(r"[A-Za-z']+")
SENTENCE_RE = re.compile(r"[.!?]+")
VOWEL_GROUP_RE = re.compile(r"[aeiouyAEIOUY]+")


def _count_syllables(word: str) -> int:
    """
    Heuristic syllable counter (count vowel groups, drop a silent trailing
    'e'), used instead of `textstat`'s cmudict-backed counter -- cmudict
    needs an NLTK data download that isn't reachable in offline/restricted
    environments, and this project's whole point is to keep every layer
    (model, RAG, evaluation) working without external downloads. It's a
    standard approximation, not phonetically perfect, but consistent
    enough to compare readability *across* the three audiences, which is
    what this check is for.
    """
    word = word.lower()
    groups = VOWEL_GROUP_RE.findall(word)
    count = len(groups)
    if word.endswith("e") and count > 1:
        count -= 1
    return max(count, 1)


def readability(text: str):
    """(Flesch Reading Ease, Flesch-Kincaid Grade Level); (0.0, 0.0) for empty text."""
    words = WORD_RE.findall(text)
    sentences = [s for s in SENTENCE_RE.split(text) if s.strip()]
    if not words or not sentences:
        return 0.0, 0.0
    syllables = sum(_count_syllables(w) for w in words)
    words_per_sentence = len(words) / len(sentences)
    syllables_per_word = syllables / len(words)
    ease = 206.835 - 1.015 * words_per_sentence - 84.6 * syllables_per_word
    grade = 0.39 * words_per_sentence + 11.8 * syllables_per_word - 15.59
    return ease, grade


def check_citation_grounding(text: str, n_citations: int):
    """Returns (num_markers, num_ungrounded) -- ungrounded markers reference
    a citation index that wasn't actually retrieved for this prediction."""
    markers = [int(m) for m in CITATION_RE.findall(text)]
    ungrounded = [m for m in markers if m < 1 or m > n_citations]
    return len(markers), len(ungrounded)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--template-only", action="store_true",
                        help="Use the offline template generator (no API calls, deterministic).")
    args = parser.parse_args()
    generator = None
    if args.template_only:
        from app.llm.generator import TemplateGenerator
        generator = TemplateGenerator()

    y_true, y_pred = [], []
    readability_rows = {a: [] for a in AUDIENCES}
    grounding_totals = {"markers": 0, "ungrounded": 0}
    per_image = []
    writer_counts = Counter()

    for true_label in CLASS_NAMES:
        folder = TEST_DIR / true_label
        if not folder.exists():
            continue
        for img_path in sorted(folder.glob("*")):
            bundle = explain_image(img_path.read_bytes(), filename=img_path.name, generator=generator)
            writer_counts.update(bundle.explanation_writers.values())
            y_true.append(true_label)
            y_pred.append(bundle.label)

            row = {"file": img_path.name, "true_label": true_label, "pred_label": bundle.label,
                   "confidence": round(bundle.confidence, 3), "region": bundle.region_summary,
                   "readability": {}, "writers": bundle.explanation_writers}

            for audience in AUDIENCES:
                text = bundle.explanations[audience]
                ease, grade = readability(text)
                readability_rows[audience].append((ease, grade))
                row["readability"][audience] = {"flesch_reading_ease": round(ease, 1),
                                                 "flesch_kincaid_grade": round(grade, 1)}

                n_markers, n_ungrounded = check_citation_grounding(text, len(bundle.citations))
                grounding_totals["markers"] += n_markers
                grounding_totals["ungrounded"] += n_ungrounded

            per_image.append(row)

    clf_report = classification_report(y_true, y_pred, labels=CLASS_NAMES, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=CLASS_NAMES).tolist()

    readability_summary = {}
    for audience, rows in readability_rows.items():
        if not rows:
            continue
        avg_ease = sum(r[0] for r in rows) / len(rows)
        avg_grade = sum(r[1] for r in rows) / len(rows)
        readability_summary[audience] = {
            "avg_flesch_reading_ease": round(avg_ease, 1),
            "avg_flesch_kincaid_grade": round(avg_grade, 1),
        }

    report = {
        "split": "test",
        "n_test_images": len(y_true),
        "explanation_writers": dict(writer_counts),
        "classification_report": clf_report,
        "confusion_matrix": {"labels": CLASS_NAMES, "matrix": cm},
        "readability_by_audience": readability_summary,
        "citation_grounding": {
            **grounding_totals,
            "grounded_rate": 1.0 if grounding_totals["markers"] == 0 else
            round(1 - grounding_totals["ungrounded"] / grounding_totals["markers"], 4),
        },
        "per_image": per_image,
    }

    report_path = REPORT_PATH.with_name("evaluation_report_template.json") if args.template_only else REPORT_PATH
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2))

    print(f"Explanations written by: {dict(writer_counts)}")
    print(f"Evaluated {len(y_true)} held-out test images\n")
    print("Classification report:")
    print(json.dumps(clf_report, indent=2))
    print("\nConfusion matrix (rows=true, cols=pred):", CLASS_NAMES)
    for label, row in zip(CLASS_NAMES, cm):
        print(f"  {label:>10}: {row}")
    print("\nReadability by audience (lower grade = easier to read; higher ease = easier):")
    for audience, stats in readability_summary.items():
        print(f"  {audience:>10}: reading_ease={stats['avg_flesch_reading_ease']:>6} "
              f"grade_level={stats['avg_flesch_kincaid_grade']:>5}")
    print(f"\nCitation grounding: {report['citation_grounding']}")
    print(f"\nFull report written to {report_path}")


if __name__ == "__main__":
    main()
