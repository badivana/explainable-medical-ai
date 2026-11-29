"""
Tests for the logic that is easy to break and costly when it does.

Run from backend/:
    python -m unittest discover tests
"""
import random
import re
import unittest

import numpy as np
from fastapi import HTTPException

from app.llm.prompts import citation_problem
from app.llm.template_generator import GENERATORS
from app.main import _sample_path
from app.models.gradcam import heatmap_region_summary
from app.rag.retriever import EvidenceSnippet
from app.training.prepare_dataset import split_by_group


def snippet(source_id: str) -> EvidenceSnippet:
    return EvidenceSnippet(id=source_id, title=source_id, source="test", url="", text="", score=1.0)


class SamplePathTest(unittest.TestCase):
    def test_rejects_paths_that_leave_the_sample_folder(self):
        for name in [r"..\..\..\..\.env", "..", ".", r"..\x.png", "../x.png", "C:x.png"]:
            with self.subTest(name=name), self.assertRaises(HTTPException) as ctx:
                _sample_path("normal", name)
            self.assertEqual(ctx.exception.status_code, 404)

    def test_rejects_unknown_label(self):
        with self.assertRaises(HTTPException):
            _sample_path("secrets", "a.png")


class RegionSummaryTest(unittest.TestCase):
    def test_flat_heatmap_is_diffuse_not_central(self):
        self.assertIn("diffuse", heatmap_region_summary(np.zeros((32, 32))))

    def test_hot_spot_top_left_is_patients_upper_right_lung(self):
        heat = np.zeros((30, 30))
        heat[:6, :6] = 1.0
        self.assertEqual(heatmap_region_summary(heat), "the upper zone of the right lung field (image left)")


class TemplateTextTest(unittest.TestCase):
    PROBS = {"normal": 0.48, "pneumonia": 0.52}

    def test_patient_text_does_not_overstate_low_confidence(self):
        text = GENERATORS["patient"]("pneumonia", 0.52, self.PROBS, "the mid central/perihilar region", [])
        self.assertNotIn("fairly confident", text)
        self.assertIn("low (52%)", text)

    def test_citations_point_at_the_source_that_supports_the_sentence(self):
        snippets = [snippet("who-pneumonia-overview"),
                    snippet("radiopaedia-pneumonia-radiographic-features"),
                    snippet("gradcam-method")]
        text = GENERATORS["student"]("pneumonia", 0.9, self.PROBS, "the lower zone", snippets)
        gradcam_sentence = next(s for s in text.split("Step") if "Explainability" in s)
        self.assertIn("[3]", gradcam_sentence)   # gradcam-method
        self.assertNotIn("[1]", gradcam_sentence)  # not the WHO fact sheet

    def test_template_never_cites_a_missing_source(self):
        snippets = [snippet("who-pneumonia-overview")]
        for audience, generate in GENERATORS.items():
            for label in ("pneumonia", "normal"):
                text = generate(label, 0.9, self.PROBS, "the lower zone", snippets)
                cited = {int(n) for n in re.findall(r"\[(\d+)\]", text)}
                self.assertLessEqual(cited, {1}, f"{audience}/{label}: {text}")


class CitationCheckTest(unittest.TestCase):
    SNIPPETS = [snippet("a"), snippet("b"), snippet("c")]

    def test_accepts_two_distinct_valid_markers(self):
        self.assertIsNone(citation_problem("x [1]. y [3].", self.SNIPPETS))
        self.assertIsNone(citation_problem("x [1][2].", self.SNIPPETS))

    def test_flags_missing_or_repeated_markers(self):
        self.assertIsNotNone(citation_problem("no markers", self.SNIPPETS))
        self.assertIsNotNone(citation_problem("x [2]. y [2].", self.SNIPPETS))

    def test_flags_markers_that_do_not_exist(self):
        self.assertIn("[4]", citation_problem("x [1] [4]", self.SNIPPETS))

    def test_nothing_to_cite_is_fine(self):
        self.assertIsNone(citation_problem("plain text", []))


class SplitByGroupTest(unittest.TestCase):
    def test_a_patient_never_spans_two_splits(self):
        items = [(f"p{i // 3}", i) for i in range(60)]  # 20 patients x 3 images
        splits = split_by_group(items, lambda it: it[0], 0.15, 0.2, random.Random(0))
        owner = {}
        for split, split_items in splits.items():
            for patient, _ in split_items:
                self.assertEqual(owner.setdefault(patient, split), split)
        self.assertEqual(sum(len(v) for v in splits.values()), 60)
        self.assertTrue(all(splits.values()), "every split should get at least one patient")


if __name__ == "__main__":
    unittest.main()
