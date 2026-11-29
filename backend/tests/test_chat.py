"""
Tests for saved chats and follow-up prompts.

Run from backend/:
    python -m unittest discover tests
"""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from app.chat.service import evidence_query, explain_for_audience, history_for_llm
from app.chat.store import DEFAULT_TITLE, ChatStore
from app.llm.prompts import build_followup_messages
from app.rag.retriever import EvidenceSnippet

ANALYSIS = {
    "label": "pneumonia", "confidence": 0.9, "probabilities": {"normal": 0.1, "pneumonia": 0.9},
    "region_summary": "the lower zone", "explanations": {"patient": "Looks like pneumonia [1]."},
}


class ChatStoreTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = ChatStore(Path(self.tmp.name) / "chats.db")

    def tearDown(self):
        self.tmp.cleanup()  # fails on Windows if a connection were left open

    def test_messages_survive_a_new_store_on_the_same_file(self):
        chat = self.store.create_chat("patient")
        self.store.add_messages(chat["id"], [("user", "text", {"text": "hi"}),
                                             ("assistant", "text", {"text": "hello", "citations": []})])
        reopened = ChatStore(self.store.db_path).get_chat(chat["id"])
        self.assertEqual([m["payload"]["text"] for m in reopened["messages"]], ["hi", "hello"])
        self.assertEqual(reopened["audience"], "patient")

    def test_first_message_titles_the_chat_once(self):
        chat = self.store.create_chat("clinician")
        self.assertEqual(chat["title"], DEFAULT_TITLE)
        self.store.add_messages(chat["id"], [("user", "text", {"text": "q1"})], title_if_new="First question")
        self.store.add_messages(chat["id"], [("user", "text", {"text": "q2"})], title_if_new="Second question")
        self.assertEqual(self.store.get_chat(chat["id"])["title"], "First question")

    def test_rename_survives_later_messages(self):
        chat = self.store.create_chat("clinician")
        self.store.update_chat(chat["id"], title="My case")
        self.store.add_messages(chat["id"], [("user", "text", {"text": "q"})], title_if_new="q")
        self.assertEqual(self.store.get_chat(chat["id"])["title"], "My case")

    def test_delete_removes_chat_and_its_messages(self):
        chat = self.store.create_chat("student")
        self.store.add_messages(chat["id"], [("user", "text", {"text": "q"})])
        self.assertTrue(self.store.delete_chat(chat["id"]))
        self.assertIsNone(self.store.get_chat(chat["id"]))
        self.assertFalse(self.store.delete_chat(chat["id"]))
        with self.store._connect() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM messages").fetchone()[0], 0)

    def test_most_recently_used_chat_is_listed_first(self):
        old = self.store.create_chat("clinician")
        new = self.store.create_chat("clinician")
        with self.store._connect() as db:  # make `old` look older
            db.execute("UPDATE chats SET updated_at = '2000-01-01T00:00:00+00:00' WHERE id = ?", (old["id"],))
        self.store.add_messages(old["id"], [("user", "text", {"text": "bump"})])
        self.assertEqual([c["id"] for c in self.store.list_chats()][:2], [old["id"], new["id"]])

    def test_unknown_chat(self):
        self.assertIsNone(self.store.get_chat("nope"))
        self.assertFalse(self.store.update_chat("nope", title="x"))


class LazyExplanationTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = ChatStore(Path(self.tmp.name) / "chats.db")
        self.chat = self.store.create_chat("clinician")
        analysis = {**ANALYSIS, "explanations": {"clinician": "Clinical text."}}
        self.msg = self.store.add_messages(self.chat["id"], [("assistant", "analysis", analysis)])[0]

    def tearDown(self):
        self.tmp.cleanup()

    def fake_add(self, analysis, audience):
        return {**analysis, "explanations": {**analysis["explanations"], audience: f"{audience} text"}}

    def test_missing_audience_is_written_once_and_saved(self):
        with mock.patch("app.chat.service.add_explanation", side_effect=self.fake_add) as add:
            explain_for_audience(self.store, self.chat["id"], self.msg["id"], "patient")
            explain_for_audience(self.store, self.chat["id"], self.msg["id"], "patient")
        self.assertEqual(add.call_count, 1)
        saved = self.store.get_message(self.chat["id"], self.msg["id"])["payload"]["explanations"]
        self.assertEqual(saved, {"clinician": "Clinical text.", "patient": "patient text"})

    def test_existing_audience_is_not_rewritten(self):
        with mock.patch("app.chat.service.add_explanation") as add:
            explain_for_audience(self.store, self.chat["id"], self.msg["id"], "clinician")
        add.assert_not_called()

    def test_only_analysis_messages_of_this_chat(self):
        other = self.store.create_chat("clinician")
        text = self.store.add_messages(self.chat["id"], [("user", "text", {"text": "q"})])[0]
        self.assertIsNone(explain_for_audience(self.store, other["id"], self.msg["id"], "patient"))
        self.assertIsNone(explain_for_audience(self.store, self.chat["id"], text["id"], "patient"))

class FollowupPromptTest(unittest.TestCase):
    def messages(self):
        return [
            {"role": "user", "kind": "image", "payload": {"filename": "a.png"}},
            {"role": "assistant", "kind": "analysis", "payload": ANALYSIS},
            {"role": "user", "kind": "text", "payload": {"text": "Is it bad?"}},
            {"role": "assistant", "kind": "text", "payload": {"text": "It may be [2]."}},
        ]

    def test_history_includes_the_analysis_without_old_markers(self):
        history = history_for_llm(self.messages(), "patient")
        msgs = build_followup_messages("patient", history, "What next?",
                                       [EvidenceSnippet("x", "T", "S", "u", "text", 1.0)])
        roles = [m["role"] for m in msgs]
        self.assertEqual(roles[0], "system")
        self.assertTrue(all(a != b for a, b in zip(roles[1:], roles[2:])), f"roles must alternate: {roles}")
        self.assertEqual(roles[-1], "user")
        convo = "\n".join(m["content"] for m in msgs[1:-1])
        self.assertIn("prediction pneumonia (90% confidence", convo)
        self.assertNotIn("[1]", convo)
        self.assertNotIn("[2]", convo)
        self.assertIn("What next?", msgs[-1]["content"])
        self.assertIn("[1] T (S): text", msgs[-1]["content"])

    def test_evidence_query_carries_the_latest_prediction(self):
        self.assertEqual(evidence_query("what now?", self.messages()), "what now? pneumonia chest x-ray")
        self.assertEqual(evidence_query("what now?", []), "what now?  chest x-ray")


if __name__ == "__main__":
    unittest.main()
