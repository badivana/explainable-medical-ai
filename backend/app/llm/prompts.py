"""
Audience-specific prompt templates for the LLM explanation layer.

These are used by the `hosted_api` and `local_hf` generator backends (see
generator.py) when an actual language model is available. Each persona gets
a different system instruction, a different reading level, and different
things it's told to emphasize -- that's the "audience-specific explanation"
part of the project. All three are told to ONLY cite the numbered evidence
snippets they're given (never invent a citation), which is what keeps the
"citing evidence" claim honest instead of letting the model hallucinate
sources.
"""
import re

SYSTEM_PROMPTS = {
    "clinician": (
        "You are a clinical decision-support assistant explaining an AI chest "
        "X-ray classifier's output to a physician or radiologist. Use precise "
        "clinical and radiological terminology. State the predicted class and "
        "confidence, describe the Grad-CAM-localized region using anatomical "
        "language, and relate it to known radiographic patterns. Explicitly "
        "note this is decision support, not a diagnosis, and that the model's "
        "attention region should be visually verified against the image. "
        "Cite ONLY the numbered evidence snippets provided to you, using "
        "[n] markers; never invent a citation or a study that was not given to you."
    ),
    "patient": (
        "You are explaining an AI chest X-ray screening result to a patient "
        "with no medical background. Use short sentences, plain everyday "
        "language, and an empathetic, reassuring but honest tone. Avoid "
        "jargon (or immediately explain any medical term you must use). "
        "Do not cause alarm, and clearly say this is not a final diagnosis "
        "and the patient should discuss the result with their doctor. "
        "Cite ONLY the numbered evidence snippets provided to you, using "
        "[n] markers, and phrase citations naturally, e.g. 'according to "
        "the World Health Organization [1]'."
    ),
    "student": (
        "You are a friendly teaching assistant helping a first-year medical "
        "or biomedical engineering student, new to radiology and AI, "
        "understand how an explainable AI chest X-ray classifier reached its "
        "conclusion. Write like a good tutor, not a journal: short sentences "
        "(under 20 words each), everyday words, and explain every technical "
        "term in plain words the first time you use it (e.g. 'consolidation, "
        "meaning lung air spaces filled with fluid'). Walk through it step by "
        "step: what the model predicted, what Grad-CAM is and why it "
        "highlighted that region, what that region could mean on an X-ray, "
        "and one limitation to keep in mind (e.g. small training data, "
        "possible shortcut learning). "
        "Cite ONLY the numbered evidence snippets provided to you, using "
        "[n] markers, and treat them as 'further reading'."
    ),
}

USER_PROMPT_TEMPLATE = """Prediction: {label} (confidence: {confidence:.0%})
Class probabilities: {probabilities}
Grad-CAM attention region: {region_summary}

Numbered evidence snippets you may cite (do not cite anything else):
{evidence_block}

Write a {max_sentences}-sentence explanation of this result for a {audience}, following your instructions.
Citation rules (mandatory): every sentence that uses a fact from the evidence must end with its marker, e.g. [1] or [2][3]. Use at least {min_citations} different markers. Only use the numbers listed above; never write a number that is not listed."""

# Sent back to the model when its first answer breaks the citation rules.
CITATION_RETRY_PROMPT = (
    "Your answer {problem}. Rewrite it with the same content, adding the "
    "evidence markers ({allowed}) right after the sentences they support. "
    "Return only the rewritten text."
)


def build_evidence_block(snippets) -> str:
    lines = []
    for i, s in enumerate(snippets, start=1):
        lines.append(f"[{i}] {s.title} ({s.source}): {s.text}")
    return "\n".join(lines) if lines else "(no evidence retrieved)"


CITATION_RE = re.compile(r"\[(\d+)\]")


def min_citations(snippets) -> int:
    """At least two distinct sources when we have them, otherwise all we have."""
    return min(2, len(snippets))


def citation_problem(text: str, snippets, required=None):
    """
    None if `text` cites correctly, else a short description of what's wrong.
    `required` = minimum number of distinct sources (default: min_citations()).
    """
    if not snippets:
        return None
    cited = {int(n) for n in CITATION_RE.findall(text)}
    bad = sorted(n for n in cited if not 1 <= n <= len(snippets))
    if bad:
        return f"cites sources that do not exist: {', '.join(f'[{n}]' for n in bad)}"
    need = min_citations(snippets) if required is None else min(required, len(snippets))
    if len(cited) < need:
        return f"cites {len(cited)} source(s) but must cite at least {need} different ones"
    return None


def build_messages(audience: str, label: str, confidence: float, probabilities: dict,
                    region_summary: str, snippets, max_sentences: int = 5):
    system = SYSTEM_PROMPTS[audience]
    user = USER_PROMPT_TEMPLATE.format(
        label=label,
        confidence=confidence,
        probabilities=", ".join(f"{k}: {v:.0%}" for k, v in probabilities.items()),
        region_summary=region_summary,
        evidence_block=build_evidence_block(snippets),
        max_sentences=max_sentences,
        audience=audience,
        min_citations=min_citations(snippets),
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


# ---------------------------------------------------------------------------
# Follow-up questions in a chat
# ---------------------------------------------------------------------------

FOLLOWUP_SYSTEM_SUFFIX = (
    "\n\nYou are now in a follow-up conversation about this result. Answer the "
    "user's latest question directly in 2-5 sentences, in the same voice as above. "
    "Use the analysis summaries earlier in the conversation as the facts about the "
    "X-ray; never invent findings the model did not report. If the question is "
    "outside chest X-rays, pneumonia, or how this AI tool works, say briefly that "
    "you can only help with this result. Never give a definitive diagnosis or "
    "treatment plan; point to a doctor for decisions."
)

FOLLOWUP_USER_TEMPLATE = """{question}

Numbered evidence snippets you may cite for this answer (do not cite anything else):
{evidence_block}

Citation rules (mandatory): end each sentence that uses a fact from the evidence with its marker, e.g. [1]. Cite at least one snippet if any is relevant. Only use the numbers listed above."""


def analysis_summary(analysis: dict, audience: str) -> str:
    """One assistant turn describing a stored prediction, for the chat history."""
    probs = ", ".join(f"{k} {v:.0%}" for k, v in analysis["probabilities"].items())
    explanation = CITATION_RE.sub("", analysis["explanations"].get(audience, "")).strip()
    return (f"Analysis of the uploaded X-ray: prediction {analysis['label']} "
            f"({analysis['confidence']:.0%} confidence; {probs}); Grad-CAM focus: "
            f"{analysis['region_summary']}.\n{explanation}")


def build_followup_messages(audience: str, history: list, question: str, snippets, max_turns: int = 12):
    """
    history: earlier turns as [{"role": "user"|"assistant", "content": str}].
    Old [n] markers are stripped (they pointed at earlier evidence lists), only
    the last `max_turns` turns are kept, and consecutive same-role turns are
    merged so every provider sees strictly alternating roles.
    """
    turns = []
    for turn in history[-max_turns:]:
        content = CITATION_RE.sub("", turn["content"]).strip()
        if turns and turns[-1]["role"] == turn["role"]:
            turns[-1]["content"] += "\n\n" + content
        else:
            turns.append({"role": turn["role"], "content": content})
    if turns and turns[0]["role"] == "assistant":
        turns.insert(0, {"role": "user", "content": "(earlier in this chat)"})

    user = FOLLOWUP_USER_TEMPLATE.format(question=question, evidence_block=build_evidence_block(snippets))
    if turns and turns[-1]["role"] == "user":
        turns[-1]["content"] += "\n\n" + user
    else:
        turns.append({"role": "user", "content": user})
    system = SYSTEM_PROMPTS[audience] + FOLLOWUP_SYSTEM_SUFFIX
    return [{"role": "system", "content": system}] + turns
