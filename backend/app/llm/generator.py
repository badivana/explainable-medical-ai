"""
Pluggable explanation-generation backends, chosen automatically at runtime:

    1. hosted_api  -- if ANTHROPIC_API_KEY, OPENAI_API_KEY, or NVIDIA_API_KEY
                       is set, calls that provider's chat completion API with
                       the audience-specific prompts from prompts.py. Best
                       quality; needs an internet-reachable API and a key.
                       NVIDIA NIM (https://build.nvidia.com) is a free-tier
                       option: it's OpenAI-compatible, so it reuses the same
                       request shape as the OpenAI branch below, just against
                       a different base URL/model.
    2. local_hf    -- if no API key is set but a local Hugging Face
                       text-generation model can be loaded (needs internet
                       to download it the first time, or a pre-downloaded
                       model cache), runs generation fully on-device.
    3. template    -- fully offline, no downloads, no API key. Deterministic
                       audience-specific paragraphs (see template_generator.py).
                       This is the backend that actually runs in this
                       project's sandboxed/offline demo.

Whichever backend served the request, the interface is identical:
    generate(audience, label, confidence, probabilities, region_summary, snippets) -> str
so the FastAPI layer never needs to know which one ran.
"""
import os
from typing import Dict, List

try:
    from dotenv import load_dotenv
    # Loads backend/.env (if present) so NVIDIA_API_KEY etc. don't need to be
    # exported by hand every time you start uvicorn.
    load_dotenv()
except ImportError:
    pass

from app.llm.prompts import (CITATION_RETRY_PROMPT, build_followup_messages, build_messages,
                             citation_problem)
from app.llm.template_generator import GENERATORS as TEMPLATE_GENERATORS
from app.rag.retriever import EvidenceSnippet

LOCAL_HF_MODEL = os.environ.get("EXPLAINER_LOCAL_MODEL", "google/flan-t5-base")


class BaseGenerator:
    name = "base"

    def generate(self, audience: str, label: str, confidence: float, probabilities: Dict[str, float],
                 region_summary: str, snippets: List[EvidenceSnippet]) -> str:
        raise NotImplementedError

    def answer(self, audience: str, history: list, question: str, snippets: List[EvidenceSnippet]) -> str:
        """Free-text answer to a follow-up chat question. Needs a real LLM."""
        raise NotImplementedError(f"{self.name} cannot answer free-text questions")


class TemplateGenerator(BaseGenerator):
    name = "template (offline, no LLM API/model)"

    def generate(self, audience, label, confidence, probabilities, region_summary, snippets):
        return TEMPLATE_GENERATORS[audience](label, confidence, probabilities, region_summary, snippets)


class HostedApiGenerator(BaseGenerator):
    """Calls Anthropic, OpenAI, or NVIDIA NIM's chat completion API, whichever key is set.

    Priority: ANTHROPIC_API_KEY > OPENAI_API_KEY > NVIDIA_API_KEY. NVIDIA NIM
    (build.nvidia.com) is OpenAI-compatible, so it shares the exact same
    request/response handling as the OpenAI branch -- only the base URL,
    key, and default model differ.
    """

    def __init__(self):
        self.anthropic_key = os.environ.get("ANTHROPIC_API_KEY")
        self.openai_key = os.environ.get("OPENAI_API_KEY")
        self.nvidia_key = os.environ.get("NVIDIA_API_KEY")

        if self.anthropic_key:
            self.provider = "anthropic"
            self.model = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-5-20250929")
        elif self.openai_key:
            self.provider = "openai"
            self.base_url = "https://api.openai.com/v1/chat/completions"
            self.api_key = self.openai_key
            self.model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
        elif self.nvidia_key:
            self.provider = "nvidia_nim"
            self.base_url = "https://integrate.api.nvidia.com/v1/chat/completions"
            self.api_key = self.nvidia_key
            # Nemotron 3.5 Lightning is a fast free-tier NIM model (the old
            # meta/llama-3.1-8b-instruct default was retired and returns 410).
            # Override with NVIDIA_MODEL; list what your key can use with
            # GET https://integrate.api.nvidia.com/v1/models.
            self.model = os.environ.get("NVIDIA_MODEL", "nvidia/nemotron-3.5-lightning-30b-a3b")
        else:
            raise RuntimeError("No ANTHROPIC_API_KEY, OPENAI_API_KEY, or NVIDIA_API_KEY set")
        self.name = f"hosted_api ({self.provider}/{self.model})"

    def generate(self, audience, label, confidence, probabilities, region_summary, snippets):
        messages = build_messages(audience, label, confidence, probabilities, region_summary, snippets)
        return self._chat_with_citations(messages, snippets)

    def answer(self, audience, history, question, snippets):
        messages = build_followup_messages(audience, history, question, snippets)
        # A short answer to one question only has to cite one source.
        return self._chat_with_citations(messages, snippets, required=1)

    def _chat_with_citations(self, messages, snippets, required=None) -> str:
        text = self._chat(messages)
        problem = citation_problem(text, snippets, required)
        if problem is None:
            return text

        # One correction round: show the model its answer and what's wrong.
        allowed = ", ".join(f"[{i}]" for i in range(1, len(snippets) + 1))
        messages = messages + [
            {"role": "assistant", "content": text},
            {"role": "user", "content": CITATION_RETRY_PROMPT.format(problem=problem, allowed=allowed)},
        ]
        text = self._chat(messages)
        problem = citation_problem(text, snippets, required)
        if problem is not None:
            # Raise so the caller falls back (explain.py: to the template, whose
            # citations are always valid; chat: to an honest error message).
            raise RuntimeError(f"answer still {problem} after a retry")
        return text

    def _chat(self, messages) -> str:
        import requests

        if self.provider == "anthropic":
            resp = requests.post(
                "https://api.anthropic.com/v1/messages",
                headers={
                    "x-api-key": self.anthropic_key,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                },
                json={
                    "model": self.model,
                    "max_tokens": 400,
                    "system": messages[0]["content"],
                    "messages": messages[1:],
                },
                timeout=30,
            )
            resp.raise_for_status()
            content = resp.json()["content"][0]["text"]
        else:
            # openai and nvidia_nim both speak the same OpenAI-compatible schema
            body = {"model": self.model, "messages": messages, "max_tokens": 400, "temperature": 0.3}
            if self.provider == "nvidia_nim":
                # Nemotron models "think" first by default and can spend the whole
                # token budget on hidden reasoning, returning empty content.
                # Models without this switch ignore it.
                body["chat_template_kwargs"] = {"enable_thinking": False}
            resp = requests.post(
                self.base_url,
                headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                json=body,
                timeout=30,
            )
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"].get("content")
        if not content:
            # Raise so explain.py falls back to the template instead of
            # sending an empty explanation to the UI.
            raise RuntimeError(f"{self.model} returned no text")
        return content.strip()


class LocalHFGenerator(BaseGenerator):
    """Runs a small local instruction-tuned model (e.g. flan-t5-base) on CPU."""

    def __init__(self, model_name: str = LOCAL_HF_MODEL):
        from transformers import pipeline
        self.pipe = pipeline("text2text-generation", model=model_name, device=-1)
        self.name = f"local_hf ({model_name})"

    def generate(self, audience, label, confidence, probabilities, region_summary, snippets):
        messages = build_messages(audience, label, confidence, probabilities, region_summary, snippets)
        prompt = messages[0]["content"] + "\n\n" + messages[1]["content"]
        out = self.pipe(prompt, max_new_tokens=220, do_sample=False)
        return out[0]["generated_text"]


_generator_instance = None


def get_generator() -> BaseGenerator:
    """Pick the best available backend once, then reuse it for the process lifetime."""
    global _generator_instance
    if _generator_instance is not None:
        return _generator_instance

    if (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("OPENAI_API_KEY")
            or os.environ.get("NVIDIA_API_KEY")):
        try:
            _generator_instance = HostedApiGenerator()
            return _generator_instance
        except Exception as exc:  # noqa: BLE001
            print(f"[generator] hosted_api backend unavailable ({exc}); trying local_hf")

    if os.environ.get("EXPLAINER_USE_LOCAL_HF", "0") == "1":
        try:
            _generator_instance = LocalHFGenerator()
            return _generator_instance
        except Exception as exc:  # noqa: BLE001
            print(f"[generator] local_hf backend unavailable ({exc}); falling back to template")

    _generator_instance = TemplateGenerator()
    return _generator_instance
