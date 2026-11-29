# Explainable Medical AI

Audience-specific explanations of a chest X-ray pneumonia classifier — for
**clinicians**, **patients**, and **students** — grounded in cited medical
evidence, built with an explainability (Grad-CAM) layer, a RAG evidence
retriever, and an LLM-based explanation layer.

> Research/educational prototype. Not a medical device. Not for clinical
> diagnostic use.

## What it does

1. You give it a chest X-ray image.
2. A CNN classifier (ResNet18, fine-tuned) predicts **pneumonia** or
   **normal**, with a confidence score.
3. **Grad-CAM** highlights which region of the image drove that prediction,
   and a rule-based summarizer turns the heatmap into a plain-English
   region description (e.g. "the lower zone of the right lung field").
4. A **RAG retriever** pulls the most relevant snippets from a small corpus
   of real, cited medical sources (WHO, CDC, Radiopaedia, an ATS/IDSA
   clinical guideline, Mayo Clinic, plus the Grad-CAM paper itself).
5. An **LLM explanation layer** turns (prediction + confidence + region +
   retrieved evidence) into three different explanations of the *same*
   result — one for a clinician, one for a patient, one for a student —
   each only allowed to cite the evidence it was actually given.
6. A React UI ties it together: pick an X-ray, pick an audience, see the
   prediction, the Grad-CAM overlay, the explanation, and the references.

## Why the pieces are built the way they are

**Dataset.** This repo ships with a small (~73 image) *real* dataset: a
hand-picked subset of the [IEEE8023 COVID Chest X-ray
Dataset](https://github.com/ieee8023/covid-chestxray-dataset), which
aggregates chest radiographs from published clinical case reports. Every
image's original case (DOI/URL, and a clinical note) is preserved in
`backend/data/case_selection.json`, so you can show *"this training example
came from this real published case"* in your report/viva — a nice concrete
example of provenance and evidence-citing in its own right.

**This is a small dataset on purpose, and it is not enough to be
clinically reliable.** It's enough to exercise the whole pipeline
end-to-end (train → predict → explain → cite → serve → display) quickly and
fully offline. For a stronger result, retrain on the full [Kaggle "Chest
X-Ray Images (Pneumonia)"
dataset](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)
(~5,800 images) — see "Using a bigger dataset" below. This is a one-line
swap, not a rewrite.

**The classifier trains from a random initialization**, not ImageNet
pretrained weights, because this project was built in a network-restricted
environment that couldn't reach `download.pytorch.org`. On your own
machine (with normal internet access), `app/models/classifier.py` will
automatically use ImageNet-pretrained weights instead — just re-run
training there for a real accuracy boost.

**A Grad-CAM finding worth keeping in your report:** on a few validation
images, the heatmap lit up near image borders/watermark text rather than
the lung fields. That's not a bug to hide — it's the explainability layer
doing exactly its job: exposing that a model trained on very little data
can latch onto shortcuts (borders, annotation marks) instead of real
pathology. `app/rag/corpus/general_evidence.json` even has an evidence
snippet about this (`xai-clinical-trust`) that the "student" explanation
cites. This is genuinely one of the more interesting things to discuss in
a viva about *why* explainability matters clinically.

**The LLM layer defaults to a fully offline, deterministic template
generator** (`app/llm/template_generator.py`) — no API key, no model
download, because (again) this was built somewhere that couldn't reach an
LLM API or Hugging Face Hub. It follows the exact same audience-specific
prompting logic (`app/llm/prompts.py`) that a real LLM backend would use,
and is what makes the demo reproducible for anyone grading it, with no
setup. Swap in a real LLM (recommended for your final submission — see
below) by setting one environment variable.

**The RAG retriever defaults to TF-IDF** (`scikit-learn`, fully offline)
instead of a neural embedding model, for the same reason — no reachable
model hub. It automatically upgrades to `sentence-transformers` embeddings
if that package is installed *and* its model can be downloaded, with zero
code changes needed elsewhere.

## Architecture

```
                       ┌─────────────────────┐
   X-ray image  ─────► │  ResNet18 classifier │──► label + confidence
                       └──────────┬───────────┘
                                  │ activations + gradients
                                  ▼
                       ┌─────────────────────┐
                       │      Grad-CAM        │──► heatmap → region text
                       └──────────┬───────────┘
                                  │ (label, region text)
                                  ▼
                       ┌─────────────────────┐
                       │   Evidence retriever  │──► top-k cited snippets
                       │  (TF-IDF / embeddings)│    (WHO, CDC, Radiopaedia…)
                       └──────────┬───────────┘
                                  │ (label, confidence, region, evidence)
                                  ▼
                       ┌─────────────────────┐
                       │  Explanation backend  │──► 3 audience-specific
                       │ template / local LLM /│    explanations, each with
                       │   hosted LLM API      │    [n] citation markers
                       └──────────┬───────────┘
                                  ▼
                         FastAPI  /api/chats  (saved in SQLite)
                                  │
                                  ▼
                          React chat UI (Vite)
```

## Project layout

```
backend/
  app/
    main.py                 FastAPI app (routes)
    explain.py               ties everything together for one request
    models/
      classifier.py          ResNet18 model definition
      gradcam.py              hand-written Grad-CAM + heatmap → text
      inference.py            image bytes -> prediction + overlay
    training/
      prepare_dataset.py      raw case images -> train/val/test split (grouped by clinical case)
      import_external_dataset.py   pull in a bigger dataset (e.g. Kaggle)
      train.py                fine-tunes the classifier
    rag/
      corpus/general_evidence.json   curated, cited evidence snippets
      retriever.py             TF-IDF (or embeddings) retrieval
    llm/
      prompts.py               audience-specific system/user prompts
      template_generator.py    offline deterministic generator
      generator.py              backend selector: hosted API / local HF / template
    chat/
      store.py                 saved chats + messages (SQLite: data/chats.db)
      service.py               attach an X-ray to a chat / answer a follow-up question
      routes.py                /api/chats endpoints
    evaluate.py               classifier metrics + readability + citation-grounding check
  data/
    raw_images/               the ~73 source images
    case_selection.json       per-image real citation (DOI/URL/clinical note)
    chats.db                  saved chats (created on first use, git-ignored)
    dataset/                  train/val/test split (generated by prepare_dataset.py;
                              test/ = demo images + evaluation set)
  artifacts/
    checkpoint.pt             trained model weights (written by train.py)
    training_history.json     per-epoch loss/accuracy
  notebooks/train_pneumonia_classifier.ipynb   one-notebook version of training
  reports/evaluation_report.json            evaluate.py with the LLM
  reports/evaluation_report_template.json   evaluate.py --template-only
  tests/test_core.py          unit tests for the risky logic
  requirements.txt
  .env.example                LLM API key settings (copy to .env)
frontend/
  src/App.jsx, App.css, api.js, main.jsx, index.css
  public/favicon.svg
  (Vite + React, no extra UI framework)
```

## Running it

### Backend

```bash
cd backend
python3 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# artifacts/checkpoint.pt (trained on Colab, ~3,350 images) and the
# train/val/test split are included. To rebuild the split from raw_images/:
python app/training/prepare_dataset.py     # a few seconds

python -m unittest discover tests          # optional: unit tests
python -m app.evaluate                     # optional: metrics on the test split (uses the LLM)
python -m app.evaluate --template-only     # optional: same, offline, no API calls
uvicorn app.main:app --reload --port 8000
```

`python -m app.training.train` refuses to overwrite the shipped checkpoint:
retraining on the ~42 bundled training images gives a much weaker model.
Use `--out artifacts/small.pt` to experiment, or `--force` to replace it.

### Frontend

```bash
cd frontend
npm install
cp .env.example .env      # VITE_API_BASE=http://localhost:8000
npm run dev
```

Open the printed local URL. It's a chat: click a sample X-ray (or upload
your own) and you get the prediction, Grad-CAM overlay and the
audience-specific explanation with citations. Then ask follow-up questions
("why that region?", "what does consolidation mean?") — the LLM answers
using the analysis plus freshly retrieved evidence, and must cite at least
one source. Switch Clinician / Patient / Student at the top of a chat.

Only the explanation for the audience you're viewing is written when an
X-ray is attached (one LLM call instead of three, ~7 s instead of ~17 s);
switching audience writes that one on first view and saves it. Drag the
slider under the image to fade the Grad-CAM heatmap in and out over the
X-ray. **Export PDF** (top right) opens the print dialog with a clean,
light-themed copy of the chat — choose "Save as PDF".

Every chat is saved in `backend/data/chats.db` (SQLite) and listed in the
sidebar: **+ New chat** starts another, click a title to rename it, ✕
deletes it. Delete `chats.db` to clear all history. Follow-up questions
need an LLM (`.env`); with only the offline template, the chat says so.

## Upgrading past the offline defaults

**Use a real LLM for explanations** (recommended before submitting/demoing
for a grade — the writing quality is noticeably better than the template):

```bash
export ANTHROPIC_API_KEY=sk-ant-...      # or OPENAI_API_KEY=sk-... or NVIDIA_API_KEY=nvapi-...
uvicorn app.main:app --reload --port 8000
```
`app/llm/generator.py` auto-detects the key and switches backends; nothing
else changes. `/api/health` reports which backend is active.

**This repo ships with a `backend/.env` already set to use [NVIDIA
NIM](https://build.nvidia.com)** (`nvidia/nemotron-3.5-lightning-30b-a3b`, NIM's free
tier for prototyping) — `python-dotenv` loads it automatically, so the app
uses a real LLM the moment you run it, no setup needed. NIM is
OpenAI-compatible, so it reuses the same request path as the OpenAI
backend in `generator.py`, just pointed at
`https://integrate.api.nvidia.com/v1/chat/completions`. This key is a free
developer key meant for prototyping only (undisclosed, model-specific rate
limits) — swap it for your own if you hit limits or want a different model
(edit `NVIDIA_MODEL` in `.env`), and don't rely on it for anything beyond
coursework demos.

If a hosted API call fails for any reason (rate limit, network hiccup, bad
key) `app/explain.py` catches it per-audience and falls back to the offline
template generator for that explanation rather than failing the whole
request — `generator_backend` in the API response says when that happened.

To use a small **local** open-source model instead of a hosted API:
```bash
export EXPLAINER_USE_LOCAL_HF=1
export EXPLAINER_LOCAL_MODEL=google/flan-t5-base   # or another seq2seq/causal LM
```

**One-notebook version of all of this.** `backend/notebooks/train_pneumonia_classifier.ipynb`
does the download, the flexible dataset walking, training, and saving in
one place — with two upgrades over the CLI scripts: **early stopping** on
validation loss (so you can set a generous epoch budget, e.g. 60, without
babysitting it or overfitting) and **best-checkpoint saving** (it keeps
the weights from whichever epoch had the lowest val loss, not just the
last one). It writes a checkpoint in the exact format the FastAPI app
expects — copy it to `artifacts/checkpoint.pt` and restart the backend,
no other changes needed. Run it with `jupyter notebook` (`pip install
jupyter` first) from inside `backend/`, or upload it to Google Colab if
you want a free GPU. I ran it end-to-end against the small bundled dataset to
confirm the whole pipeline (download→split→train→early-stop→save→evaluate)
works and produces a backend-compatible checkpoint. It has since been run for
real on **Google Colab** (free GPU) against the full dataset from the
Google-Drive link (see "Using a bigger dataset" above) — 1,583 normal +
1,767 pneumonia images (3,350 total) — with early stopping and
best-checkpoint saving. That Colab-trained checkpoint is what's currently in
`artifacts/checkpoint.pt` and backing the live app; the small bundled
73-image set above is only used as the fixed demo/evaluation split, not for
this training run.

**Using a bigger dataset via the command-line scripts instead.**
`app/training/import_external_dataset.py`,
handles this — point it at any extracted chest X-ray dataset folder (the
classic Kaggle "Chest X-Ray Images (Pneumonia)" layout, a Google-Drive
mirror of it, or similar) and it will:

```bash
# on your own machine, where Google Drive/Kaggle are reachable (this
# sandbox's network couldn't reach either to test this end-to-end):
pip install gdown
python -c "
import gdown
gdown.download('https://drive.google.com/uc?id=1d6G2RkXVNnMBJTO-QWCx6QZ2bMElMqgu', 'Chest_XRay_Datasets.zip', quiet=False)
"
unzip Chest_XRay_Datasets.zip -d Chest_XRay_Datasets

cd backend
python -m app.training.import_external_dataset --source ../Chest_XRay_Datasets
python -m app.training.train --epochs 15 --force
python -m app.evaluate
```

It walks the *whole* extracted tree (not assuming one fixed folder shape),
finds every directory whose name contains "normal" or "pneumonia"
case-insensitively at any depth (so `train/NORMAL/`, `test/PNEUMONIA/`,
even a nested `PNEUMONIA/bacteria/` all get picked up correctly), pools
every image across the original train/test/val split, and does its own
train/val/test split grouped by patient id (`person123_…`, `IM-0123-…`),
so one patient's X-rays never land on both sides of the split — the original Kaggle "val" folder is famously
only 16 images, too small to trust on its own. Pass `--max_per_class N` if
you want to cap dataset size to keep CPU training time down. The new
dataset is built in a side folder and swapped in only once every file is
copied, so a bad `--source` or a crash never loses the old one. It
replaces `backend/data/dataset/`; nothing else in the pipeline
(training, Grad-CAM, RAG, the API, the UI) needs to change. Tested against
a synthetic replica of the classic folder layout — verify the printed
before/after counts look right for your actual download, since the exact
contents of a given Drive/Kaggle mirror can vary.

Note: `backend/data/case_selection.json` (the real per-image DOI/URL
citations shown under "Source of this training image" in the UI) still
refers to the original small bundled dataset — a bigger, non-cited dataset
won't have that same provenance metadata, so that UI panel just won't
appear for images that aren't in the original set. The RAG evidence corpus
(`general_evidence.json`) is unaffected either way.

**Training on a MacBook (Apple Silicon).** `app/models/classifier.py` now
auto-detects and uses the M-series GPU (MPS backend) if available,
falling back to CPU otherwise — no config needed, `train.py` prints which
device it picked. If you hit an MPS-specific error (a handful of ops still
have rough edges on some PyTorch versions), force CPU with
`PYTORCH_ENABLE_MPS_FALLBACK=1` or by editing `get_best_device()` in
`classifier.py` to always return `"cpu"`.

**Better retrieval.** `pip install sentence-transformers` is already in
requirements.txt; if your machine can reach Hugging Face Hub, the retriever
will automatically switch from TF-IDF to `all-MiniLM-L6-v2` embeddings.

## Evaluation results (18 held-out test images)

From `python -m app.evaluate` (written to `reports/evaluation_report.json`;
`--template-only` writes `reports/evaluation_report_template.json`). The test
split is the 18 bundled images in `data/dataset/test/` (6 normal, 12
pneumonia), split by clinical case so no patient appears in two splits. The
shipped checkpoint was trained on Colab on a different dataset and has never
seen any bundled image.

- **Classifier accuracy:** 72.2% (13/18). Confusion matrix (rows = true,
  cols = predicted): normal [4, 2], pneumonia [3, 9]. With only 18 images
  this number moves a lot with the split (an earlier 14-image subset gave
  85.7%), so treat it as a sanity check, not a benchmark.
- **Readability by audience** (Flesch Reading Ease / Flesch-Kincaid Grade —
  higher ease and lower grade = easier to read):

  | Audience  | LLM (Nemotron) | Offline template |
  |-----------|----------------|------------------|
  | Clinician | 19.3 / 16.2    | 20.8 / 16.2      |
  | Student   | 19.5 / 16.3    | 34.4 / 14.0      |
  | Patient   | 53.0 / 10.9    | 60.5 / 10.4      |

  The patient text is clearly the easiest to read with either writer, which
  is the quantitative evidence that the explanations are audience-adapted.
  The LLM's student text was as dense as its clinician text in this run, so
  the student prompt was rewritten for a first-year student (short
  sentences, every term defined). On 6 test images that moved it from
  ease 19.5 / grade 16.3 to **ease 39.6 / grade 13.2**, between clinician
  and patient as intended (re-run `python -m app.evaluate` for full numbers).
- **Who wrote the explanations:** 53 of 54 by the LLM, 1 by the template
  fallback (the LLM answer failed the citation check after one retry).
- **Citation validity:** 265 `[n]` markers, 0 pointing at a source that
  wasn't retrieved. Every LLM explanation is also required to cite at least
  two different sources (see `citation_problem()` in `app/llm/prompts.py`).
  This checks that each marker exists, not that the source supports the
  sentence — the template generator handles that by citing per claim.

## Troubleshooting (macOS)

A few gotchas that came up while setting this up on a Mac — worth
checking first if something that "should" work doesn't:

- **`ModuleNotFoundError` right after a successful `pip install`** almost
  always means the wrong virtualenv is active, not a broken install. Run
  `echo $VIRTUAL_ENV` and `which python3` — both should point inside
  *this* project's `backend/.venv`, not a global Python or a venv from a
  different/renamed copy of the folder.
- **A venv silently breaks if the project folder is renamed or moved**
  (it bakes in absolute paths at creation time). If that happened, delete
  and recreate it: `rm -rf .venv && python3 -m venv .venv`.
- **`uvicorn app.main:app --reload` can escape the venv** on some macOS
  Python.org builds — its reload watcher spawns a subprocess via
  `multiprocessing` that doesn't always inherit the active venv, which can
  surface as a `PIL`/`torch` import error that only happens with `--reload`
  on. If you hit that, drop the flag: `uvicorn app.main:app --port 8000`.
- **There's no bare `python` on some systems** — use `python3`
  throughout (as this README does).
- **`cd "~/some/path"` doesn't expand `~` inside double quotes in zsh.**
  Use `cd ~/some/path` (no quotes) or `cd "$HOME/some/path"`.

## Data attribution & licensing

Demo images are sourced from the [IEEE8023 COVID Chest X-ray
Dataset](https://github.com/ieee8023/covid-chestxray-dataset) (Cohen et
al.), aggregating radiographs from published clinical case reports for
research/educational use — see that repository for its license terms and
per-image source citations. `backend/data/case_selection.json` records the
original DOI/URL for every bundled image. General evidence snippets in
`backend/app/rag/corpus/general_evidence.json` are original summaries
written for this project, each citing its real source (WHO, CDC,
Radiopaedia, Mayo Clinic, ATS/IDSA, and the Grad-CAM paper by Selvaraju et
al., ICCV 2017) — verify current guidance against the live sources before
using this for anything beyond a coursework demo.
