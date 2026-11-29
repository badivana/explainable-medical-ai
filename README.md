# Explainable Medical AI

A chat app that screens chest X-rays for **pneumonia** and explains the
result in plain words for three audiences — **clinicians**, **patients** and
**students** — backed by cited medical evidence.

You add an X-ray to a chat. A CNN classifies it, **Grad-CAM** shows where the
model looked, a **RAG** retriever finds supporting evidence, and an **LLM**
writes an explanation for the chosen audience. Then you can ask follow-up
questions in the same chat. Every chat is saved.

> Research and teaching prototype. Not a medical device. Not for clinical
> diagnosis — always confirm results with a doctor.

## Features

- **Chat interface** — sidebar with saved chats (new, rename, delete), a
  centered composer, light and dark themes, works on phones.
- **Prediction** — ResNet18 classifier: pneumonia or normal, with confidence
  bars.
- **Explainability** — Grad-CAM heatmap with a slider to fade it over the
  X-ray, plus a plain-English description of the focus region
  (e.g. "the lower zone of the right lung field").
- **Audience-specific explanations** — Clinician, Patient or Student, picked
  in the composer. Only the audience you're viewing is written up front; the
  others are written the first time you switch to them, then saved.
- **Follow-up questions** — the LLM answers using the chat history, the
  analysis and freshly retrieved evidence.
- **Grounded in evidence** — every LLM explanation and answer must cite the
  retrieved sources (WHO, CDC, Radiopaedia, ATS/IDSA guideline, Mayo Clinic,
  the Grad-CAM paper). Answers that don't are retried once, then replaced by
  an offline template whose citations are always valid.
- **Export PDF** — download icon in the top bar prints a clean copy of the
  chat ("Save as PDF").
- **Sample X-rays** — 18 held-out images with known ground truth to try
  without uploading anything.

## How it works

```
 X-ray ──► ResNet18 classifier ──► label + confidence
                │ activations + gradients
                ▼
            Grad-CAM ──► heatmap ──► region text ("lower zone of the right lung")
                │
                ▼
      Evidence retriever (TF-IDF, or sentence-transformers if available)
                │ top cited snippets + the Grad-CAM paper
                ▼
      Explanation writer: hosted LLM (NVIDIA NIM / OpenAI / Anthropic)
                          ├─ citation check, one retry
                          └─ offline template fallback
                │
                ▼
      FastAPI /api/chats ──► SQLite (backend/data/chats.db)
                │
                ▼
      React chat UI (Vite)
```

## Quick start

You need **Python 3.12** and **Node.js 20+**.

### 1. Backend

```bash
cd backend
python -m venv .venv
# Windows (PowerShell):  .venv\Scripts\Activate.ps1
# macOS / Linux:         source .venv/bin/activate
pip install -r requirements.txt
```

Add an LLM key. Copy `backend/.env.example` to `backend/.env` and fill in
**one** provider (the file is git-ignored, so your key stays local):

```bash
# NVIDIA NIM — free tier for prototyping: https://build.nvidia.com
NVIDIA_API_KEY=nvapi-...
NVIDIA_MODEL=nvidia/nemotron-3.5-lightning-30b-a3b

# or ANTHROPIC_API_KEY=... / OPENAI_API_KEY=...
```

Without a key the app still works: explanations come from the offline
template, and follow-up questions say that no LLM is configured.

Start the API:

```bash
uvicorn app.main:app --port 8000
```

`GET http://localhost:8000/api/health` shows which explanation backend is
active.

### 2. Frontend

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:5173. The frontend talks to `http://localhost:8000`
by default; set `VITE_API_BASE` in `frontend/.env` to change that
(see `frontend/.env.example`).

### 3. Use it

1. Click a sample X-ray, or press **+** in the composer to upload your own.
2. Read the prediction, drag the heatmap slider, and read the explanation.
3. Switch **Clinician / Patient / Student** in the composer.
4. Ask follow-up questions ("Why did the model focus on that region?").
5. Find old chats in the sidebar; click a chat's title to rename it.

## Project layout

```
backend/
  app/
    main.py                  FastAPI app: health, sample images, chat routes
    explain.py               classifier → Grad-CAM → retrieval → explanations
    chat/
      store.py               saved chats + messages (SQLite)
      service.py             analyse an X-ray in a chat, answer follow-ups
      routes.py              /api/chats endpoints
    models/
      classifier.py          ResNet18 definition, checkpoint loading
      gradcam.py             hand-written Grad-CAM, heatmap → region text
      inference.py           image bytes → prediction + heatmap
    rag/
      corpus/general_evidence.json   curated, cited evidence snippets
      retriever.py           TF-IDF / sentence-transformers retrieval
    llm/
      prompts.py             audience prompts, follow-up prompts, citation check
      generator.py           picks hosted LLM / local model / template
      template_generator.py  offline explanations with per-claim citations
    training/
      prepare_dataset.py     raw images → train/val/test split (grouped by case)
      import_external_dataset.py   import a larger dataset (e.g. Kaggle)
      train.py               fine-tune the classifier
    evaluate.py              accuracy, readability, citation checks
  artifacts/
    checkpoint.pt            trained model (Colab, ~3,350 images)
    training_history.json
  data/
    raw_images/              72 source images
    case_selection.json      source case (DOI/URL, note) for each image
    dataset/{train,val,test} split; test/ = sample images + evaluation set
    chats.db                 saved chats (created on first use, git-ignored)
  notebooks/train_pneumonia_classifier.ipynb   training notebook (Colab-ready)
  reports/                   evaluation reports (LLM and template)
  tests/                     unit tests
  requirements.txt
  .env.example
frontend/
  src/App.jsx  App.css  api.js  main.jsx  index.css
  index.html  package.json  vite.config.js
```

## API

| Method | Path | What it does |
|---|---|---|
| GET | `/api/health` | Status and active explanation backend |
| GET | `/api/sample-images` | List the sample X-rays |
| GET | `/api/sample-images/{label}/{file}` | One sample image |
| GET / POST | `/api/chats` | List chats / create a chat |
| GET / PATCH / DELETE | `/api/chats/{id}` | Open, rename or change audience, delete |
| POST | `/api/chats/{id}/upload` | Analyse an uploaded X-ray (multipart `file`) |
| POST | `/api/chats/{id}/sample` | Analyse a sample (`{label, filename}`) |
| POST | `/api/chats/{id}/messages` | Ask a follow-up question (`{text}`) |
| POST | `/api/chats/{id}/messages/{msg}/explanations` | Write another audience's explanation (`{audience}`) |

Interactive docs: http://localhost:8000/docs

## The model and data

**Shipped model.** `artifacts/checkpoint.pt` is a ResNet18 (ImageNet
pretrained) fine-tuned on Google Colab on 3,350 chest X-rays (1,583 normal,
1,767 pneumonia) from the Kaggle-style "Chest X-Ray Images (Pneumonia)"
dataset, with early stopping (validation accuracy 97.6%). It has never seen
any of the bundled images.

**Bundled images.** 72 real X-rays from the
[IEEE8023 COVID Chest X-ray Dataset](https://github.com/ieee8023/covid-chestxray-dataset),
which collects images from published case reports. Each image's original
case is recorded in `data/case_selection.json`. They are split into
train / val / test **by clinical case**, so one patient's images never sit
on both sides of a split; the 18 test images are the app's samples and the
evaluation set.

**Retraining.** `python -m app.training.train` refuses to overwrite the
shipped checkpoint — retraining on the 42 bundled training images gives a
much weaker model. Use `--out artifacts/small.pt` to experiment, or
`--force` to replace it.

To train on a bigger dataset:

```bash
cd backend
python -m app.training.import_external_dataset --source path/to/Chest_XRay_Datasets
python -m app.training.train --epochs 15 --force
python -m app.evaluate
```

The importer finds every folder named like "normal" or "pneumonia" at any
depth, splits train/val/test **by patient id** (`person123_…`, `IM-0123-…`),
and builds the new dataset in a side folder before swapping it in, so a
failed import never loses the old data. Or use the notebook in
`backend/notebooks/` on Colab (free GPU, early stopping, best-checkpoint
saving), then copy its checkpoint to `artifacts/checkpoint.pt`.

## Evaluation (18 held-out test images)

```bash
python -m app.evaluate                   # with the LLM  → reports/evaluation_report.json
python -m app.evaluate --template-only   # offline       → reports/evaluation_report_template.json
```

- **Accuracy: 72.2%** (13/18). Confusion matrix (rows = true,
  columns = predicted): normal [4, 2], pneumonia [3, 9]. With 18 images this
  number swings a lot with the split — treat it as a sanity check, not a
  benchmark.
- **Readability** (Flesch Reading Ease / Flesch-Kincaid grade; higher ease
  and lower grade = easier):

  | Audience  | LLM (Nemotron) | Offline template |
  |-----------|----------------|------------------|
  | Clinician | 19.3 / 16.2    | 20.8 / 16.2      |
  | Student   | 39.6 / 13.2 \* | 34.4 / 14.0      |
  | Patient   | 53.0 / 10.9    | 60.5 / 10.4      |

  The patient text is the easiest to read and the clinician text the
  hardest — evidence that the explanations really are audience-adapted.
  \*Student figure measured on 6 test images after the student prompt was
  rewritten for first-year students; it was 19.5 / 16.3 before.
- **Citations:** 265 `[n]` markers in the LLM run, 0 pointing at a source
  that wasn't retrieved; 53 of 54 explanations written by the LLM, 1 by the
  template fallback.

## Tests

```bash
cd backend
python -m unittest discover tests
```

23 tests cover the sample-image path check, Grad-CAM region text, template
wording and citations, the citation checker, the case-grouped split, the
chat store, follow-up prompt building and on-demand explanations.

## Configuration

| Variable | Where | Default | Purpose |
|---|---|---|---|
| `NVIDIA_API_KEY` / `NVIDIA_MODEL` | `backend/.env` | — / `nvidia/nemotron-3.5-lightning-30b-a3b` | NVIDIA NIM LLM |
| `ANTHROPIC_API_KEY` / `ANTHROPIC_MODEL` | `backend/.env` | — | Anthropic LLM (used first if set) |
| `OPENAI_API_KEY` / `OPENAI_MODEL` | `backend/.env` | — / `gpt-4o-mini` | OpenAI LLM |
| `EXPLAINER_USE_LOCAL_HF` / `EXPLAINER_LOCAL_MODEL` | env | `0` / `google/flan-t5-base` | Small local model instead of an API |
| `VITE_API_BASE` | `frontend/.env` | `http://localhost:8000` | Backend URL for the UI |

Provider priority: Anthropic → OpenAI → NVIDIA → local model → offline
template. The API only accepts browser requests from `localhost:5173` and
`localhost:4173`; change `allow_origins` in `app/main.py` if you serve the
UI elsewhere.

## Troubleshooting

- **Explanations say "Written by the offline template"** — the LLM call
  failed or no key is set. Check `backend/.env`, then `/api/health`.
- **NVIDIA returns 410 Gone** — the model was retired. List the models your
  key can use with `GET https://integrate.api.nvidia.com/v1/models` and set
  `NVIDIA_MODEL`.
- **`ModuleNotFoundError` after `pip install`** — the wrong virtual
  environment is active. A venv also breaks if the folder is moved or
  renamed; delete `.venv` and create it again.
- **First analysis is slow** — the model and retriever load on the first
  request (~10 s); later ones take a few seconds.
- **Clear all chat history** — stop the backend and delete
  `backend/data/chats.db`.

## Data attribution

Sample images come from the
[IEEE8023 COVID Chest X-ray Dataset](https://github.com/ieee8023/covid-chestxray-dataset)
(Cohen et al.) for research and educational use — see that repository for
license terms; `backend/data/case_selection.json` lists each image's source.
Evidence snippets in `backend/app/rag/corpus/general_evidence.json` are
original summaries written for this project, each citing its source (WHO,
CDC, Radiopaedia, Mayo Clinic, ATS/IDSA, and Selvaraju et al., *Grad-CAM*,
ICCV 2017). Check current guidance against the live sources before relying
on any of it.
