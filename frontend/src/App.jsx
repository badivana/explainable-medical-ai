import { useCallback, useEffect, useRef, useState } from "react";
import "./App.css";
import {
  analyseSample,
  analyseUpload,
  askQuestion,
  createChat,
  deleteChat,
  explainForAudience,
  fetchSampleImages,
  getChat,
  listChats,
  sampleImageUrl,
  updateChat,
} from "./api";

const AUDIENCES = [
  { id: "clinician", label: "Clinician", blurb: "Technical, evidence-linked" },
  { id: "patient", label: "Patient", blurb: "Plain language, reassuring" },
  { id: "student", label: "Student", blurb: "Step-by-step teaching" },
];

const SUGGESTIONS = [
  "Why did the model focus on that region?",
  "What does consolidation mean?",
  "How sure is this result?",
  "What should happen next?",
];

function renderInline(text) {
  // Minimal **bold** support so LLM backends that emit markdown still render cleanly.
  const parts = text.split(/(\*\*[^*]+\*\*)/g);
  return parts.map((part, i) =>
    part.startsWith("**") && part.endsWith("**") ? (
      <strong key={i}>{part.slice(2, -2)}</strong>
    ) : (
      <span key={i}>{part}</span>
    )
  );
}

// Sources aren't shown in the UI, so hide the [n] citation markers that point at them.
const stripCitations = (text) => text.replace(/\s*(\[\d+\])+/g, "");

function timeAgo(iso) {
  const s = (Date.now() - new Date(iso).getTime()) / 1000;
  if (s < 60) return "just now";
  if (s < 3600) return `${Math.floor(s / 60)} min ago`;
  if (s < 86400) return `${Math.floor(s / 3600)} h ago`;
  return new Date(iso).toLocaleDateString();
}

function ConfidenceBar({ probabilities }) {
  return (
    <div className="prob-bars">
      {Object.entries(probabilities).map(([label, value]) => (
        <div className="prob-row" key={label}>
          <span className="prob-label">{label}</span>
          <div className="prob-track">
            <div className={`prob-fill prob-fill--${label}`} style={{ width: `${Math.round(value * 100)}%` }} />
          </div>
          <span className="prob-value">{Math.round(value * 100)}%</span>
        </div>
      ))}
    </div>
  );
}

function HeatmapViewer({ original, heatmap, overlay }) {
  const [opacity, setOpacity] = useState(45);
  // Older saved analyses only have the pre-blended overlay.
  if (!original || !heatmap) return <img src={overlay} alt="Grad-CAM overlay" className="analysis-overlay" />;
  return (
    <div className="heatmap-viewer">
      <div className="heatmap-stack">
        <img src={original} alt="Chest X-ray" />
        <img src={heatmap} alt="" aria-hidden="true" className="heatmap-layer" style={{ opacity: opacity / 100 }} />
      </div>
      <label className="heatmap-slider">
        <span>X-ray</span>
        <input
          type="range"
          min="0"
          max="100"
          value={opacity}
          onChange={(e) => setOpacity(Number(e.target.value))}
          aria-label="Heatmap strength"
        />
        <span>Heatmap</span>
      </label>
    </div>
  );
}

function AnalysisCard({ result, audience, original, onNeedExplanation }) {
  const text = result.explanations?.[audience];
  const writer = result.writers?.[audience];
  const usedTemplate = writer ? writer.startsWith("template") : /fell back|^template/.test(result.generator_backend);

  useEffect(() => {
    if (text === undefined) onNeedExplanation(audience);
  }, [text, audience, onNeedExplanation]);

  return (
    <div className="analysis-card">
      <div className="analysis-top">
        <HeatmapViewer original={original} heatmap={result.heatmap_image} overlay={result.overlay_image} />
        <div className="analysis-summary">
          <div className={`prediction-badge prediction-badge--${result.label}`}>
            {result.label.toUpperCase()} &middot; {Math.round(result.confidence * 100)}% confidence
          </div>
          {result.true_label && (
            <p className="truth-line">
              Ground truth: <strong>{result.true_label}</strong>
              {result.true_label === result.label ? " ✓" : " ✗ (model was wrong)"}
            </p>
          )}
          <ConfidenceBar probabilities={result.probabilities} />
          <p className="region-line">
            Model focused on: <strong>{result.region_summary}</strong>
          </p>
        </div>
      </div>
      <div className="explanation-box">
        <h3>Explanation for: {audience}</h3>
        {text === undefined ? (
          <p className="typing">
            Writing the {audience} explanation
            <span className="dots" aria-hidden="true">
              <i />
              <i />
              <i />
            </span>
          </p>
        ) : (
          <p>{renderInline(stripCitations(text))}</p>
        )}
      </div>
      {text !== undefined && usedTemplate && (
        <p className="backend-line">
          Written by the offline template because the language model was unavailable.
        </p>
      )}
    </div>
  );
}

function Message({ message, audience, original, onNeedExplanation }) {
  const { role, kind, payload } = message;
  if (kind === "image") {
    return (
      <div className="msg msg--user">
        <div className="bubble bubble--image">
          <img src={payload.image} alt={payload.filename} />
          <span className="image-name">{payload.filename}</span>
        </div>
      </div>
    );
  }
  if (kind === "analysis") {
    return (
      <div className="msg msg--assistant">
        <AnalysisCard
          result={payload}
          audience={audience}
          original={original}
          onNeedExplanation={(aud) => onNeedExplanation(message.id, aud)}
        />
      </div>
    );
  }
  const text = role === "assistant" ? stripCitations(payload.text) : payload.text;
  return (
    <div className={`msg msg--${role}`}>
      <div className={`bubble bubble--${role} ${payload.writer === "error" ? "bubble--error" : ""}`}>
        <p>{renderInline(text)}</p>
      </div>
    </div>
  );
}

function Sidebar({ chats, activeId, onSelect, onNew, onDelete }) {
  return (
    <aside className="sidebar">
      <div className="brand">
        <span className="brand-mark">✚</span> Explainable Medical AI
      </div>
      <button className="btn btn--primary new-chat" onClick={onNew}>
        + New chat
      </button>
      <nav className="chat-list" aria-label="Saved chats">
        {chats.length === 0 && <p className="chat-list-empty">No saved chats yet.</p>}
        {chats.map((c) => (
          <div key={c.id} className={`chat-item ${c.id === activeId ? "chat-item--active" : ""}`}>
            <button className="chat-item-main" onClick={() => onSelect(c.id)} title={c.title}>
              <span className="chat-item-title">{c.title}</span>
              <span className="chat-item-time">{timeAgo(c.updated_at)}</span>
            </button>
            <button className="chat-item-delete" onClick={() => onDelete(c)} aria-label={`Delete chat ${c.title}`}>
              ✕
            </button>
          </div>
        ))}
      </nav>
      <p className="sidebar-footer">Research prototype &mdash; not for clinical diagnosis.</p>
    </aside>
  );
}

function SamplePicker({ samples, onPick, disabled }) {
  return (
    <div className="sample-grid">
      {samples.map((s) => (
        <button
          key={s.id}
          className="sample-thumb"
          onClick={() => onPick(s)}
          disabled={disabled}
          title={`${s.true_label} (ground truth)`}
        >
          <img src={sampleImageUrl(s.id)} alt={s.filename} loading="lazy" />
          <span className={`sample-tag sample-tag--${s.true_label}`}>{s.true_label}</span>
        </button>
      ))}
    </div>
  );
}

export default function App() {
  const [chats, setChats] = useState([]);
  const [chat, setChat] = useState(null); // open chat with messages; null = new, unsaved chat
  const [draftAudience, setDraftAudience] = useState("clinician");
  const [samples, setSamples] = useState([]);
  const [showSamples, setShowSamples] = useState(false);
  const [input, setInput] = useState("");
  const [pending, setPending] = useState(null); // {kind: "text"|"image", label}
  const [error, setError] = useState(null);
  const [editingTitle, setEditingTitle] = useState(null);
  const fileInputRef = useRef(null);
  const endRef = useRef(null);
  const writing = useRef(new Set()); // "chatId:messageId:audience" explanations being written

  const audience = chat ? chat.audience : draftAudience;
  const busy = pending !== null;
  const hasImage = chat?.messages.some((m) => m.kind === "analysis");

  useEffect(() => {
    listChats().then(setChats).catch((e) => setError(e.message));
    fetchSampleImages().then(setSamples).catch((e) => setError(e.message));
  }, []);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [chat?.messages.length, pending]);

  const refreshList = () => listChats().then(setChats);

  async function openChat(id) {
    if (busy) return;
    setError(null);
    setShowSamples(false);
    try {
      setChat(await getChat(id));
    } catch (e) {
      setError(e.message);
    }
  }

  function newChat() {
    if (busy) return;
    setChat(null);
    setInput("");
    setError(null);
    setShowSamples(false);
  }

  async function removeChat(c) {
    if (!window.confirm(`Delete "${c.title}"? This can't be undone.`)) return;
    try {
      await deleteChat(c.id);
      if (chat?.id === c.id) setChat(null);
      await refreshList();
    } catch (e) {
      setError(e.message);
    }
  }

  // Runs `action(chatId)` against the open chat, creating it first if this is a new chat.
  async function inChat(pendingState, action) {
    setError(null);
    setPending(pendingState);
    try {
      const target = chat ?? { ...(await createChat(draftAudience)), messages: [] };
      if (!chat) setChat(target);
      const added = await action(target.id);
      setChat({ ...target, messages: [...target.messages, ...added] });
      const fresh = await getChat(target.id); // pick up the auto-title
      setChat(fresh);
      await refreshList();
    } catch (e) {
      setError(e.message);
    } finally {
      setPending(null);
    }
  }

  function send(text) {
    const question = (text ?? input).trim();
    if (!question || busy) return;
    setInput("");
    inChat({ kind: "text", label: question }, (id) => askQuestion(id, question));
  }

  function pickSample(sample) {
    setShowSamples(false);
    inChat({ kind: "image", label: sample.filename }, (id) => analyseSample(id, sample.true_label, sample.filename));
  }

  function pickFile(file) {
    if (!file) return;
    inChat({ kind: "image", label: file.name }, (id) => analyseUpload(id, file));
  }

  // Explanations for other audiences are written the first time they're viewed.
  const needExplanation = useCallback(async (chatId, messageId, aud) => {
    const key = `${chatId}:${messageId}:${aud}`;
    if (writing.current.has(key)) return;
    writing.current.add(key);
    try {
      const updated = await explainForAudience(chatId, messageId, aud);
      setChat((c) =>
        c && c.id === chatId ? { ...c, messages: c.messages.map((m) => (m.id === updated.id ? updated : m)) } : c
      );
    } catch (e) {
      // Show the failure in the card (not saved) so the effect doesn't retry in a loop;
      // reopening the chat tries again.
      const note = `Couldn't write this explanation (${e.message}). Reopen the chat to try again.`;
      setChat((c) =>
        c && c.id === chatId
          ? {
              ...c,
              messages: c.messages.map((m) =>
                m.id === messageId
                  ? { ...m, payload: { ...m.payload, explanations: { ...m.payload.explanations, [aud]: note } } }
                  : m
              ),
            }
          : c
      );
    } finally {
      writing.current.delete(key);
    }
  }, []);

  async function setAudience(id) {
    if (!chat) return setDraftAudience(id);
    setChat({ ...chat, audience: id });
    try {
      await updateChat(chat.id, { audience: id });
    } catch (e) {
      setError(e.message);
    }
  }

  async function saveTitle() {
    const title = editingTitle?.trim();
    setEditingTitle(null);
    if (!chat || !title || title === chat.title) return;
    try {
      setChat({ ...chat, title });
      await updateChat(chat.id, { title });
      await refreshList();
    } catch (e) {
      setError(e.message);
    }
  }

  return (
    <div className="layout">
      <Sidebar chats={chats} activeId={chat?.id} onSelect={openChat} onNew={newChat} onDelete={removeChat} />

      <main className="chat">
        <header className="chat-header">
          {editingTitle !== null ? (
            <input
              className="title-input"
              autoFocus
              value={editingTitle}
              maxLength={60}
              onChange={(e) => setEditingTitle(e.target.value)}
              onBlur={saveTitle}
              onKeyDown={(e) => {
                if (e.key === "Enter") saveTitle();
                if (e.key === "Escape") setEditingTitle(null);
              }}
            />
          ) : (
            <h1
              className="chat-title"
              title={chat ? "Click to rename" : undefined}
              onClick={() => chat && setEditingTitle(chat.title)}
            >
              {chat ? chat.title : "New chat"}
            </h1>
          )}
          <div className="header-actions">
          {chat?.messages.length > 0 && (
            <button className="btn btn--secondary export-btn" onClick={() => window.print()} title="Save this chat as a PDF">
              Export PDF
            </button>
          )}
          <div className="audience-switch" role="radiogroup" aria-label="Explain for">
            {AUDIENCES.map((a) => (
              <button
                key={a.id}
                role="radio"
                aria-checked={audience === a.id}
                className={`audience-pill ${audience === a.id ? "audience-pill--active" : ""}`}
                onClick={() => setAudience(a.id)}
                title={a.blurb}
              >
                {a.label}
              </button>
            ))}
          </div>
          </div>
        </header>
        {chat && (
          <div className="print-header">
            <strong>Explainable Medical AI — {chat.title}</strong>
            <span>
              Exported {new Date().toLocaleString()} · explanations for: {audience} · research prototype, not a
              medical diagnosis
            </span>
          </div>
        )}

        <section className="thread">
          {!chat?.messages.length && !pending && (
            <div className="welcome">
              <h2>Chest X-ray pneumonia screening</h2>
              <p>
                Attach an X-ray to get a prediction, a Grad-CAM heatmap and an explanation with cited evidence, then
                ask follow-up questions. Every chat is saved.
              </p>
              <SamplePicker samples={samples} onPick={pickSample} disabled={busy} />
              <button className="btn btn--secondary" onClick={() => fileInputRef.current?.click()} disabled={busy}>
                Upload your own X-ray
              </button>
            </div>
          )}

          {chat?.messages.map((m, i) => (
            <Message
              key={m.id}
              message={m}
              audience={audience}
              original={chat.messages[i - 1]?.kind === "image" ? chat.messages[i - 1].payload.image : null}
              onNeedExplanation={(messageId, aud) => needExplanation(chat.id, messageId, aud)}
            />
          ))}

          {pending && (
            <>
              <div className="msg msg--user">
                <div className="bubble bubble--user bubble--pending">
                  <p>{pending.kind === "image" ? `📎 ${pending.label}` : pending.label}</p>
                </div>
              </div>
              <div className="msg msg--assistant">
                <div className="bubble bubble--assistant typing">
                  {pending.kind === "image" ? "Running model, Grad-CAM and retrieval" : "Thinking"}
                  <span className="dots" aria-hidden="true">
                    <i />
                    <i />
                    <i />
                  </span>
                </div>
              </div>
            </>
          )}
          {error && <div className="error-banner">{error}</div>}
          <div ref={endRef} />
        </section>

        <footer className="composer-wrap">
          {showSamples && samples.length > 0 && (
            <div className="sample-tray">
              <SamplePicker samples={samples} onPick={pickSample} disabled={busy} />
            </div>
          )}
          {hasImage && !busy && (
            <div className="suggestions">
              {SUGGESTIONS.map((s) => (
                <button key={s} className="suggestion" onClick={() => send(s)}>
                  {s}
                </button>
              ))}
            </div>
          )}
          <form
            className="composer"
            onSubmit={(e) => {
              e.preventDefault();
              send();
            }}
          >
            <button
              type="button"
              className="icon-btn"
              onClick={() => fileInputRef.current?.click()}
              disabled={busy}
              title="Upload an X-ray"
              aria-label="Upload an X-ray"
            >
              📎
            </button>
            <button
              type="button"
              className={`icon-btn ${showSamples ? "icon-btn--active" : ""}`}
              onClick={() => setShowSamples((v) => !v)}
              disabled={busy}
              title="Pick a sample X-ray"
              aria-label="Pick a sample X-ray"
            >
              🩻
            </button>
            <textarea
              rows={1}
              value={input}
              placeholder={hasImage ? "Ask about this result…" : "Ask a question, or attach an X-ray first…"}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  send();
                }
              }}
              disabled={busy}
              maxLength={2000}
            />
            <button type="submit" className="btn btn--primary send-btn" disabled={busy || !input.trim()}>
              Send
            </button>
          </form>
          <input
            ref={fileInputRef}
            type="file"
            accept="image/*"
            hidden
            onChange={(e) => {
              pickFile(e.target.files[0]);
              e.target.value = "";
            }}
          />
        </footer>
      </main>
    </div>
  );
}
