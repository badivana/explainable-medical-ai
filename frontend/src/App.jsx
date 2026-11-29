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

const APP_NAME = "Explainable Medical AI";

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

/* ---------------------------------------------------------------- icons */

const Icon = ({ d, size = 18, ...rest }) => (
  <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8"
    strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" {...rest}>
    {d}
  </svg>
);
const IconPlus = (p) => <Icon {...p} d={<path d="M12 5v14M5 12h14" />} />;
const IconArrowUp = (p) => <Icon {...p} d={<path d="M12 19V5M5 12l7-7 7 7" />} />;
const IconSidebar = (p) => (
  <Icon {...p} d={<><rect x="3" y="4" width="18" height="16" rx="3" /><path d="M9 4v16" /></>} />
);
const IconCopy = (p) => (
  <Icon {...p} d={<><rect x="9" y="9" width="11" height="11" rx="2" /><path d="M5 15V6a2 2 0 0 1 2-2h9" /></>} />
);
const IconCheck = (p) => <Icon {...p} d={<path d="M5 12.5l4.5 4.5L19 7.5" />} />;
const IconTrash = (p) => (
  <Icon {...p} d={<path d="M4 7h16M9 7V4.5h6V7M6.5 7l1 13h9l1-13" />} />
);
const IconDownload = (p) => <Icon {...p} d={<path d="M12 4v11M7 10.5l5 5 5-5M5 20h14" />} />;
const IconChevron = (p) => <Icon {...p} d={<path d="M7 10l5 5 5-5" />} />;
const IconUpload = (p) => <Icon {...p} d={<path d="M12 16V4M7 8.5l5-5 5 5M5 20h14" />} />;
const IconImages = (p) => (
  <Icon {...p} d={<><rect x="3" y="5" width="18" height="14" rx="2" /><path d="M3 16l5-5 4 4 3-3 6 6" /></>} />
);
const LogoMark = () => (
  <svg width="22" height="22" viewBox="0 0 24 24" aria-hidden="true" className="logo-mark">
    <rect x="9" y="3" width="6" height="18" rx="2" />
    <rect x="3" y="9" width="18" height="6" rx="2" />
  </svg>
);

/* ---------------------------------------------------------------- helpers */

// Sources aren't shown in the UI, so hide the [n] citation markers that point at them.
const stripCitations = (text) => text.replace(/\s*(\[\d+\])+/g, "");

function renderInline(text) {
  // Minimal **bold** support so LLM backends that emit markdown still render cleanly.
  return text.split(/(\*\*[^*]+\*\*)/g).map((part, i) =>
    part.startsWith("**") && part.endsWith("**") ? <strong key={i}>{part.slice(2, -2)}</strong> : <span key={i}>{part}</span>
  );
}

function greeting() {
  const h = new Date().getHours();
  return h < 12 ? "Good morning" : h < 18 ? "Good afternoon" : "Good evening";
}

function useClickOutside(ref, onOutside, active) {
  useEffect(() => {
    if (!active) return;
    const handler = (e) => ref.current && !ref.current.contains(e.target) && onOutside();
    document.addEventListener("mousedown", handler);
    return () => document.removeEventListener("mousedown", handler);
  }, [ref, onOutside, active]);
}

/* ---------------------------------------------------------------- analysis */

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
        <input type="range" min="0" max="100" value={opacity} aria-label="Heatmap strength"
          onChange={(e) => setOpacity(Number(e.target.value))} />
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
    <div className="analysis">
      <div className="analysis-card">
        <HeatmapViewer original={original} heatmap={result.heatmap_image} overlay={result.overlay_image} />
        <div className="analysis-summary">
          <div className={`prediction-badge prediction-badge--${result.label}`}>
            {result.label === "pneumonia" ? "Pneumonia" : "Normal"} · {Math.round(result.confidence * 100)}%
          </div>
          {result.true_label && (
            <p className="truth-line">
              Ground truth: {result.true_label}
              {result.true_label === result.label ? " — model correct" : " — model was wrong"}
            </p>
          )}
          <ConfidenceBar probabilities={result.probabilities} />
          <p className="region-line">
            Focus: <span>{result.region_summary}</span>
          </p>
        </div>
      </div>
      {text === undefined ? (
        <Thinking label={`Writing the ${audience} explanation`} />
      ) : (
        <AssistantText text={text} note={usedTemplate ? "Written by the offline template because the language model was unavailable." : null} />
      )}
    </div>
  );
}

/* ---------------------------------------------------------------- messages */

function CopyButton({ text }) {
  const [copied, setCopied] = useState(false);
  return (
    <button
      className="msg-action"
      aria-label="Copy"
      title="Copy"
      onClick={async () => {
        await navigator.clipboard.writeText(text);
        setCopied(true);
        setTimeout(() => setCopied(false), 1500);
      }}
    >
      {copied ? <IconCheck size={15} /> : <IconCopy size={15} />}
    </button>
  );
}

function AssistantText({ text, note, error }) {
  const clean = stripCitations(text);
  return (
    <div className={`assistant ${error ? "assistant--error" : ""}`}>
      <div className="assistant-text">
        {clean.split(/\n{2,}/).map((para, i) => (
          <p key={i}>{renderInline(para)}</p>
        ))}
      </div>
      {note && <p className="assistant-note">{note}</p>}
      <div className="msg-actions">
        <CopyButton text={clean} />
      </div>
    </div>
  );
}

function Thinking({ label }) {
  return (
    <div className="thinking" role="status">
      <span className="thinking-dot" aria-hidden="true" />
      {label}
    </div>
  );
}

function Message({ message, audience, original, onNeedExplanation }) {
  const { role, kind, payload } = message;
  if (kind === "image") {
    return (
      <div className="user-row">
        <figure className="user-image">
          <img src={payload.image} alt={payload.filename} />
          <figcaption>{payload.filename}</figcaption>
        </figure>
      </div>
    );
  }
  if (kind === "analysis") {
    return (
      <AnalysisCard result={payload} audience={audience} original={original}
        onNeedExplanation={(aud) => onNeedExplanation(message.id, aud)} />
    );
  }
  if (role === "user") {
    return (
      <div className="user-row">
        <div className="user-bubble">{payload.text}</div>
      </div>
    );
  }
  return <AssistantText text={payload.text} error={payload.writer === "error"} />;
}

/* ---------------------------------------------------------------- chrome */

function Sidebar({ open, onToggle, chats, activeId, onSelect, onNew, onDelete }) {
  return (
    <>
      <aside className={`sidebar ${open ? "sidebar--open" : "sidebar--closed"}`} aria-label="Chats">
        <div className="sidebar-top">
          {open && <span className="sidebar-name">{APP_NAME}</span>}
          <button className="icon-btn" onClick={onToggle} aria-label={open ? "Close sidebar" : "Open sidebar"}
            title={open ? "Close sidebar" : "Open sidebar"}>
            <IconSidebar />
          </button>
        </div>

        <button className="new-chat" onClick={onNew} title="New chat">
          <span className="new-chat-icon"><IconPlus size={16} /></span>
          {open && <span>New chat</span>}
        </button>

        {open && (
          <>
            <p className="sidebar-label">Recents</p>
            <nav className="chat-list">
              {chats.length === 0 && <p className="chat-list-empty">Your chats will appear here.</p>}
              {chats.map((c) => (
                <div key={c.id} className={`chat-item ${c.id === activeId ? "chat-item--active" : ""}`}>
                  <button className="chat-item-main" onClick={() => onSelect(c.id)} title={c.title}>
                    {c.title}
                  </button>
                  <button className="chat-item-delete" onClick={() => onDelete(c)} aria-label={`Delete chat ${c.title}`}
                    title="Delete">
                    <IconTrash size={15} />
                  </button>
                </div>
              ))}
            </nav>
            <p className="sidebar-footer">Research prototype — not for clinical diagnosis.</p>
          </>
        )}
      </aside>
      {open && <div className="sidebar-scrim" onClick={onToggle} aria-hidden="true" />}
    </>
  );
}

function AudiencePicker({ value, onChange, disabled }) {
  const [open, setOpen] = useState(false);
  const ref = useRef(null);
  const close = useCallback(() => setOpen(false), []);
  useClickOutside(ref, close, open);
  const current = AUDIENCES.find((a) => a.id === value);
  return (
    <div className="picker" ref={ref}>
      <button type="button" className="picker-btn" onClick={() => setOpen((v) => !v)} disabled={disabled}
        aria-haspopup="listbox" aria-expanded={open}>
        {current.label} <IconChevron size={14} />
      </button>
      {open && (
        <ul className="menu menu--up-right" role="listbox" aria-label="Explain for">
          {AUDIENCES.map((a) => (
            <li key={a.id}>
              <button type="button" role="option" aria-selected={a.id === value} className="menu-item"
                onClick={() => { onChange(a.id); setOpen(false); }}>
                <span className="menu-item-text">
                  <span>{a.label}</span>
                  <small>{a.blurb}</small>
                </span>
                {a.id === value && <IconCheck size={16} />}
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

function AttachMenu({ onUpload, onSamples, disabled }) {
  const [open, setOpen] = useState(false);
  const ref = useRef(null);
  const close = useCallback(() => setOpen(false), []);
  useClickOutside(ref, close, open);
  return (
    <div className="picker" ref={ref}>
      <button type="button" className="icon-btn icon-btn--bordered" onClick={() => setOpen((v) => !v)}
        disabled={disabled} aria-label="Add an X-ray" title="Add an X-ray" aria-expanded={open}>
        <IconPlus />
      </button>
      {open && (
        <ul className="menu menu--up-left">
          <li>
            <button type="button" className="menu-item" onClick={() => { setOpen(false); onUpload(); }}>
              <IconUpload size={16} /> <span>Upload an X-ray</span>
            </button>
          </li>
          <li>
            <button type="button" className="menu-item" onClick={() => { setOpen(false); onSamples(); }}>
              <IconImages size={16} /> <span>Choose a sample X-ray</span>
            </button>
          </li>
        </ul>
      )}
    </div>
  );
}

function SampleStrip({ samples, onPick, disabled }) {
  return (
    <div className="sample-strip">
      {samples.map((s) => (
        <button key={s.id} className="sample-thumb" onClick={() => onPick(s)} disabled={disabled}
          title={`${s.filename} — ground truth: ${s.true_label}`}>
          <img src={sampleImageUrl(s.id)} alt={s.filename} loading="lazy" />
          <span className={`sample-tag sample-tag--${s.true_label}`}>{s.true_label}</span>
        </button>
      ))}
    </div>
  );
}

function Composer({ input, setInput, onSend, busy, audience, onAudience, onUpload, onSamples, placeholder, autoFocus }) {
  const ref = useRef(null);
  useEffect(() => {
    if (autoFocus) ref.current?.focus();
  }, [autoFocus]);
  return (
    <form className="composer" onSubmit={(e) => { e.preventDefault(); onSend(); }}>
      <textarea
        ref={ref}
        rows={1}
        value={input}
        placeholder={placeholder}
        onChange={(e) => setInput(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Enter" && !e.shiftKey) {
            e.preventDefault();
            onSend();
          }
        }}
        disabled={busy}
        maxLength={2000}
        aria-label="Message"
      />
      <div className="composer-bar">
        <AttachMenu onUpload={onUpload} onSamples={onSamples} disabled={busy} />
        <div className="composer-right">
          <AudiencePicker value={audience} onChange={onAudience} disabled={busy} />
          <button type="submit" className="send-btn" disabled={busy || !input.trim()} aria-label="Send message">
            <IconArrowUp size={18} />
          </button>
        </div>
      </div>
    </form>
  );
}

/* ---------------------------------------------------------------- app */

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
  const [sidebarOpen, setSidebarOpen] = useState(() => window.innerWidth >= 900);
  const fileInputRef = useRef(null);
  const endRef = useRef(null);
  const writing = useRef(new Set()); // "chatId:messageId:audience" explanations being written

  const audience = chat ? chat.audience : draftAudience;
  const busy = pending !== null;
  const hasImage = chat?.messages.some((m) => m.kind === "analysis");
  const isEmpty = !chat?.messages.length && !pending;
  const narrow = () => window.innerWidth < 900;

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
    if (narrow()) setSidebarOpen(false);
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
    if (narrow()) setSidebarOpen(false);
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
      setChat(await getChat(target.id)); // pick up the auto-title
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

  const composer = (
    <Composer
      input={input}
      setInput={setInput}
      onSend={() => send()}
      busy={busy}
      audience={audience}
      onAudience={setAudience}
      onUpload={() => fileInputRef.current?.click()}
      onSamples={() => setShowSamples((v) => !v)}
      placeholder={hasImage ? "Ask about this result…" : "Ask a question, or add an X-ray with +"}
      autoFocus={isEmpty}
    />
  );

  return (
    <div className={`layout ${sidebarOpen ? "" : "layout--collapsed"}`}>
      <Sidebar open={sidebarOpen} onToggle={() => setSidebarOpen((v) => !v)} chats={chats} activeId={chat?.id}
        onSelect={openChat} onNew={newChat} onDelete={removeChat} />

      <main className="main">
        <header className="topbar">
          <button className="icon-btn topbar-menu" onClick={() => setSidebarOpen(true)} aria-label="Open sidebar">
            <IconSidebar />
          </button>
          {chat && (editingTitle !== null ? (
            <input className="title-input" autoFocus value={editingTitle} maxLength={60}
              onChange={(e) => setEditingTitle(e.target.value)} onBlur={saveTitle}
              onKeyDown={(e) => {
                if (e.key === "Enter") saveTitle();
                if (e.key === "Escape") setEditingTitle(null);
              }} />
          ) : (
            <button className="title-btn" onClick={() => setEditingTitle(chat.title)} title="Rename chat">
              {chat.title}
            </button>
          ))}
          <div className="topbar-right">
            {chat?.messages.length > 0 && (
              <button className="icon-btn" onClick={() => window.print()} aria-label="Export as PDF" title="Export as PDF">
                <IconDownload />
              </button>
            )}
          </div>
        </header>

        {chat && (
          <div className="print-header">
            <strong>{APP_NAME} — {chat.title}</strong>
            <span>
              Exported {new Date().toLocaleString()} · explanations for: {audience} · research prototype, not a medical
              diagnosis
            </span>
          </div>
        )}

        {isEmpty ? (
          <section className="welcome">
            <h1 className="welcome-title">
              <LogoMark /> {greeting()}
            </h1>
            <p className="welcome-sub">Add a chest X-ray to screen it for pneumonia, then ask anything about the result.</p>
            {composer}
            <div className="welcome-samples">
              <p className="sidebar-label">Or try a sample X-ray</p>
              <SampleStrip samples={samples} onPick={pickSample} disabled={busy} />
            </div>
            {error && <div className="error-banner">{error}</div>}
          </section>
        ) : (
          <>
            <section className="thread">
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
                  <div className="user-row">
                    <div className="user-bubble user-bubble--pending">
                      {pending.kind === "image" ? `Analysing ${pending.label}` : pending.label}
                    </div>
                  </div>
                  <Thinking label={pending.kind === "image" ? "Running the model, Grad-CAM and retrieval" : "Thinking"} />
                </>
              )}
              {error && <div className="error-banner">{error}</div>}
              <div ref={endRef} />
            </section>

            <footer className="composer-dock">
              {showSamples && samples.length > 0 && (
                <div className="sample-tray">
                  <SampleStrip samples={samples} onPick={pickSample} disabled={busy} />
                </div>
              )}
              {hasImage && !busy && !showSamples && (
                <div className="suggestions">
                  {SUGGESTIONS.map((s) => (
                    <button key={s} className="suggestion" onClick={() => send(s)}>
                      {s}
                    </button>
                  ))}
                </div>
              )}
              {composer}
              <p className="disclaimer">Research prototype — it can be wrong. Always confirm results with a doctor.</p>
            </footer>
          </>
        )}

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
      </main>
    </div>
  );
}
