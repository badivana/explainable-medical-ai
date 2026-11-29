const API_BASE = import.meta.env.VITE_API_BASE || "http://localhost:8000";

async function request(path, options = {}) {
  const res = await fetch(`${API_BASE}${path}`, options);
  if (!res.ok) {
    let detail = res.statusText;
    try {
      detail = (await res.json()).detail ?? detail;
    } catch {
      /* not JSON */
    }
    throw new Error(typeof detail === "string" ? detail : "Request failed");
  }
  return res.json();
}

const json = (method, body) => ({
  method,
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

export const fetchSampleImages = () => request("/api/sample-images");
export const sampleImageUrl = (id) => `${API_BASE}/api/sample-images/${id}`;

export const listChats = () => request("/api/chats");
export const createChat = (audience) => request("/api/chats", json("POST", { audience }));
export const getChat = (id) => request(`/api/chats/${id}`);
export const updateChat = (id, changes) => request(`/api/chats/${id}`, json("PATCH", changes));
export const deleteChat = (id) => request(`/api/chats/${id}`, { method: "DELETE" });

export const askQuestion = (id, text) => request(`/api/chats/${id}/messages`, json("POST", { text }));
export const analyseSample = (id, label, filename) =>
  request(`/api/chats/${id}/sample`, json("POST", { label, filename }));
export function analyseUpload(id, file) {
  const form = new FormData();
  form.append("file", file);
  return request(`/api/chats/${id}/upload`, { method: "POST", body: form });
}
export const explainForAudience = (chatId, messageId, audience) =>
  request(`/api/chats/${chatId}/messages/${messageId}/explanations`, json("POST", { audience }));
