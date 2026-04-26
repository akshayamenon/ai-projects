// All API calls live here.
// Components never call fetch() directly.
// Swap BASE_URL via .env for prod deployment.

const BASE_URL =
  process.env.REACT_APP_API_URL || "http://localhost:8000/api/v1";

export const chatApi = {

  // Send a message — returns AI response
  sendMessage: async (threadId, message) => {
    const res = await fetch(`${BASE_URL}/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        thread_id: threadId,
        message: message,
      }),
    });
    if (!res.ok) throw new Error(`API error: ${res.status}`);
    return res.json();
    // returns { thread_id, response, role }
  },

  // Load full conversation history for a thread
  // Call this on page load to restore previous chat
  getHistory: async (threadId) => {
    const res = await fetch(
      `${BASE_URL}/chat/history?thread_id=${threadId}`
    );
    if (!res.ok) throw new Error(`API error: ${res.status}`);
    return res.json();
    // returns { thread_id, messages: [{role, content}] }
  },

  // Clear conversation history
  clearChat: async (threadId) => {
    const res = await fetch(
      `${BASE_URL}/chat?thread_id=${threadId}`,
      { method: "DELETE" }
    );
    if (!res.ok) throw new Error(`API error: ${res.status}`);
    return res.json();
  },
};