// All chat state and logic lives here.
// Components just call this hook — no API knowledge needed.

import { useState, useEffect, useCallback } from "react";
import { chatApi } from "../services/chatApi";

export function useChat(threadId) {
  const [messages, setMessages] = useState([]);
  const [loading, setLoading]   = useState(false);
  const [error, setError]       = useState(null);

  // ── Load history on mount ──
  // When the component first renders, fetch previous messages.
  // This is how the chat "remembers" — backend loads from checkpointer.
  useEffect(() => {
    if (!threadId) return;

    const loadHistory = async () => {
      try {
        const data = await chatApi.getHistory(threadId);
        setMessages(data.messages || []);
      } catch {
        // No history yet — fresh conversation, that's fine
        setMessages([]);
      }
    };

    loadHistory();
  }, [threadId]);

  // ── Send message ──
  const sendMessage = useCallback(
    async (text) => {
      if (!text.trim()) return;

      // Optimistic update — show user message immediately
      // before waiting for API response
      const userMsg = { role: "user", content: text };
      setMessages((prev) => [...prev, userMsg]);
      setLoading(true);
      setError(null);

      try {
        const data = await chatApi.sendMessage(threadId, text);

        // Append AI response to messages
        setMessages((prev) => [
          ...prev,
          { role: "assistant", content: data.response },
        ]);
      } catch (err) {
        setError("Something went wrong. Please try again.");
        // Remove the optimistic user message on failure
        setMessages((prev) => prev.slice(0, -1));
      } finally {
        setLoading(false);
      }
    },
    [threadId]
  );

  // ── Clear chat ──
  const clearChat = useCallback(async () => {
    try {
      await chatApi.clearChat(threadId);
      setMessages([]);
      setError(null);
    } catch {
      setError("Could not clear chat.");
    }
  }, [threadId]);

  return { messages, loading, error, sendMessage, clearChat };
}