import { useState, useRef, useEffect } from "react";
import { useChat } from "../hooks/useChat";

export default function ChatWindow({ threadId }) {
  const { messages, loading, error, sendMessage, clearChat } =
    useChat(threadId);
  const [input, setInput] = useState("");
  const bottomRef         = useRef(null);

  // Auto-scroll to latest message
  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  const handleSend = async () => {
    if (!input.trim() || loading) return;
    const text = input;
    setInput("");
    await sendMessage(text);
  };

  // Enter to send, Shift+Enter for new line
  const handleKeyDown = (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
  };

  return (
    <div className="chat-window">

      {/* ── Sub-header ── */}
      <div className="chat-header">
        <div className="chat-header-left">
          <div className="status-dot" />
          <span>AI Assistant — Online</span>
        </div>
        <button className="clear-btn" onClick={clearChat}>
          Clear chat
        </button>
      </div>

      {/* ── Messages ── */}
      <div className="chat-messages">

        {messages.length === 0 && !loading && (
          <div className="empty-state">
            <div className="empty-state-icon">🤖</div>
            <p>How can I help you today?</p>
            <span>Type a message below to get started</span>
          </div>
        )}

        {messages.map((msg, i) => (
          <div key={i} className={`message-row ${msg.role}`}>
            {/* Avatar only for assistant */}
            {msg.role === "assistant" && (
              <div className="avatar assistant">AI</div>
            )}
            <div className="bubble">{msg.content}</div>
          </div>
        ))}

        {/* Typing indicator */}
        {loading && (
          <div className="message-row assistant">
            <div className="avatar assistant">AI</div>
            <div className="bubble typing">
              <span /><span /><span />
            </div>
          </div>
        )}

        {error && <div className="error-msg">{error}</div>}

        <div ref={bottomRef} />
      </div>

      {/* ── Input ── */}
      <div className="chat-input-area">
        <div className="chat-input-row">
          <textarea
            className="chat-input"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder="Ask me anything..."
            rows={1}
            disabled={loading}
          />
          <button
            className="send-btn"
            onClick={handleSend}
            disabled={loading || !input.trim()}
          >
            Send →
          </button>
        </div>
        <p className="input-hint">Enter to send · Shift+Enter for new line</p>
      </div>

    </div>
  );
}