import ChatWindow from "./components/ChatWindow";
import "./index.css";

const THREAD_ID = "demo_session_1";

export default function App() {
  return (
    <div className="app">

      {/* ── Top navbar ── */}
      <div className="app-header">
        <div className="app-header-left">
          <div className="app-logo">🤖</div>
          <h1>LangGraph Chatbot</h1>
          <p>Powered by LangGraph + Ollama</p>
        </div>
        <div className="app-header-right">
          <span className="model-tag">llama3.2</span>
          <span className="model-tag">local</span>
        </div>
      </div>

      {/* ── Chat takes all remaining space ── */}
      <ChatWindow threadId={THREAD_ID} />

    </div>
  );
}