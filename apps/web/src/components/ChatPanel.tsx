import { Bot, Send, User } from "lucide-react";
import { useQuery } from "@tanstack/react-query";
import { useEffect, useState } from "react";

import { api } from "../api";
import { Markdown } from "./Markdown";

interface Message {
  role: "user" | "assistant";
  content: string;
}

const REPORT_CHAT_CLIENT_TIMEOUT_MS = 50_000;

export function ChatPanel({ reportId }: { reportId: string }) {
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [sending, setSending] = useState(false);
  const [error, setError] = useState<string>();
  const [loadingHistory, setLoadingHistory] = useState(true);
  const session = useQuery({
    queryKey: ["session-policy"],
    queryFn: api.session,
  });
  const aiModelLabel =
    session.data?.ai?.reportChat.label ?? "Configured AI provider";

  useEffect(() => {
    let active = true;
    void api
      .getChatMessages(reportId)
      .then(({ messages: stored }) => {
        if (active)
          setMessages(stored.map(({ role, content }) => ({ role, content })));
      })
      .catch(() => {
        if (active) setError("Chat history could not be loaded.");
      })
      .finally(() => {
        if (active) setLoadingHistory(false);
      });
    return () => {
      active = false;
    };
  }, [reportId]);

  async function send() {
    const message = input.trim();
    if (!message || sending || loadingHistory) return;
    setInput("");
    setError(undefined);
    setSending(true);
    setMessages((current) => [
      ...current,
      { role: "user", content: message },
      { role: "assistant", content: "" },
    ]);
    const controller = new AbortController();
    const timeout = window.setTimeout(
      () => controller.abort(),
      REPORT_CHAT_CLIENT_TIMEOUT_MS,
    );
    try {
      const response = await fetch(`/api/v1/reports/${reportId}/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        credentials: "include",
        body: JSON.stringify({ message }),
        signal: controller.signal,
      });
      if (!response.ok) {
        const body = (await response.json().catch(() => ({}))) as {
          error?: { message?: string };
        };
        throw new Error(body.error?.message ?? "Chat is unavailable.");
      }
      const answer = await response.text();
      if (!answer.trim()) throw new Error("The report explanation returned an empty answer.");
      setMessages((current) => [...current.slice(0, -1), { role: "assistant", content: answer }]);
    } catch (caught) {
      setError(
        caught instanceof DOMException && caught.name === "AbortError"
          ? "The AI provider did not answer within 50 seconds. Try asking about one result."
          : caught instanceof Error
            ? caught.message
            : "The report explanation could not be loaded. Please retry.",
      );
      setMessages((current) => current.slice(0, -2));
      setInput((current) => current || message);
    } finally {
      window.clearTimeout(timeout);
      setSending(false);
    }
  }

  return (
    <aside className="chat-panel">
      <div className="chat-heading">
        <span>
          <Bot size={18} />
        </span>
        <div>
          <strong>Ask this report</strong>
          <small>
            Follow a source link to inspect the numerical evidence.
          </small>
          <small>{aiModelLabel}</small>
        </div>
      </div>
      <div className="chat-messages" aria-live="polite" aria-busy={sending}>
        {messages.length === 0 && !loadingHistory && (
          <div className="chat-suggestions">
            <p>Try asking:</p>
            {[
              "Which input has the greatest influence?",
              "Compare the sensitivity findings.",
              "What assumptions should I review?",
            ].map((suggestion) => (
              <button key={suggestion} onClick={() => setInput(suggestion)}>
                {suggestion}
              </button>
            ))}
          </div>
        )}
        {messages.map((message, index) => (
          <div className={`chat-message ${message.role}`} key={index}>
            {message.role === "user" ? <User /> : <Bot />}
            {message.content ? <Markdown evidenceCitations={message.role === "assistant"}>{message.content}</Markdown> : <div className="assistant-placeholder"><span /><span /><span /> Analysing persisted evidence…</div>}
          </div>
        ))}
      </div>
      {error && <p className="inline-error" role="alert">{error}</p>}
      <div className="chat-input">
        <textarea
          aria-label="Question about report"
          value={input}
          onChange={(event) => setInput(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
              event.preventDefault();
              void send();
            }
          }}
          placeholder="Ask about a result…"
          maxLength={4_000}
          rows={2}
        />
        <button
          onClick={() => void send()}
          disabled={loadingHistory || sending || !input.trim()}
          aria-label="Send question"
        >
          <Send />
        </button>
      </div>
      <small className="ai-label">
        {aiModelLabel}. AI-generated explanation; verify decisions against the numerical tables.
      </small>
    </aside>
  );
}
