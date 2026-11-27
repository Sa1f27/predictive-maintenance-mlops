import { useMutation } from "@tanstack/react-query";
import { Bot, ChevronRight, Send, Wrench } from "lucide-react";
import { useEffect, useRef, useState, type FormEvent } from "react";
import { ApiError, api, type ChatTurn, type ToolCall } from "../api";
import { Markdown } from "../components/Markdown";
import { PageHeader } from "../components/Shell";

type Message = ChatTurn & { calls?: ToolCall[]; error?: boolean };

const SUGGESTIONS = [
  "Which five trucks need attention most, and why?",
  "I have 8 workshop slots this week. Which trucks should come in?",
  "Why is the riskiest truck recommended for the workshop now?",
  "Is the model still seeing the kind of data it was trained on?",
  "Which model version is in service, and is anything in shadow?",
];

function Calls({ calls }: { calls: ToolCall[] }) {
  const [open, setOpen] = useState<number | null>(null);
  return (
    <div className="mt-3 space-y-1.5">
      {calls.map((c, i) => (
        <div key={i} className="rounded-md border border-line bg-raised">
          <button onClick={() => setOpen(open === i ? null : i)} className="flex w-full items-center gap-2 px-2.5 py-1.5 text-left text-xs text-muted hover:text-text">
            <ChevronRight className={`size-3 transition ${open === i ? "rotate-90" : ""}`} />
            <Wrench className="size-3" />
            <span className="num">
              {c.name}({Object.entries(c.arguments).map(([k, v]) => `${k}=${JSON.stringify(v)}`).join(", ")})
            </span>
          </button>
          {open === i && (
            <pre className="num max-h-72 overflow-auto border-t border-line px-3 py-2 text-[11px] leading-relaxed text-muted">
              {JSON.stringify(c.result, null, 2)}
            </pre>
          )}
        </div>
      ))}
    </div>
  );
}

export function Copilot() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [draft, setDraft] = useState("");
  const end = useRef<HTMLDivElement>(null);
  const ask = useMutation({
    mutationFn: (question: string) =>
      api.copilot(
        question,
        messages.filter((m) => !m.error).map(({ role, content }) => ({ role, content })),
      ),
    onSuccess: (answer) => setMessages((m) => [...m, { role: "assistant", content: answer.answer, calls: answer.tool_calls }]),
    onError: (error) =>
      setMessages((m) => [
        ...m,
        {
          role: "assistant",
          error: true,
          content:
            error instanceof ApiError && error.status === 503
              ? `The copilot has no language model configured. ${error.message}. Add PREDMAINT_LLM_API_KEY to the project's .env and restart the API.`
              : `Something went wrong: ${error.message}`,
        },
      ]),
  });

  // A block body: scrollIntoView returns a Promise in current browsers, and an effect may only return a cleanup.
  useEffect(() => {
    end.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, ask.isPending]);

  const send = (question: string) => {
    const q = question.trim();
    if (!q || ask.isPending) return;
    setMessages((m) => [...m, { role: "user", content: q }]);
    setDraft("");
    ask.mutate(q);
  };
  const submit = (e: FormEvent) => {
    e.preventDefault();
    send(draft);
  };

  return (
    <div className="flex h-[calc(100vh-4rem)] flex-col md:h-[calc(100vh-4rem)]">
      <PageHeader
        title="Maintenance copilot"
        lead="Ask about the live fleet in plain language. The copilot answers only from the platform's own tools, and every tool call it made is shown under its answer so each figure can be checked."
      />

      <div className="flex-1 space-y-5 overflow-y-auto pr-1">
        {messages.length === 0 && (
          <div className="grid gap-2 sm:grid-cols-2">
            {SUGGESTIONS.map((s) => (
              <button key={s} onClick={() => send(s)} className="rounded-lg border border-line bg-panel px-4 py-3 text-left text-sm text-muted transition hover:border-line-strong hover:text-text">
                {s}
              </button>
            ))}
          </div>
        )}
        {messages.map((m, i) =>
          m.role === "user" ? (
            <div key={i} className="flex justify-end">
              <div className="max-w-2xl rounded-lg bg-raised px-4 py-2.5 text-sm">{m.content}</div>
            </div>
          ) : (
            <div key={i} className="flex gap-3">
              <Bot className={`mt-1 size-4 shrink-0 ${m.error ? "text-act" : "text-accent-ink"}`} />
              <div className="min-w-0 max-w-3xl flex-1">
                <div className={`text-sm ${m.error ? "text-muted" : ""}`}>{m.error ? m.content : <Markdown>{m.content}</Markdown>}</div>
                {m.calls && m.calls.length > 0 && <Calls calls={m.calls} />}
              </div>
            </div>
          ),
        )}
        {ask.isPending && (
          <div className="flex items-center gap-3 text-sm text-muted">
            <Bot className="size-4 animate-pulse text-accent-ink" /> Checking the fleet
          </div>
        )}
        <div ref={end} />
      </div>

      <form onSubmit={submit} className="mt-4 flex gap-2 border-t border-line pt-4">
        <input
          value={draft}
          onChange={(e) => setDraft(e.target.value)}
          placeholder="Ask about a truck, the fleet, workshop capacity or the models"
          className="flex-1 rounded-md border border-line bg-panel px-3.5 py-2.5 text-sm outline-none placeholder:text-faint focus:border-line-strong"
        />
        <button type="submit" disabled={!draft.trim() || ask.isPending} className="inline-flex items-center gap-2 rounded-full bg-night px-5 text-sm font-medium text-white disabled:bg-line disabled:text-faint">
          <Send className="size-4" /> Ask
        </button>
      </form>
    </div>
  );
}
