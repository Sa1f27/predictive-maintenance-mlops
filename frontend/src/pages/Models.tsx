import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Check, ExternalLink, X } from "lucide-react";
import { Bar, BarChart, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api } from "../api";
import { PageHeader } from "../components/Shell";
import { Button, ErrorNote, Kpi, Panel } from "../components/ui";
import { describeFeature, num, pct } from "../lib/format";

const LEVEL = { stable: "var(--color-ok)", moderate: "var(--color-plan)", significant: "var(--color-act)" } as Record<string, string>;
const STATUS = {
  stable: { tone: "var(--color-ok)", text: "The live data matches what the model was evaluated on." },
  "feature shift": { tone: "var(--color-plan)", text: "A few features moved while the fleet did not: check sensors and data before anything else. No retraining." },
  drift: { tone: "var(--color-act)", text: "The population or the model's output has moved: a retraining candidate. The Dagster sensor starts a retrain at most once a day." },
  "insufficient data": { tone: "var(--color-faint)", text: "Fewer than 400 live rows so far; no verdict yet." },
} as const;

export function Models() {
  const client = useQueryClient();
  const models = useQuery({ queryKey: ["models"], queryFn: api.models, refetchInterval: 5000 });
  const gate = useQuery({ queryKey: ["gate"], queryFn: api.gate, refetchInterval: 15000, retry: false });
  const drift = useQuery({ queryKey: ["drift"], queryFn: api.drift, refetchInterval: 10000 });
  const promote = useMutation({
    mutationFn: api.promote,
    onSettled: () => client.invalidateQueries(),
  });

  const m = models.data;
  const d = drift.data;
  const status = d ? STATUS[d.status] : undefined;
  const features = (d?.top_features ?? []).slice(0, 10).map((f) => ({ ...f, label: f.feature }));

  return (
    <>
      <PageHeader
        title="Models and drift"
        lead="The champion makes every decision. A retrained challenger runs in shadow on the same data until it earns promotion through the gate. Drift is measured against the population the champion was evaluated on."
        aside={
          <a href="/api/monitoring/report" target="_blank" rel="noreferrer" className="inline-flex items-center gap-1.5 text-xs text-muted hover:text-text">
            Full drift report <ExternalLink className="size-3" />
          </a>
        }
      />
      {models.isError && <ErrorNote error={models.error} />}

      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <Kpi label="Champion" value={m ? `v${m.champion}` : "·"} hint="Makes the decisions" tone="var(--color-accent)" />
        <Kpi label="Challenger" value={m?.challenger ? `v${m.challenger}` : "none"} hint={m?.challenger ? "Scored in shadow" : "Nothing in shadow"} />
        <Kpi label="Shadow assessments" value={num(m?.shadow?.assessments ?? 0, 0)} hint="Same rows as the champion" />
        <Kpi label="Alert agreement" value={pct(m?.shadow?.alert_agreement ?? null, 1)} hint={m?.shadow ? `Mean risk gap ${num(m.shadow.mean_risk_gap, 3)}` : undefined} />
      </div>

      <div className="mt-4 grid gap-4 lg:grid-cols-2">
        <Panel title="Promotion gate" aside={gate.data ? (gate.data.promote ? "passes" : "blocks") : undefined}>
          {gate.isError ? (
            <p className="text-sm text-muted">No challenger to judge right now. Retrain (Dagster job `retrain`) to put one in shadow.</p>
          ) : !gate.data ? (
            <div className="h-32 animate-pulse rounded bg-raised" />
          ) : (
            <>
              <ul className="space-y-2.5">
                {gate.data.checks.map((c) => (
                  <li key={c.name} className="flex gap-2.5 text-sm">
                    {c.passed === null ? (
                      <span className="mt-1.5 size-1.5 shrink-0 rounded-full bg-faint" />
                    ) : c.passed ? (
                      <Check className="mt-0.5 size-4 shrink-0 text-ok" />
                    ) : (
                      <X className="mt-0.5 size-4 shrink-0 text-act" />
                    )}
                    <span className={c.passed === null ? "text-muted" : ""}>
                      <span className="label mr-2">{c.name}</span>
                      {c.detail}
                    </span>
                  </li>
                ))}
              </ul>
              <div className="mt-5 flex items-center gap-3">
                <Button disabled={!gate.data.promote || promote.isPending} onClick={() => promote.mutate()}>
                  Promote v{gate.data.evidence.challenger}
                </Button>
                <span className="text-xs text-muted">
                  {gate.data.promote ? "The old champion is kept as previous; rollback is one command." : "Every check must pass first."}
                </span>
              </div>
              {promote.isError && <p className="mt-3 text-sm text-act">{promote.error.message}</p>}
              {promote.isSuccess && <p className="mt-3 text-sm text-ok">Promoted. Serving reloads the new champion within seconds.</p>}
            </>
          )}
        </Panel>

        <Panel title="Drift" aside={d ? `${num(d.samples, 0)} live rows` : undefined}>
          {d && status ? (
            <>
              <div className="flex items-center gap-3">
                <span className="rounded px-2 py-1 text-sm font-medium" style={{ color: status.tone, background: `color-mix(in srgb, ${status.tone} 14%, transparent)` }}>
                  {d.status}
                </span>
                <span className="text-xs text-muted">
                  Output PSI <span className="num text-text">{num(d.prediction_psi, 2)}</span> · features shifted{" "}
                  <span className="num text-text">{pct(d.drift_share)}</span>
                </span>
              </div>
              <p className="mt-3 text-sm text-muted">{status.text}</p>
              <p className="mt-3 text-xs text-faint">
                On this fleet the shift is real: SCANIA's test trucks differ from its training trucks, led by histogram load rates. The README quantifies it.
              </p>
            </>
          ) : (
            <div className="h-32 animate-pulse rounded bg-raised" />
          )}
        </Panel>
      </div>

      <Panel title="Largest feature shifts" aside="Population stability index; 0.1 moderate, 0.25 significant" className="mt-4">
        {features.length ? (
          <div style={{ height: Math.max(180, features.length * 30) }}>
            <ResponsiveContainer>
              <BarChart data={features} layout="vertical" margin={{ top: 0, right: 16, bottom: 0, left: 8 }}>
                <XAxis type="number" stroke="var(--color-faint)" fontSize={11} tickLine={false} axisLine={false} />
                <YAxis type="category" dataKey="label" width={150} stroke="var(--color-muted)" fontSize={11} tickLine={false} axisLine={false} />
                <Tooltip
                  cursor={{ fill: "rgba(20,24,38,0.04)" }}
                  contentStyle={{ background: "#fff", border: "1px solid var(--color-line)", borderRadius: 12, boxShadow: "0 8px 24px rgba(20,24,38,0.08)", fontSize: 12 }}
                  formatter={(v, _n, item) => [num(Number(v), 3), describeFeature(String(item.payload.feature))]}
                />
                <Bar dataKey="psi" radius={[0, 3, 3, 0]} isAnimationActive={false}>
                  {features.map((f) => (
                    <Cell key={f.feature} fill={LEVEL[f.level] ?? "var(--color-muted)"} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        ) : (
          <p className="text-sm text-muted">No live rows yet.</p>
        )}
      </Panel>
    </>
  );
}
