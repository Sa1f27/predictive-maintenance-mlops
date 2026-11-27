import { useQuery } from "@tanstack/react-query";
import { ArrowLeft, ExternalLink } from "lucide-react";
import { Link, useParams } from "react-router";
import { Area, AreaChart, Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { ApiError, api } from "../api";
import { PageHeader } from "../components/Shell";
import { ActionBadge, Empty, ErrorNote, Kpi, Panel, WindowCells } from "../components/ui";
import { ACTION_COLOUR, ACTION_LONG, WINDOW_LONG, WINDOW_SHORT, describeFeature, num, pct, riskColour } from "../lib/format";

const AXIS = { stroke: "var(--color-faint)", fontSize: 11, tickLine: false, axisLine: false } as const;
const TOOLTIP = {
  contentStyle: { background: "#fff", border: "1px solid var(--color-line)", borderRadius: 12, boxShadow: "0 8px 24px rgba(20,24,38,0.08)", fontSize: 12 },
  labelStyle: { color: "var(--color-muted)" },
  cursor: { fill: "rgba(20,24,38,0.04)" },
} as const;

export function Truck() {
  const id = Number(useParams().id);
  const truck = useQuery({ queryKey: ["vehicle", id], queryFn: () => api.vehicle(id), refetchInterval: 3000 });
  const decision = useQuery({ queryKey: ["decision", id], queryFn: () => api.decision(id), refetchInterval: 3000 });
  const twin = useQuery({ queryKey: ["twin", id], queryFn: () => api.twin(id), refetchInterval: 5000, retry: false });

  if (truck.isError) {
    const missing = truck.error instanceof ApiError && truck.error.status === 404;
    return (
      <>
        <Back />
        {missing ? <Empty>Truck {id} is not known to the platform.</Empty> : <ErrorNote error={truck.error} />}
      </>
    );
  }
  const predictions = truck.data?.predictions ?? [];
  const latest = predictions.at(-1);
  const trend = predictions.map((p) => ({ step: p.time_step, risk: p.risk_48 }));
  const probs = (latest?.window_probs ?? []).map((p, k) => ({ window: WINDOW_SHORT[k], p, k, inSet: latest?.window_set.includes(k) }));
  const costs = (decision.data?.decisions ?? []).map((d) => ({ ...d, label: ACTION_LONG[d.window] }));
  const maxContribution = Math.max(...(latest?.drivers ?? []).map((d) => Math.abs(d.contribution)), 1e-9);

  return (
    <>
      <Back />
      <PageHeader
        title={`Truck ${id}`}
        lead={latest ? `Assessed at time step ${num(latest.time_step)} by model version ${latest.model_version}, from ${predictions.length} assessments so far.` : undefined}
        aside={<div className="scale-125 origin-right"><ActionBadge window={latest?.alert_window} /></div>}
      />

      {!latest ? (
        <Empty>{truck.isLoading ? "Loading." : "This truck has not been assessed yet."}</Empty>
      ) : (
        <>
          <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
            <Kpi label="Risk within 48 steps" value={pct(latest.risk_48, 1)} tone={riskColour(latest.risk_48)} />
            <Kpi label="Recommended" value={<span className="font-sans text-base">{ACTION_LONG[latest.alert_window]}</span>} />
            <Kpi
              label="Expected saving of acting"
              value={decision.data ? num(decision.data.expected_saving_against_no_action, 1) : "·"}
              hint="Against no action, in SCANIA cost units"
            />
            <Kpi label="Likely windows (90%)" value={<WindowCells set={latest.window_set} alert={latest.alert_window} />} hint="Filled cells: the conformal set" />
          </div>

          <div className="mt-4 grid gap-4 lg:grid-cols-5">
            <Panel title="Risk over time" aside="Probability of failing within 48 steps" className="lg:col-span-3">
              <div className="h-60">
                <ResponsiveContainer>
                  <AreaChart data={trend} margin={{ top: 6, right: 8, bottom: 0, left: -12 }}>
                    <defs>
                      <linearGradient id="risk" x1="0" y1="0" x2="0" y2="1">
                        <stop offset="0%" stopColor="var(--color-accent)" stopOpacity={0.95} />
                        <stop offset="100%" stopColor="var(--color-accent)" stopOpacity={0.45} />
                      </linearGradient>
                    </defs>
                    <CartesianGrid stroke="var(--color-line)" vertical={false} />
                    <XAxis dataKey="step" type="number" domain={["dataMin", "dataMax"]} {...AXIS} tickFormatter={(v: number) => v.toFixed(0)} />
                    <YAxis domain={[0, 1]} {...AXIS} tickFormatter={(v: number) => `${Math.round(v * 100)}%`} />
                    <Tooltip {...TOOLTIP} formatter={(v) => [pct(Number(v), 1), "risk"]} labelFormatter={(l) => `time step ${num(Number(l))}`} />
                    <Area type="monotone" dataKey="risk" stroke="var(--color-night)" strokeWidth={2} fill="url(#risk)" isAnimationActive={false} />
                  </AreaChart>
                </ResponsiveContainer>
              </div>
            </Panel>

            <Panel title="When would it fail?" aside="Probability per warning window" className="lg:col-span-2">
              <div className="h-60">
                <ResponsiveContainer>
                  <BarChart data={probs} margin={{ top: 6, right: 8, bottom: 0, left: -12 }}>
                    <CartesianGrid stroke="var(--color-line)" vertical={false} />
                    <XAxis dataKey="window" {...AXIS} />
                    <YAxis domain={[0, 1]} {...AXIS} tickFormatter={(v: number) => `${Math.round(v * 100)}%`} />
                    <Tooltip {...TOOLTIP} formatter={(v) => [pct(Number(v), 1), "probability"]} labelFormatter={(l) => `steps to failure: ${l}`} />
                    <Bar dataKey="p" radius={[3, 3, 0, 0]} isAnimationActive={false}>
                      {probs.map((d) => (
                        <Cell key={d.k} fill={ACTION_COLOUR[d.k]} fillOpacity={d.inSet ? 0.95 : 0.3} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
              <p className="mt-2 text-xs text-muted">Faded bars fall outside the 90% conformal set.</p>
            </Panel>
          </div>

          <div className="mt-4 grid gap-4 lg:grid-cols-2">
            <Panel title="Why this action" aside="Expected cost of each decision">
              {decision.data ? (
                <>
                  <div className="space-y-2">
                    {costs.map((c) => {
                      const top = Math.max(...costs.map((x) => x.expected_cost), 1);
                      const chosen = c.window === decision.data.recommended_window;
                      return (
                        <div key={c.window} className="grid grid-cols-[1fr_auto] items-center gap-3">
                          <div>
                            <div className={`text-xs ${chosen ? "text-text" : "text-muted"}`}>
                              {c.label}
                              {chosen && <span className="ml-2 rounded-full bg-accent px-2 py-0.5 text-[11px] font-medium text-text">lowest cost</span>}
                            </div>
                            <div className="mt-1 h-1.5 rounded-full bg-line">
                              <div
                                className="h-full rounded-full"
                                style={{ width: `${(c.expected_cost / top) * 100}%`, background: chosen ? "var(--color-night)" : "var(--color-line-strong)" }}
                              />
                            </div>
                          </div>
                          <span className="num w-16 text-right text-sm">{num(c.expected_cost, 1)}</span>
                        </div>
                      );
                    })}
                  </div>
                  <p className="mt-4 text-xs leading-relaxed text-muted">
                    A missed or late failure costs 200 to 500, an unnecessary or early check 7 to 10. The recommendation beats the runner-up,{" "}
                    <span className="text-text">{decision.data.runner_up.toLowerCase()}</span>, by{" "}
                    <span className="num text-text">{num(decision.data.margin_over_runner_up, 1)}</span>.
                  </p>
                </>
              ) : (
                <div className="h-40 animate-pulse rounded bg-raised" />
              )}
            </Panel>

            <Panel title="What drives the risk" aside="TreeSHAP, top five">
              <div className="space-y-3">
                {latest.drivers.map((d) => {
                  const up = d.contribution > 0;
                  return (
                    <div key={d.feature}>
                      <div className="flex items-baseline justify-between gap-3">
                        <span className="text-sm">{describeFeature(d.feature)}</span>
                        <span className="num text-xs text-muted">{d.value === null ? d.feature : num(d.value, 2)}</span>
                      </div>
                      <div className="mt-1 flex items-center gap-2">
                        <div className="h-1.5 flex-1 rounded-full bg-line">
                          <div
                            className="h-full rounded-full"
                            style={{ width: `${(Math.abs(d.contribution) / maxContribution) * 100}%`, background: up ? "var(--color-act)" : "var(--color-ok)" }}
                          />
                        </div>
                        <span className="w-20 text-right text-[11px] text-muted">{up ? "raises risk" : "lowers risk"}</span>
                      </div>
                    </div>
                  );
                })}
              </div>
              <p className="mt-4 text-xs text-muted">SCANIA anonymises its sensors, so only the kind and number of each is known.</p>
            </Panel>
          </div>

          <div className="mt-4 grid gap-4 lg:grid-cols-2">
            <Panel title="Specification">
              <dl className="grid grid-cols-4 gap-3">
                {Object.entries(truck.data?.specs ?? {}).map(([k, v]) => (
                  <div key={k}>
                    <dt className="label">{k.replace("_", " ")}</dt>
                    <dd className="num mt-0.5 text-sm">{v}</dd>
                  </div>
                ))}
              </dl>
            </Panel>
            <Panel
              title="Digital twin"
              aside={
                <a href={`http://localhost:8081/shells`} target="_blank" rel="noreferrer" className="inline-flex items-center gap-1 hover:text-text">
                  AAS repository <ExternalLink className="size-3" />
                </a>
              }
            >
              {twin.data ? (
                <dl className="grid grid-cols-2 gap-x-4 gap-y-2 text-sm">
                  {["AlertWindow", "RiskWithin48Steps", "WarningWindowSet", "ModelVersion", "TimeStep", "AssessedAt"].map((k) => (
                    <div key={k} className="min-w-0">
                      <dt className="label">{k.replace(/([a-z])([A-Z0-9])/g, "$1 $2")}</dt>
                      <dd className="num mt-0.5 truncate">{String(twin.data[k] ?? "·")}</dd>
                    </div>
                  ))}
                </dl>
              ) : (
                <p className="text-sm text-muted">
                  {twin.isLoading ? "Loading." : "No Asset Administration Shell for this truck yet. The platform publishes one when it runs with PREDMAINT_AAS_URL set."}
                </p>
              )}
              <p className="mt-3 text-xs text-muted">The Health submodel of this truck's Asset Administration Shell (IEC 63278), as stored in Eclipse BaSyx.</p>
            </Panel>
          </div>
          <p className="mt-4 text-xs text-faint">{WINDOW_LONG.join(" · ")}</p>
        </>
      )}
    </>
  );
}

function Back() {
  return (
    <Link to="/" className="mb-4 inline-flex items-center gap-1.5 text-xs text-muted hover:text-text">
      <ArrowLeft className="size-3.5" /> Fleet
    </Link>
  );
}
