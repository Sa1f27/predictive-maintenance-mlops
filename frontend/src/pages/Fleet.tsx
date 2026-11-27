import { useQuery } from "@tanstack/react-query";
import { ArrowDownWideNarrow, Search, X } from "lucide-react";
import { useMemo, useState } from "react";
import { Link, useNavigate } from "react-router";
import { api, type FleetRow } from "../api";
import { ActionBadge, Empty, ErrorNote, Kpi, Panel, RiskBar, WindowCells } from "../components/ui";
import { ACTION_COLOUR, ACTION_LONG, ACTION_SHORT, ago, num, pct } from "../lib/format";

type Sort = "risk" | "truck" | "age";

// Most urgent first, then by risk: the mosaic reads as bands from red to green.
const byUrgency = (a: FleetRow, b: FleetRow) => (b.alert_window ?? 0) - (a.alert_window ?? 0) || (b.risk_48 ?? 0) - (a.risk_48 ?? 0);

function Mosaic({ trucks, action, onPick }: { trucks: FleetRow[]; action: number | null; onPick: (id: number) => void }) {
  const ordered = useMemo(() => [...trucks].sort(byUrgency), [trucks]);
  return (
    <div className="grid grid-cols-[repeat(auto-fill,minmax(22px,1fr))] gap-1">
      {ordered.map((t, i) => {
        const k = t.alert_window ?? 0;
        const dim = action !== null && action !== k;
        return (
          <button
            key={t.vehicle_id}
            onClick={() => onPick(t.vehicle_id)}
            title={`Truck ${t.vehicle_id}: ${pct(t.risk_48)} risk, ${ACTION_LONG[k]!.toLowerCase()}`}
            aria-label={`Truck ${t.vehicle_id}`}
            className="tile-in aspect-square rounded-[6px] transition-[opacity,transform] hover:scale-125 hover:shadow-md"
            style={{
              animationDelay: `${Math.min(i * 5, 700)}ms`,
              background: k === 0 ? `color-mix(in srgb, ${ACTION_COLOUR[0]} 28%, white)` : ACTION_COLOUR[k],
              opacity: dim ? 0.15 : 1,
            }}
          />
        );
      })}
    </div>
  );
}

export function Fleet() {
  const fleet = useQuery({ queryKey: ["fleet"], queryFn: api.fleet, refetchInterval: 3000 });
  const drift = useQuery({ queryKey: ["drift"], queryFn: api.drift, refetchInterval: 10000 });
  const [action, setAction] = useState<number | null>(null);
  const [query, setQuery] = useState("");
  const [sort, setSort] = useState<Sort>("risk");
  const navigate = useNavigate();

  const assessed = useMemo(() => (fleet.data ?? []).filter((t) => t.risk_48 !== null), [fleet.data]);
  const counts = useMemo(() => {
    const c = [0, 0, 0, 0, 0];
    for (const t of assessed) c[t.alert_window ?? 0]! += 1;
    return c;
  }, [assessed]);

  const rows = useMemo(() => {
    let out = assessed;
    if (action !== null) out = out.filter((t) => t.alert_window === action);
    if (query.trim()) out = out.filter((t) => String(t.vehicle_id).includes(query.trim()));
    const by: Record<Sort, (a: FleetRow, b: FleetRow) => number> = {
      risk: (a, b) => (b.risk_48 ?? 0) - (a.risk_48 ?? 0),
      truck: (a, b) => a.vehicle_id - b.vehicle_id,
      age: (a, b) => (b.time_step ?? 0) - (a.time_step ?? 0),
    };
    return [...out].sort(by[sort]);
  }, [assessed, action, query, sort]);

  const acting = assessed.length - (counts[0] ?? 0);
  const meanRisk = assessed.length ? assessed.reduce((s, t) => s + (t.risk_48 ?? 0), 0) / assessed.length : null;
  const toggle = (k: number) => setAction(action === k ? null : k);

  return (
    <>
      {fleet.isError && <ErrorNote error={fleet.error} />}

      <div className="grid gap-4 xl:grid-cols-[minmax(0,1fr)_300px]">
        <section className="rounded-3xl border border-line bg-panel p-6 md:p-8">
          <div className="flex flex-wrap items-start justify-between gap-4">
            <div>
              <p className="text-sm text-muted">Fleet, live</p>
              <h1 className="mt-1 text-[40px] leading-[1.02] font-semibold tracking-[-0.035em] md:text-[56px]">
                {assessed.length ? (
                  <>
                    <span className="num">{num(acting, 0)}</span> of <span className="num">{num(assessed.length, 0)}</span> trucks
                    <br />
                    need the workshop
                  </>
                ) : (
                  "Waiting for the first readouts"
                )}
              </h1>
            </div>
            <p className="max-w-xs text-sm leading-relaxed text-muted">
              Each tile is one truck, coloured by the action with the lowest expected cost under SCANIA's cost matrix. Open a tile for its full assessment.
            </p>
          </div>

          <div className="mt-7">
            {fleet.isLoading ? (
              <div className="h-40 animate-pulse rounded-xl bg-raised" />
            ) : assessed.length ? (
              <Mosaic trucks={assessed} action={action} onPick={(id) => navigate(`/trucks/${id}`)} />
            ) : (
              <Empty>No trucks yet. Start the simulator and gateway, or score a file.</Empty>
            )}
          </div>

          <div className="mt-6 flex flex-wrap gap-2">
            {counts.map((c, k) => {
              const on = action === k;
              return (
                <button
                  key={k}
                  onClick={() => toggle(k)}
                  aria-pressed={on}
                  className={`flex items-center gap-2 rounded-full border px-3 py-1.5 text-[13px] transition-colors ${
                    on ? "border-night bg-night text-white" : "border-line bg-panel text-text hover:border-line-strong"
                  } ${action !== null && !on ? "opacity-50" : ""}`}
                >
                  <span className="size-2.5 rounded-[3px]" style={{ background: ACTION_COLOUR[k] }} />
                  {ACTION_SHORT[k]}
                  <span className={`num ${on ? "text-white/70" : "text-muted"}`}>{c}</span>
                </button>
              );
            })}
          </div>
        </section>

        <div className="grid grid-cols-2 gap-4 xl:grid-cols-1">
          <div className="rounded-3xl bg-accent px-5 py-5">
            <div className="text-[13px] font-medium text-text/70">Send in now</div>
            <div className="num mt-2 font-display text-[56px] leading-none font-semibold tracking-[-0.03em]">{num(counts[4], 0)}</div>
            <div className="mt-3 text-xs text-text/70">Failure likely within 6 steps</div>
          </div>
          <Kpi label="Mean risk within 48 steps" value={pct(meanRisk, 1)} hint={`${num((fleet.data ?? []).length, 0)} trucks known to the platform`} />
          <Kpi
            label="Data drift"
            value={<span className="text-2xl capitalize">{drift.data?.status ?? "·"}</span>}
            hint={
              <Link to="/models" className="underline decoration-line-strong underline-offset-2 hover:text-text">
                See models and drift
              </Link>
            }
          />
        </div>
      </div>

      <Panel
        className="mt-4"
        title={
          <span className="flex items-center gap-2">
            Trucks <span className="num rounded-full bg-raised px-2 py-0.5 text-xs font-medium text-muted">{rows.length}</span>
            {action !== null && (
              <button onClick={() => setAction(null)} className="ml-1 inline-flex items-center gap-1 rounded-full bg-accent px-2.5 py-0.5 text-xs font-medium">
                {ACTION_SHORT[action]} <X className="size-3" />
              </button>
            )}
          </span>
        }
        aside={
          <div className="flex items-center gap-2">
            <label className="flex items-center gap-2 rounded-full border border-line bg-raised px-3 py-1.5">
              <Search className="size-3.5" />
              <input
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Find a truck"
                inputMode="numeric"
                className="w-24 bg-transparent text-xs text-text outline-none placeholder:text-faint"
              />
            </label>
            <label className="flex items-center gap-1.5 rounded-full border border-line px-3 py-1.5">
              <ArrowDownWideNarrow className="size-3.5" />
              <select value={sort} onChange={(e) => setSort(e.target.value as Sort)} className="bg-transparent text-xs text-text outline-none">
                <option value="risk">Risk</option>
                <option value="age">Age</option>
                <option value="truck">Truck id</option>
              </select>
            </label>
          </div>
        }
      >
        {fleet.isLoading ? (
          <div className="h-40 animate-pulse rounded-xl bg-raised" />
        ) : rows.length === 0 ? (
          <Empty>{assessed.length ? "No truck matches the filter." : "No trucks yet."}</Empty>
        ) : (
          <div className="-mx-5 -mb-5 overflow-x-auto">
            <table className="w-full min-w-[760px] text-sm">
              <thead>
                <tr className="border-y border-line bg-raised/60 text-left">
                  {["Truck", "Risk within 48 steps", "Recommended action", "Likely failure windows (90%)", "Age", "Assessed"].map((h) => (
                    <th key={h} className="px-5 py-2.5 text-xs font-medium text-muted">
                      {h}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {rows.map((t) => (
                  <tr
                    key={t.vehicle_id}
                    onClick={() => navigate(`/trucks/${t.vehicle_id}`)}
                    className="cursor-pointer border-b border-line/70 transition-colors last:border-0 hover:bg-raised/70"
                  >
                    <td className="num px-5 py-3 font-medium">
                      <Link to={`/trucks/${t.vehicle_id}`} className="hover:underline" onClick={(e) => e.stopPropagation()}>
                        {t.vehicle_id}
                      </Link>
                    </td>
                    <td className="px-5 py-3">
                      <RiskBar risk={t.risk_48} />
                    </td>
                    <td className="px-5 py-3">
                      <ActionBadge window={t.alert_window} />
                    </td>
                    <td className="px-5 py-3">
                      <WindowCells set={t.window_set} alert={t.alert_window} />
                    </td>
                    <td className="num px-5 py-3 text-muted">{num(t.time_step, 1)}</td>
                    <td className="px-5 py-3 text-xs text-muted">{ago(t.scored_at)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Panel>
    </>
  );
}
