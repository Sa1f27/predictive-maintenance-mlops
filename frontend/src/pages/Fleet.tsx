import { useQuery } from "@tanstack/react-query";
import { ArrowDownWideNarrow, Search } from "lucide-react";
import { useMemo, useState } from "react";
import { Link, useNavigate } from "react-router";
import { api, type FleetRow } from "../api";
import { PageHeader } from "../components/Shell";
import { ActionBadge, Empty, ErrorNote, Kpi, Panel, RiskBar, WindowCells } from "../components/ui";
import { ACTION_COLOUR, ACTION_LONG, ACTION_SHORT, ago, num, pct } from "../lib/format";

type Sort = "risk" | "truck" | "age";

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

  return (
    <>
      <PageHeader
        title="Fleet"
        lead="Every truck's probability of a Component X failure within 48 time steps, and the workshop action with the lowest expected cost under SCANIA's cost matrix. Updates as readouts arrive."
      />

      {fleet.isError && <ErrorNote error={fleet.error} />}

      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <Kpi label="Trucks assessed" value={num(assessed.length, 0)} hint={`${num((fleet.data ?? []).length, 0)} known to the platform`} />
        <Kpi
          label="Need workshop action"
          value={num(acting, 0)}
          hint={assessed.length ? `${pct(acting / assessed.length)} of the fleet` : undefined}
          tone={acting ? "var(--color-act)" : undefined}
        />
        <Kpi label="Send in now" value={num(counts[4], 0)} tone={counts[4] ? "var(--color-urgent)" : undefined} hint="Earliest window is the cheapest decision" />
        <Kpi
          label="Mean risk, 48 steps"
          value={pct(meanRisk, 1)}
          hint={
            drift.data ? (
              <Link to="/models" className="hover:text-text">
                Data drift: <span className="text-text">{drift.data.status}</span>
              </Link>
            ) : undefined
          }
        />
      </div>

      <Panel title="Recommended actions" className="mt-4" aside="Click a segment to filter">
        {assessed.length ? (
          <>
            <div className="flex h-3 overflow-hidden rounded-full bg-line">
              {counts.map((c, k) =>
                c ? (
                  <button
                    key={k}
                    title={`${ACTION_LONG[k]}: ${c}`}
                    onClick={() => setAction(action === k ? null : k)}
                    className="h-full transition-opacity"
                    style={{ width: `${(c / assessed.length) * 100}%`, background: ACTION_COLOUR[k], opacity: action === null || action === k ? 1 : 0.25 }}
                  />
                ) : null,
              )}
            </div>
            <div className="mt-3 flex flex-wrap gap-x-5 gap-y-2">
              {counts.map((c, k) => (
                <button
                  key={k}
                  onClick={() => setAction(action === k ? null : k)}
                  className={`flex items-center gap-2 text-xs ${action === null || action === k ? "text-text" : "text-faint"}`}
                >
                  <span className="size-2 rounded-sm" style={{ background: ACTION_COLOUR[k] }} />
                  {ACTION_LONG[k]}
                  <span className="num text-muted">{c}</span>
                </button>
              ))}
            </div>
          </>
        ) : (
          <div className="text-sm text-muted">No assessments yet.</div>
        )}
      </Panel>

      <Panel
        className="mt-4"
        title={
          <span>
            Trucks <span className="num ml-1 text-muted">{rows.length}</span>
            {action !== null && (
              <button onClick={() => setAction(null)} className="ml-3 text-xs text-accent hover:underline">
                {ACTION_SHORT[action]} only, clear
              </button>
            )}
          </span>
        }
        aside={
          <div className="flex items-center gap-3">
            <label className="flex items-center gap-2 rounded-md border border-line bg-ink px-2 py-1">
              <Search className="size-3.5" />
              <input
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Truck id"
                inputMode="numeric"
                className="w-24 bg-transparent text-xs text-text outline-none placeholder:text-faint"
              />
            </label>
            <label className="flex items-center gap-1.5">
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
          <div className="h-40 animate-pulse rounded bg-raised" />
        ) : rows.length === 0 ? (
          <Empty>
            {assessed.length ? "No truck matches the filter." : "No trucks yet. Start the simulator and gateway, or score a file."}
          </Empty>
        ) : (
          <div className="-mx-4 -my-4 overflow-x-auto">
            <table className="w-full min-w-[760px] text-sm">
              <thead>
                <tr className="border-b border-line text-left">
                  {["Truck", "Risk within 48 steps", "Recommended action", "Likely failure windows (90%)", "Age", "Assessed"].map((h) => (
                    <th key={h} className="label px-4 py-2.5 font-normal">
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
                    className="cursor-pointer border-b border-line/60 transition hover:bg-raised"
                  >
                    <td className="num px-4 py-2.5">
                      <Link to={`/trucks/${t.vehicle_id}`} className="hover:text-accent" onClick={(e) => e.stopPropagation()}>
                        {t.vehicle_id}
                      </Link>
                    </td>
                    <td className="px-4 py-2.5">
                      <RiskBar risk={t.risk_48} />
                    </td>
                    <td className="px-4 py-2.5">
                      <ActionBadge window={t.alert_window} />
                    </td>
                    <td className="px-4 py-2.5">
                      <WindowCells set={t.window_set} alert={t.alert_window} />
                    </td>
                    <td className="num px-4 py-2.5 text-muted">{num(t.time_step, 1)}</td>
                    <td className="px-4 py-2.5 text-xs text-muted">{ago(t.scored_at)}</td>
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
