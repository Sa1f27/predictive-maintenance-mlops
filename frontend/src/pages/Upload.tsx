import { useMutation } from "@tanstack/react-query";
import { Download, FileSpreadsheet, FlaskConical, UploadCloud, X } from "lucide-react";
import { Fragment, useState, type DragEvent } from "react";
import { api, type UploadResult } from "../api";
import { PageHeader } from "../components/Shell";
import { ActionBadge, Button, ErrorNote, Kpi, Panel, RiskBar, WindowCells } from "../components/ui";
import { describeFeature, num } from "../lib/format";

const SAMPLE_READOUTS = "/samples/test_operational_readouts_sample.csv";
const SAMPLE_SPECS = "/samples/test_specifications_sample.csv";

type Slot = { file: File | null; label: string; hint: string };

function DropZone({ slot, onFile }: { slot: Slot; onFile: (f: File | null) => void }) {
  const [over, setOver] = useState(false);
  const onDrop = (e: DragEvent) => {
    e.preventDefault();
    setOver(false);
    const file = e.dataTransfer.files[0];
    if (file) onFile(file);
  };
  return (
    <label
      onDragOver={(e) => {
        e.preventDefault();
        setOver(true);
      }}
      onDragLeave={() => setOver(false)}
      onDrop={onDrop}
      className={`flex cursor-pointer flex-col gap-2 rounded-lg border border-dashed px-4 py-5 transition ${
        over ? "border-night bg-accent/15" : "border-line-strong hover:border-muted"
      }`}
    >
      <input type="file" accept=".csv,text/csv" className="hidden" onChange={(e) => onFile(e.target.files?.[0] ?? null)} />
      <div className="flex items-center gap-2 text-sm font-medium">
        {slot.file ? <FileSpreadsheet className="size-4 text-accent-ink" /> : <UploadCloud className="size-4 text-muted" />}
        {slot.label}
      </div>
      {slot.file ? (
        <div className="flex items-center justify-between gap-2 text-xs">
          <span className="num truncate text-text">{slot.file.name}</span>
          <span className="flex items-center gap-2 text-muted">
            {num(slot.file.size / 1024, 0)} KB
            <button
              type="button"
              onClick={(e) => {
                e.preventDefault();
                onFile(null);
              }}
              className="hover:text-text"
              aria-label="Remove file"
            >
              <X className="size-3.5" />
            </button>
          </span>
        </div>
      ) : (
        <div className="text-xs text-muted">{slot.hint}</div>
      )}
    </label>
  );
}

function toCsv(result: UploadResult): string {
  const header = ["vehicle_id", "time_step", "risk_48", "recommended_action", "likely_windows", "expected_saving", "top_driver"];
  const rows = result.scores.map((s) =>
    [s.vehicle_id, s.time_step, s.risk_48.toFixed(4), s.recommended_action, s.likely_windows.join("; "), s.expected_saving_against_no_action, s.drivers[0]?.feature ?? ""]
      .map((v) => `"${String(v).replace(/"/g, '""')}"`)
      .join(","),
  );
  return [header.join(","), ...rows].join("\n");
}

export function UploadPage() {
  const [readouts, setReadouts] = useState<File | null>(null);
  const [specs, setSpecs] = useState<File | null>(null);
  const [open, setOpen] = useState<number | null>(null);
  const score = useMutation({ mutationFn: ({ r, s }: { r: Blob; s: Blob }) => api.upload(r, s) });

  const useSamples = async () => {
    const [r, s] = await Promise.all([fetch(SAMPLE_READOUTS).then((x) => x.blob()), fetch(SAMPLE_SPECS).then((x) => x.blob())]);
    setReadouts(new File([r], "test_operational_readouts_sample.csv", { type: "text/csv" }));
    setSpecs(new File([s], "test_specifications_sample.csv", { type: "text/csv" }));
    score.reset();
  };

  const download = () => {
    if (!score.data) return;
    const url = URL.createObjectURL(new Blob([toCsv(score.data)], { type: "text/csv" }));
    const a = Object.assign(document.createElement("a"), { href: url, download: "component_x_scores.csv" });
    a.click();
    URL.revokeObjectURL(url);
  };

  const result = score.data;
  const acting = result?.scores.filter((s) => s.alert_window > 0).length ?? 0;

  return (
    <>
      <PageHeader
        title="Score a file"
        lead="Upload readouts in SCANIA's published format and get each truck's risk, recommended action and drivers, scored at its last readout by the champion model. Files are scored in memory and not stored."
      />

      <Panel
        title="Files"
        aside={
          <span className="flex items-center gap-3">
            <a href={SAMPLE_READOUTS} download className="hover:text-text">
              readouts sample
            </a>
            <a href={SAMPLE_SPECS} download className="hover:text-text">
              specifications sample
            </a>
          </span>
        }
      >
        <div className="grid gap-3 md:grid-cols-2">
          <DropZone
            slot={{ file: readouts, label: "Operational readouts", hint: "vehicle_id, time_step and the 105 sensor columns (171_0 ... 397_35)" }}
            onFile={(f) => {
              setReadouts(f);
              score.reset();
            }}
          />
          <DropZone
            slot={{ file: specs, label: "Specifications", hint: "vehicle_id and Spec_0 ... Spec_7, one row per truck" }}
            onFile={(f) => {
              setSpecs(f);
              score.reset();
            }}
          />
        </div>
        <div className="mt-4 flex flex-wrap items-center gap-3">
          <Button disabled={!readouts || !specs || score.isPending} onClick={() => readouts && specs && score.mutate({ r: readouts, s: specs })}>
            {score.isPending ? "Scoring" : "Score trucks"}
          </Button>
          <Button variant="ghost" onClick={useSamples}>
            <FlaskConical className="size-4" /> Use 12 held-out test trucks
          </Button>
          <span className="text-xs text-muted">Up to 2,000 trucks or 25 MB per file.</span>
        </div>
      </Panel>

      {score.isError && (
        <div className="mt-4">
          <ErrorNote error={score.error} />
        </div>
      )}

      {result && (
        <>
          <div className="mt-4 grid grid-cols-2 gap-3 lg:grid-cols-4">
            <Kpi label="Trucks scored" value={num(result.trucks, 0)} hint={`${num(result.readouts, 0)} readouts`} />
            <Kpi label="Need workshop action" value={num(acting, 0)} tone={acting ? "var(--color-act)" : undefined} />
            <Kpi label="Highest risk" value={`${((result.scores[0]?.risk_48 ?? 0) * 100).toFixed(0)}%`} hint={`Truck ${result.scores[0]?.vehicle_id ?? ""}`} />
            <Kpi label="Model" value={`v${result.model_version}`} hint="The champion in service" />
          </div>

          <Panel
            title="Results, riskiest first"
            className="mt-4"
            aside={
              <button onClick={download} className="inline-flex items-center gap-1.5 hover:text-text">
                <Download className="size-3.5" /> Download CSV
              </button>
            }
          >
            <div className="-mx-5 -mb-5 overflow-x-auto">
              <table className="w-full min-w-[760px] text-sm">
                <thead>
                  <tr className="border-y border-line bg-raised/60 text-left">
                    {["Truck", "Risk within 48 steps", "Recommended action", "Likely windows (90%)", "Expected saving", "Age"].map((h) => (
                      <th key={h} className="px-5 py-2.5 text-xs font-medium text-muted">
                        {h}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {result.scores.map((s) => (
                    <Fragment key={s.vehicle_id}>
                      <tr onClick={() => setOpen(open === s.vehicle_id ? null : s.vehicle_id)} className="cursor-pointer border-b border-line/60 hover:bg-raised">
                        <td className="num px-4 py-2.5">{s.vehicle_id}</td>
                        <td className="px-4 py-2.5">
                          <RiskBar risk={s.risk_48} />
                        </td>
                        <td className="px-4 py-2.5">
                          <ActionBadge window={s.alert_window} />
                        </td>
                        <td className="px-4 py-2.5">
                          <WindowCells set={s.window_set} alert={s.alert_window} />
                        </td>
                        <td className="num px-4 py-2.5">{num(s.expected_saving_against_no_action, 1)}</td>
                        <td className="num px-4 py-2.5 text-muted">{num(s.time_step, 1)}</td>
                      </tr>
                      {open === s.vehicle_id && (
                        <tr className="border-b border-line/60 bg-raised/50">
                          <td colSpan={6} className="px-4 py-3">
                            <div className="label mb-2">Main drivers</div>
                            <ul className="grid gap-1.5 text-xs md:grid-cols-2">
                              {s.drivers.map((d) => (
                                <li key={d.feature} className="flex justify-between gap-4">
                                  <span>{describeFeature(d.feature)}</span>
                                  <span style={{ color: d.contribution > 0 ? "var(--color-act)" : "var(--color-ok)" }}>
                                    {d.contribution > 0 ? "raises" : "lowers"} risk
                                  </span>
                                </li>
                              ))}
                            </ul>
                          </td>
                        </tr>
                      )}
                    </Fragment>
                  ))}
                </tbody>
              </table>
            </div>
          </Panel>
        </>
      )}
    </>
  );
}
