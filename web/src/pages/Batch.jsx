import { useMemo, useRef, useState } from "react";
import { Layers, SlidersHorizontal, Download, ListChecks, Square } from "lucide-react";
import { Card, Seg, PageHead, Stat, Badge, Progress, Hud, toast } from "../ui";
import { DropZone, StripCanvas, ModelBanner, swatch } from "../components.jsx";
import { analyse, decodeToGray, overlayImage, useModel, toCsv, downloadText } from "../engine/client.js";
import { PLAIN_RULES } from "../engine/pipeline.js";
import meta from "../data/meta.json";

const RULES = { competition: meta.rules, plain: PLAIN_RULES };
const MAX = 200;

export default function Batch() {
  const model = useModel();
  const [files, setFiles] = useState([]);
  const [speed, setSpeed] = useState("fast");
  const [rules, setRules] = useState("competition");
  const [results, setResults] = useState([]);
  const [running, setRunning] = useState(false);
  const [done, setDone] = useState(0);
  const stop = useRef(false);

  const add = (f) => {
    const all = [...files, ...f].slice(0, MAX);
    if (files.length + f.length > MAX) toast(`Only the first ${MAX} files are kept.`, "warn");
    setFiles(all); setResults([]); setDone(0);
  };

  const runAll = async () => {
    if (model.phase !== "ready") return toast("The model is still loading.", "info");
    setRunning(true); setResults([]); setDone(0); stop.current = false;
    const out = [];
    for (let k = 0; k < files.length; k++) {
      if (stop.current) break;
      const f = files[k];
      const id = f.name.replace(/\.[^.]+$/, "");
      try {
        const d = await decodeToGray(f);
        const r = await analyse(d.gray, { tta: speed === "full", rules: RULES[rules] });
        out.push({ id, rows: r.rows, ms: r.ms, note: d.note, overlay: out.length < 40 ? overlayImage(d.gray, r.masks) : null });
      } catch (e) {
        out.push({ id, error: e.message || "could not be processed" });
      }
      setResults([...out]); setDone(k + 1);
    }
    setRunning(false);
    toast(stop.current ? "Stopped" : "Batch finished", stop.current ? "info" : "ok");
  };

  const ok = results.filter((r) => !r.error);
  const defective = ok.filter((r) => r.rows.some((x) => x.present));
  const csv = useMemo(() => toCsv(ok.flatMap((r) => r.rows.map((x) => ({ image_id: r.id, defect_type: x.defect, mask_rle: x.rle })))), [results]); // eslint-disable-line react-hooks/exhaustive-deps
  const avg = ok.length ? ok.reduce((s, r) => s + r.ms, 0) / ok.length / 1000 : 0;

  return (
    <div>
      <PageHead kicker="Batch" title="Many strips → submission.csv"
        sub="Segment a folder of strips in one go. File names become the image ids of a submission.csv in the competition format (four rows per strip, empty mask written as a space)." />
      <ModelBanner />
      <div className="grid g-12">
        <div className="span-5 stack">
          <Card title="Strips" icon={Layers} right={files.length ? <Badge tone="cyan">{files.length} file{files.length > 1 ? "s" : ""}</Badge> : null}>
            <div className="stack">
              <DropZone multiple onFiles={add} />
              {files.length > 0 && (
                <div className="row between small">
                  <span className="muted truncate">{files.slice(0, 3).map((f) => f.name).join(", ")}{files.length > 3 ? ` +${files.length - 3} more` : ""}</span>
                  <button className="btn sm ghost" disabled={running} onClick={() => { setFiles([]); setResults([]); setDone(0); }}>Clear</button>
                </div>
              )}
            </div>
          </Card>
          <Card title="Settings" icon={SlidersHorizontal}>
            <div className="stack">
              <div className="field">Test-time augmentation
                <Seg options={[{ value: "fast", label: "Fast" }, { value: "full", label: "Full · 3 flips" }]} value={speed} onChange={setSpeed} />
              </div>
              <div className="field">Decision rules
                <Seg options={[{ value: "competition", label: "Competition (v19)" }, { value: "plain", label: "Plain 0.5" }]} value={rules} onChange={setRules} />
              </div>
              {running ? (
                <button className="btn block lg" onClick={() => { stop.current = true; }}><Square size={15} />Stop after this strip</button>
              ) : (
                <button className="btn primary block lg" disabled={!files.length || model.phase !== "ready"} onClick={runAll}>Segment {files.length || ""} strip{files.length === 1 ? "" : "s"}</button>
              )}
              {(running || done > 0) && (
                <div className="stack-sm">
                  <Progress value={(done / Math.max(1, files.length)) * 100} />
                  <span className="tiny muted">{done} of {files.length} done{avg ? ` · ${avg.toFixed(1)} s per strip` : ""}</span>
                </div>
              )}
            </div>
          </Card>
        </div>

        <div className="span-7 stack">
          <div className="grid g4 keep-2">
            <Card className="tight"><Stat value={ok.length} label="Strips done" /></Card>
            <Card className="tight"><Stat value={defective.length} label="With defects" tone={defective.length ? "rose" : undefined} /></Card>
            <Card className="tight"><Stat value={ok.length - defective.length} label="Clean" tone="green" /></Card>
            <Card className="tight"><Stat value={avg ? avg.toFixed(1) : "–"} unit={avg ? "s" : ""} label="Per strip" /></Card>
          </div>
          <Card title="submission.csv" icon={Download} right={<Hud>{ok.length * 4} rows</Hud>}>
            <div className="row wrap between">
              <span className="small muted">{ok.length ? "Columns image_id, defect_type, mask_rle, as in sample_submission.csv." : "Run a batch to create the file."}</span>
              <button className="btn primary sm" disabled={!ok.length || running} onClick={() => downloadText("submission.csv", csv)}><Download size={15} />Download</button>
            </div>
          </Card>
          <Card title="Results" icon={ListChecks} right={results.length > 40 ? <Hud>overlays for the first 40</Hud> : null}>
            {results.length ? (
              <div className="list">
                {results.map((r) => (
                  <div key={r.id} className="li batch-row">
                    <div className="stack-sm grow">
                      <div className="row between">
                        <span className="t mono truncate">{r.id}</span>
                        {r.error ? <Badge tone="amber">{r.error}</Badge>
                          : r.rows.some((x) => x.present)
                            ? <span className="row wrap" style={{ gap: 6, justifyContent: "flex-end" }}>{r.rows.filter((x) => x.present).map((x) => <span key={x.defect} className="chip sm"><i className="dot-sw" style={swatch(x.defect)} />{x.defect} {x.areaPct.toFixed(1)}%</span>)}</span>
                            : <Badge tone="green" dot>clean</Badge>}
                      </div>
                      {r.overlay && <StripCanvas image={r.overlay} label={`${r.id} overlay`} />}
                      {r.note && <span className="tiny muted">resized from a non-standard size</span>}
                    </div>
                  </div>
                ))}
              </div>
            ) : <div className="empty">Results appear here strip by strip.</div>}
          </Card>
        </div>
      </div>
    </div>
  );
}
