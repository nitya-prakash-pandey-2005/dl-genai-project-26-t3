import { useEffect, useMemo, useState } from "react";
import { Play, PlayCircle, ScanSearch, CheckCircle2 } from "lucide-react";
import { Card, PageHead, Badge, Progress, Hud, toast } from "../ui";
import { StripCanvas, Legend, ModelBanner, swatch } from "../components.jsx";
import { CountUp } from "../kit2.jsx";
import { analyse, decodeToGray, overlayImage, rleDecode, useModel } from "../engine/client.js";
import { CLASS_NAMES } from "../engine/pipeline.js";
import { navigate } from "../lib/router";
import meta from "../data/meta.json";
import EXAMPLES from "../data/examples.json";

function compare(masks, truth) {
  return CLASS_NAMES.map((c, k) => {
    let i = 0, p = 0, t = 0;
    for (let x = 0; x < masks[k].length; x++) { i += masks[k][x] & truth[k][x]; p += masks[k][x]; t += truth[k][x]; }
    return { cls: c, p, t, dice: p + t ? (2 * i) / (p + t) : 1, ok: t > 0 ? null : p === 0 };
  });
}

function ExampleCard({ e, result, onRun, busy }) {
  const [gray, setGray] = useState(null);
  const truth = useMemo(() => CLASS_NAMES.map((c) => rleDecode(e.truth_rle[c] || "")), [e]);
  useEffect(() => { let live = true; decodeToGray(e.file).then((d) => live && setGray(d.gray)); return () => { live = false; }; }, [e]);
  const gt = useMemo(() => (gray ? overlayImage(gray, truth) : null), [gray, truth]);
  const pred = useMemo(() => (gray && result ? overlayImage(gray, result.masks) : null), [gray, result]);
  const cmp = useMemo(() => (result ? compare(result.masks, truth) : null), [result, truth]);
  return (
    <Card className="gallery-card">
      <div className="stack-sm">
        <div className="row between wrap" style={{ gap: 8 }}>
          <span className="row wrap" style={{ gap: 6 }}>
            {e.truth.length ? e.truth.map((t) => <span key={t} className="chip sm"><i className="dot-sw" style={swatch(t)} />{t}</span>) : <Badge tone="green" dot>clean strip</Badge>}
          </span>
          <span className="mono tiny muted">{e.id}</span>
        </div>
        <span className="tiny muted">Ground truth</span>
        <StripCanvas image={gt} label={`Ground truth of ${e.id}`} />
        {pred ? (
          <>
            <span className="tiny muted">Model prediction · {(result.ms / 1000).toFixed(1)} s</span>
            <StripCanvas image={pred} label={`Prediction for ${e.id}`} />
            <div className="row wrap" style={{ gap: 6 }}>
              {cmp.filter((d) => d.t > 0 || d.p > 0).map((d) => (
                <span key={d.cls} className={`chip sm ${d.t > 0 ? "" : "chip-bad"}`}>
                  <i className="dot-sw" style={swatch(d.cls)} />{d.cls} {d.t > 0 ? `Dice ${d.dice.toFixed(3)}` : "false alarm"}
                </span>
              ))}
              {cmp.every((d) => d.t === 0 && d.p === 0) && <span className="chip sm"><CheckCircle2 size={13} color="var(--green)" />correctly empty</span>}
            </div>
          </>
        ) : null}
        <div className="row wrap" style={{ gap: 8, marginTop: 4 }}>
          <button className="btn sm" disabled={busy} onClick={onRun}><Play size={14} />{result ? "Run again" : "Run the model"}</button>
          <button className="btn sm ghost" onClick={() => navigate(`/analyse?example=${e.id}`)}><ScanSearch size={14} />Open in Analyse</button>
        </div>
      </div>
    </Card>
  );
}

export default function Gallery() {
  const model = useModel();
  const [results, setResults] = useState({});
  const [running, setRunning] = useState(null);     // id being run
  const [all, setAll] = useState(false);

  const run = async (e) => {
    if (model.phase !== "ready") return toast("The model is still loading.", "info");
    setRunning(e.id);
    try {
      const d = await decodeToGray(e.file);
      const r = await analyse(d.gray, { tta: model.backend === "webgpu", rules: meta.rules });
      setResults((x) => ({ ...x, [e.id]: r }));
    } catch (err) { toast(err.message || "Inference failed.", "warn"); }
    finally { setRunning(null); }
  };
  const runAll = async () => {
    setAll(true);
    for (const e of EXAMPLES) await run(e);   // eslint-disable-line no-await-in-loop
    setAll(false);
    toast("All ten strips segmented", "ok");
  };

  const summary = useMemo(() => {
    const done = EXAMPLES.filter((e) => results[e.id]);
    if (!done.length) return null;
    let dSum = 0, dN = 0, eOk = 0, eN = 0;
    for (const e of done) {
      const truth = CLASS_NAMES.map((c) => rleDecode(e.truth_rle[c] || ""));
      for (const d of compare(results[e.id].masks, truth)) {
        if (d.t > 0) { dSum += d.dice; dN += 1; } else { eN += 1; eOk += d.p === 0 ? 1 : 0; }
      }
    }
    return { n: done.length, dice: dN ? dSum / dN : 0, empty: eN ? eOk / eN : 1, strict: 0.7 * (dN ? dSum / dN : 0) + 0.3 * (eN ? eOk / eN : 1) };
  }, [results]);

  return (
    <div>
      <PageHead kicker="Explore" title="Model vs. ground truth"
        sub="Ten strips from the holdout split, which the model never saw in training: two of each defect type, one with two types and one clean strip. Run the model and compare its masks with the true ones."
        right={<button className="btn primary" disabled={model.phase !== "ready" || !!running} onClick={runAll}><PlayCircle size={17} />{all ? "Running…" : "Run all 10"}</button>} />
      <ModelBanner />
      {summary && (
        <Card className="glow" style={{ marginBottom: 16 }}>
          <div className="gallery-summary">
            <div><span className="tiny muted">Strips run</span><b className="num"><CountUp value={summary.n} />/10</b></div>
            <div><span className="tiny muted">Mean Dice on defective pairs</span><b className="num"><CountUp value={summary.dice} decimals={3} /></b></div>
            <div><span className="tiny muted">Empty pairs kept empty</span><b className="num"><CountUp value={summary.empty * 100} decimals={0} />%</b></div>
            <div><span className="tiny muted">Strict score on these strips</span><b className="num grad-text"><CountUp value={summary.strict} decimals={3} /></b></div>
          </div>
          {all && <div style={{ marginTop: 12 }}><Progress value={(summary.n / 10) * 100} /></div>}
          <p className="tiny muted" style={{ marginTop: 8 }}>Ten hand-picked strips are a demo, not a benchmark: on 600 random holdout strips the same model and rules score 0.7453 strict.</p>
        </Card>
      )}
      <div className="row between wrap" style={{ marginBottom: 12, gap: 8 }}><Legend /><Hud>{model.backend === "webgpu" ? "full TTA on your GPU" : "fast mode on your CPU"}</Hud></div>
      <div className="grid g2">
        {EXAMPLES.map((e) => <ExampleCard key={e.id} e={e} result={results[e.id]} busy={!!running} onRun={() => run(e)} />)}
      </div>
    </div>
  );
}
