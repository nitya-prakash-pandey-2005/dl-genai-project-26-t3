import { useCallback, useEffect, useMemo, useState } from "react";
import { SlidersHorizontal, Images, RotateCcw, Target, Copy } from "lucide-react";
import { Card, Seg, PageHead, Badge, Progress, Hud, toast } from "../ui";
import { DropZone, ModelBanner, Legend, swatch } from "../components.jsx";
import { CompareSlider, RangeField, Tabs } from "../kit2.jsx";
import { analyse, decodeToGray, grayImage, overlayImage, rleDecode, useModel } from "../engine/client.js";
import { CLASS_NAMES, PLAIN_RULES, applyRules, summarise } from "../engine/pipeline.js";
import meta from "../data/meta.json";
import EXAMPLES from "../data/examples.json";

const clone = (r) => JSON.parse(JSON.stringify(r));
const PRESETS = { competition: meta.rules, plain: PLAIN_RULES };

function dice(pred, truth) {
  let i = 0, p = 0, t = 0;
  for (let k = 0; k < pred.length; k++) { const a = pred[k], b = truth[k]; i += a & b; p += a; t += b; }
  return { i, p, t, dice: p + t ? (2 * i) / (p + t) : 1 };
}
// strict pair score: defective pair -> Dice, empty pair -> 1 only if nothing is predicted
const pairScore = (d) => (d.t > 0 ? d.dice : d.p === 0 ? 1 : 0);

export default function Playground() {
  const model = useModel();
  const [strip, setStrip] = useState(null);   // { gray, name, truth: [masks] | null }
  const [probs, setProbs] = useState(null);   // { seg, cls }
  const [rules, setRules] = useState(clone(meta.rules));
  const [cls, setCls] = useState("defect_a");
  const [busy, setBusy] = useState(false);

  const runOn = useCallback(async (s) => {
    setStrip(s); setProbs(null);
    if (model.phase !== "ready") return;
    setBusy(true);
    try {
      const r = await analyse(s.gray, { tta: model.backend === "webgpu", rules: meta.rules });
      setProbs({ seg: r.seg, cls: r.cls });
    } catch (e) { toast(e.message || "Inference failed.", "warn"); }
    finally { setBusy(false); }
  }, [model.phase, model.backend]);

  const pickExample = async (e) => {
    const d = await decodeToGray(e.file);
    runOn({ gray: d.gray, name: e.id, truth: CLASS_NAMES.map((c) => rleDecode(e.truth_rle[c] || "")) });
  };
  const pickUpload = async (f) => {
    try { const d = await decodeToGray(f[0]); runOn({ gray: d.gray, name: f[0].name.replace(/\.[^.]+$/, ""), truth: null }); }
    catch { toast("That file could not be read as an image.", "warn"); }
  };
  // start with a two-defect example once the model is ready
  useEffect(() => { if (!strip && model.phase === "ready") pickExample(EXAMPLES.find((e) => e.truth.length > 1) || EXAMPLES[0]); }, [model.phase]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => { if (strip && !probs && !busy && model.phase === "ready") runOn(strip); }, [model.phase]); // eslint-disable-line react-hooks/exhaustive-deps

  const live = useMemo(() => {
    if (!probs) return null;
    const masks = applyRules(probs.seg, probs.cls, rules);
    return { masks, rows: summarise(probs.seg, probs.cls, masks) };
  }, [probs, rules]);
  const baseline = useMemo(() => (probs ? applyRules(probs.seg, probs.cls, meta.rules) : null), [probs]);
  const scores = useMemo(() => {
    if (!live || !strip?.truth) return null;
    const now = CLASS_NAMES.map((_, c) => dice(live.masks[c], strip.truth[c]));
    const ref = CLASS_NAMES.map((_, c) => dice(baseline[c], strip.truth[c]));
    const mean = (a) => a.reduce((s, d) => s + pairScore(d), 0) / a.length;
    return { now, strip: mean(now), ref: mean(ref) };
  }, [live, baseline, strip]);

  const left = useMemo(() => (strip ? (strip.truth ? overlayImage(strip.gray, strip.truth) : grayImage(strip.gray)) : null), [strip]);
  const right = useMemo(() => (strip && live ? overlayImage(strip.gray, live.masks) : null), [strip, live]);
  const set = (key, v) => setRules((r) => ({ ...r, [cls]: { ...r[cls], [key]: v } }));
  const r = rules[cls];
  const ci = CLASS_NAMES.indexOf(cls);
  const changed = JSON.stringify(rules) !== JSON.stringify(meta.rules);

  return (
    <div>
      <PageHead kicker="Inspect" title="Rule playground"
        sub="The network gives a probability per pixel; four rules per class turn it into a mask. Run the model once, then move the rules and watch the masks, and the score against the true masks, change instantly."
        right={changed ? <Badge tone="amber">custom rules</Badge> : <Badge tone="green">competition rules</Badge>} />
      <ModelBanner />
      <div className="grid g-12">
        <div className="span-7 stack">
          <Card title={strip ? `Strip ${strip.name}` : "Strip"} icon={Target} className="glow"
            right={strip?.truth ? <Hud>left: true masks · right: your rules</Hud> : strip ? <Hud>left: strip · right: your rules</Hud> : null}>
            {strip && right ? (
              <div className="stack">
                <CompareSlider before={left} after={right} labelBefore={strip.truth ? "Ground truth" : "Strip"} labelAfter="Prediction" />
                <Legend compact />
                {scores ? (
                  <div className="score-compare">
                    <div><span className="tiny muted">Score on this strip, your rules</span><b className="num big">{scores.strip.toFixed(3)}</b></div>
                    <div><span className="tiny muted">with the competition rules</span><b className="num">{scores.ref.toFixed(3)}</b></div>
                    <div><span className="tiny muted">difference</span><b className={`num ${scores.strip >= scores.ref ? "c-good" : "c-bad"}`}>{scores.strip >= scores.ref ? "+" : ""}{(scores.strip - scores.ref).toFixed(3)}</b></div>
                  </div>
                ) : <p className="tiny muted">Uploaded strips have no ground truth, so no score is shown. Pick an example to see one.</p>}
              </div>
            ) : (
              <div className="empty">{busy ? "Running the model…" : model.phase === "ready" ? "Pick an example or upload a strip." : "The model is loading…"}</div>
            )}
            {busy && <div style={{ marginTop: 10 }}><Progress value={60} /></div>}
          </Card>
          <Card title="Per class on this strip" icon={SlidersHorizontal}>
            {live ? (
              <div className="list">
                {live.rows.map((row, c) => (
                  <button key={row.defect} className={`li class-row ${cls === row.defect ? "sel" : ""}`} onClick={() => setCls(row.defect)}>
                    <i className="dot-sw lg" style={swatch(row.defect)} />
                    <span className="grow">
                      <div className="t">{row.defect}</div>
                      <div className="s">presence {row.presence.toFixed(3)} · {row.present ? `${row.area.toLocaleString()} px, ${row.regions} region${row.regions > 1 ? "s" : ""}` : "empty mask"}
                        {scores && (strip.truth[c].some((v) => v) ? ` · Dice ${scores.now[c].dice.toFixed(3)}` : row.present ? " · false alarm" : " · correctly empty")}</div>
                    </span>
                    <Badge tone={row.present ? "rose" : "muted"} dot={row.present}>{row.present ? `${row.areaPct.toFixed(2)}%` : "none"}</Badge>
                  </button>
                ))}
              </div>
            ) : <div className="empty">Results appear after the model has run.</div>}
          </Card>
        </div>

        <div className="span-5 stack">
          <Card title="Rules" icon={SlidersHorizontal} right={
            <button className="btn sm ghost" disabled={!changed} onClick={() => setRules(clone(meta.rules))}><RotateCcw size={14} />Reset</button>}>
            <div className="stack">
              <Tabs value={cls} onChange={setCls} tabs={CLASS_NAMES.map((c) => ({ value: c, label: c }))} />
              <div className="rule-head row" style={{ gap: 8 }}><i className="dot-sw lg" style={swatch(cls)} /><span className="small text-2">Rules for <b>{cls}</b>{live ? ` · presence ${live.rows[ci].presence.toFixed(3)}` : ""}</span></div>
              <RangeField label="Presence gate" value={r.cls_threshold} min={0} max={0.95} step={0.05} onChange={(v) => set("cls_threshold", v)}
                fmt={(v) => (v ? v.toFixed(2) : "off")} hint="If the strip-level presence probability is below this, the whole mask is empty." />
              <RangeField label="Pixel threshold" value={r.pixel_threshold} min={0.05} max={0.95} step={0.05} onChange={(v) => set("pixel_threshold", v)}
                fmt={(v) => v.toFixed(2)} hint="Pixels with a probability above this are marked." />
              <RangeField label="Region peak" value={r.component_threshold || 0} min={0} max={0.95} step={0.05} onChange={(v) => set("component_threshold", v)}
                fmt={(v) => (v ? v.toFixed(2) : "off")} hint="A marked region survives only if one of its pixels is above this." />
              <RangeField label="Minimum region area" value={r.min_area} min={0} max={1500} step={25} onChange={(v) => set("min_area", v)}
                fmt={(v) => (v ? `${v} px` : "off")} hint="Smaller regions are removed: one stray pixel ruins an empty pair." />
              <div className="row wrap" style={{ gap: 8 }}>
                <span className="small text-2">Presets</span>
                <Seg options={[{ value: "competition", label: "Competition" }, { value: "plain", label: "Plain 0.5" }]}
                  value={JSON.stringify(rules) === JSON.stringify(meta.rules) ? "competition" : JSON.stringify(rules) === JSON.stringify(PLAIN_RULES) ? "plain" : ""}
                  onChange={(v) => setRules(clone(PRESETS[v]))} />
                <button className="btn sm ghost" onClick={() => navigator.clipboard.writeText(JSON.stringify(rules, null, 2)).then(() => toast("Rules copied as JSON", "ok"))}><Copy size={14} />Copy JSON</button>
              </div>
            </div>
          </Card>
          <Card title="Pick a strip" icon={Images}>
            <div className="stack">
              <div className="example-strip-list">
                {EXAMPLES.map((e) => (
                  <button key={e.id} className={`example-btn ${strip?.name === e.id ? "on" : ""}`} disabled={busy || model.phase !== "ready"} onClick={() => pickExample(e)}>
                    <img src={e.file} alt={`Example strip ${e.id}`} loading="lazy" width="800" height="128" />
                    <span className="row" style={{ gap: 6 }}>
                      {e.truth.length ? e.truth.map((t) => <i key={t} className="dot-sw" style={swatch(t)} />) : <i className="dot-sw clean" />}
                      <span className="tiny">{e.truth.length ? e.truth.join(" + ") : "clean"}</span>
                    </span>
                  </button>
                ))}
              </div>
              <DropZone onFiles={pickUpload}>Or drop your own strip (no score without ground truth)</DropZone>
            </div>
          </Card>
        </div>
      </div>
    </div>
  );
}
