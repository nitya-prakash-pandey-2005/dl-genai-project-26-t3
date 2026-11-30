import { useCallback, useEffect, useMemo, useState } from "react";
import { ScanSearch, SlidersHorizontal, Images, Layers, FileCode2, Copy, Download, Image as ImageIcon } from "lucide-react";
import { Card, Seg, PageHead, Stat, Badge, Progress, Fade, Hud, toast } from "../ui";
import { DropZone, StripCanvas, Legend, ModelBanner, Verdict, swatch } from "../components.jsx";
import { analyse, decodeToGray, grayImage, overlayImage, heatImage, useModel, toCsv, downloadText, CLASS_INFO } from "../engine/client.js";
import { CLASS_NAMES, PLAIN_RULES } from "../engine/pipeline.js";
import { navigate } from "../lib/router";
import meta from "../data/meta.json";
import EXAMPLES from "../data/examples.json";

const RULES = { competition: meta.rules, plain: PLAIN_RULES };
const exampleUrl = (e) => new URL(e.file, window.location.href).href;

export default function Analyse({ query }) {
  const model = useModel();
  const [input, setInput] = useState(null);           // { gray, name, note, example }
  const [speed, setSpeed] = useState(null);           // "full" | "fast"
  const [rules, setRules] = useState("competition");
  const [busy, setBusy] = useState(0);
  const [res, setRes] = useState(null);
  const mode = speed || (model.backend === "webgpu" ? "full" : "fast");

  const load = useCallback(async (source, name, example = null) => {
    try {
      const d = await decodeToGray(source);
      setInput({ ...d, name, example });
      setRes(null);
      return d;
    } catch {
      toast("That file could not be read as an image.", "warn");
      return null;
    }
  }, []);

  const run = useCallback(async (inp = input) => {
    if (!inp) return toast("Upload a strip or pick an example first.", "warn");
    if (model.phase !== "ready") return toast("The model is still loading.", "info");
    setBusy(0.02);
    try {
      const r = await analyse(inp.gray, { tta: mode === "full", rules: RULES[rules] }, (v) => setBusy(Math.max(0.05, v)));
      setRes({ ...r, name: inp.name, mode, rules });
      // stacked layout (tablets, phones): bring the result into view
      if (window.innerWidth <= 1180) {
        requestAnimationFrame(() => {
          const el = document.getElementById("result-card");
          if (el && el.getBoundingClientRect().top > window.innerHeight * 0.6) el.scrollIntoView({ behavior: "smooth", block: "start" });
        });
      }
    } catch (e) {
      toast(e.message || "Inference failed.", "warn");
    } finally {
      setBusy(0);
    }
  }, [input, model.phase, mode, rules]);

  // ?example=<id> from the Examples page
  useEffect(() => {
    const ex = EXAMPLES.find((e) => e.id === query?.example);
    if (ex && (!input || input.example?.id !== ex.id)) load(exampleUrl(ex), ex.id, ex);
  }, [query?.example]); // eslint-disable-line react-hooks/exhaustive-deps
  // run automatically once an example is loaded and the model is ready
  useEffect(() => {
    if (input?.example && !res && !busy && model.phase === "ready" && input.autorun !== false) {
      setInput((i) => ({ ...i, autorun: false }));
      run(input);
    }
  }, [input, model.phase]); // eslint-disable-line react-hooks/exhaustive-deps

  const inputImg = useMemo(() => (input ? grayImage(input.gray) : null), [input]);
  const overlay = useMemo(() => (res && input ? overlayImage(input.gray, res.masks) : null), [res, input]);
  const heats = useMemo(() => (res ? CLASS_NAMES.map((_, c) => heatImage(res.seg, c)) : []), [res]);
  const csv = useMemo(() => (res ? toCsv(res.rows.map((r) => ({ image_id: res.name, defect_type: r.defect, mask_rle: r.rle }))) : ""), [res]);
  const found = res ? res.rows.filter((r) => r.present) : [];

  const saveOverlay = () => {
    const c = document.createElement("canvas"); c.width = 800; c.height = 128;
    c.getContext("2d").putImageData(overlay, 0, 0);
    c.toBlob((b) => { const u = URL.createObjectURL(b); const a = Object.assign(document.createElement("a"), { href: u, download: `${res.name}_overlay.png` }); a.click(); setTimeout(() => URL.revokeObjectURL(u), 2000); });
  };

  return (
    <div>
      <PageHead kicker="Inspect" title="Segment a steel strip"
        sub="Upload a 128 × 800 grayscale strip. A ConvNeXt-Tiny U-Net marks every pixel of four defect types and returns the masks in the competition's run-length format." />
      <ModelBanner />
      <div className="grid g-12">
        <div className="span-5 stack">
          <Card title="Strip" icon={ScanSearch} right={input && <Badge tone={input.example ? "violet" : "cyan"}>{input.example ? "example" : "upload"}</Badge>}>
            <div className="stack">
              <DropZone onFiles={(f) => load(f[0], f[0].name.replace(/\.[^.]+$/, ""))} />
              {input && (
                <div className="stack-sm">
                  <StripCanvas image={inputImg} label="Input strip" />
                  <div className="row between small"><span className="mono muted truncate">{input.name}</span><span className="muted nowrap">{input.width} × {input.height} px</span></div>
                  {input.note && <div className="callout warn-callout small">{input.note}</div>}
                </div>
              )}
            </div>
          </Card>
          <Card title="Settings" icon={SlidersHorizontal}>
            <div className="stack">
              <div className="field">Test-time augmentation
                <Seg options={[{ value: "full", label: "Full · 3 flips" }, { value: "fast", label: "Fast" }]} value={mode} onChange={setSpeed} />
                <span className="tiny muted">{mode === "full" ? "As in the competition: 3 windows × 3 flips (9 passes)." : "3 windows without flips (3 passes), about 3× faster."}{model.backend === "wasm" && mode === "full" ? " On CPU this takes 10–40 s." : ""}</span>
              </div>
              <div className="field">Decision rules
                <Seg options={[{ value: "competition", label: "Competition (v19)" }, { value: "plain", label: "Plain 0.5" }]} value={rules} onChange={setRules} />
                <span className="tiny muted">{rules === "competition" ? "Per-class gate, threshold and region filter tuned for the 0.72090 submission." : "Presence ≥ 0.5 and pixel probability > 0.5, no region filter."}</span>
              </div>
              <button className="btn primary block lg" disabled={!input || model.phase !== "ready" || !!busy} onClick={() => run()}>
                {busy ? `Segmenting… ${Math.round(busy * 100)}%` : "Segment defects"}
              </button>
              {!!busy && <Progress value={busy * 100} />}
            </div>
          </Card>
          <Card title="Try an example" icon={Images} right={<a className="small muted" href="#/examples">All examples</a>}>
            <div className="example-strip-list">
              {EXAMPLES.map((e) => (
                <button key={e.id} className={`example-btn ${input?.example?.id === e.id ? "on" : ""}`} onClick={() => navigate(`/analyse?example=${e.id}`)}>
                  <img src={e.file} alt={`example ${e.id}`} loading="lazy" />
                  <span className="row" style={{ gap: 6 }}>
                    {e.truth.length ? e.truth.map((t) => <i key={t} className="dot-sw" style={swatch(t)} />) : <i className="dot-sw clean" />}
                    <span className="tiny">{e.truth.length ? e.truth.join(" + ") : "clean"}</span>
                  </span>
                </button>
              ))}
            </div>
          </Card>
        </div>

        <div className="span-7 stack">
          <Fade>
            <Card id="result-card" title="Result" icon={Layers} className="glow" style={{ scrollMarginTop: 72 }} right={res && <Hud>{res.mode === "full" ? "full TTA" : "fast"} · {(res.ms / 1000).toFixed(1)} s</Hud>}>
              {res ? (
                <div className="stack">
                  <StripCanvas image={overlay} label="Detected defects" className="big" />
                  <Legend compact />
                  <Verdict rows={res.rows} />
                  <div className="grid g4 keep-2">
                    <Card className="tight"><Stat value={found.length} unit="/4" label="Defect types" tone={found.length ? "rose" : "green"} /></Card>
                    <Card className="tight"><Stat value={found.reduce((s, r) => s + r.areaPct, 0).toFixed(2)} unit="%" label="Strip area marked" /></Card>
                    <Card className="tight"><Stat value={found.reduce((s, r) => s + r.regions, 0)} label="Regions" /></Card>
                    <Card className="tight"><Stat value={(res.ms / 1000).toFixed(1)} unit="s" label="In your browser" /></Card>
                  </div>
                </div>
              ) : (
                <div className="empty">
                  <Layers size={28} style={{ margin: "0 auto 10px", opacity: 0.5 }} />
                  {input ? "Press “Segment defects” to run the model." : "Upload a strip or pick an example. The coloured masks will appear here."}
                </div>
              )}
            </Card>
          </Fade>
          {res && (
            <>
              <Card title="Per class" icon={ScanSearch}>
                <div className="list">
                  {res.rows.map((r) => (
                    <div key={r.defect} className="li class-row">
                      <i className="dot-sw lg" style={swatch(r.defect)} />
                      <span className="grow">
                        <div className="t">{r.defect} <span className="muted small">· {CLASS_INFO[r.defect]}</span></div>
                        <div className="s">presence {r.presence.toFixed(3)} · max pixel {r.maxPixel.toFixed(3)}{r.present ? ` · ${r.regions} region${r.regions > 1 ? "s" : ""} · ${r.area.toLocaleString()} px` : ""}</div>
                        <div className="presence-bar"><Progress value={r.presence * 100} color={swatch(r.defect).background} /></div>
                      </span>
                      <Badge tone={r.present ? "rose" : "muted"} dot={r.present}>{r.present ? `${r.areaPct.toFixed(2)}%` : "none"}</Badge>
                    </div>
                  ))}
                </div>
              </Card>
              <Card title="Probability maps" icon={ImageIcon} right={<Hud>before the decision rules</Hud>}>
                <div className="stack-sm">
                  {heats.map((h, c) => (
                    <div key={c} className="stack-sm">
                      <div className="row small"><i className="dot-sw" style={swatch(CLASS_NAMES[c])} />{CLASS_NAMES[c]}<span className="muted">max {res.rows[c].maxPixel.toFixed(2)}</span></div>
                      <StripCanvas image={h} label={`${CLASS_NAMES[c]} probability`} />
                    </div>
                  ))}
                </div>
              </Card>
              <Card title="Run-length encoding" icon={FileCode2} right={<Hud>competition format</Hud>}>
                <div className="stack">
                  <pre className="json rle">{csv}</pre>
                  <div className="row wrap">
                    <button className="btn sm" onClick={() => navigator.clipboard.writeText(csv).then(() => toast("Copied", "ok"), () => toast("Copy failed", "warn"))}><Copy size={15} />Copy</button>
                    <button className="btn sm" onClick={() => downloadText(`${res.name}_prediction.csv`, csv)}><Download size={15} />CSV</button>
                    <button className="btn sm" onClick={saveOverlay}><Download size={15} />Overlay PNG</button>
                  </div>
                </div>
              </Card>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
