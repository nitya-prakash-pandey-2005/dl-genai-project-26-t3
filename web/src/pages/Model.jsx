import { Workflow, SlidersHorizontal, BarChart3, Network, Info, ShieldCheck, Dumbbell } from "lucide-react";
import { Card, PageHead, Hud, Badge } from "../ui";
import { Bars, CountUp } from "../kit2.jsx";
import { swatch } from "../components.jsx";
import { CLASS_NAMES } from "../engine/pipeline.js";
import { CLASS_INFO } from "../engine/client.js";
import meta from "../data/meta.json";
import ArchitectureDiagram from "../ArchitectureDiagram.jsx";

const ev = meta.evaluation;
const pc = ev.competition.per_class;
const STEPS = [
  ["Normalise", "the grayscale strip with the training statistics (mean 0.344, std 0.186)."],
  ["Upscale 2×", "to 256 × 1600 and cut three overlapping 256 × 800 windows."],
  ["Predict", "each window as it is, flipped left–right and flipped upside down; undo the flips and average."],
  ["Stitch", "the windows and average-pool back to 128 × 800; presence is the maximum over the windows."],
  ["Decide", "per class: the presence gate, the pixel threshold, then remove regions that are too small or never confident."],
  ["Encode", "each mask as run-length pairs, 1-based and column by column: the submission format."],
];

export default function Model() {
  return (
    <div>
      <PageHead kicker="Learn" title="ConvNeXt-Tiny U-Net"
        sub="The best single model of the project: a U-Net whose encoder is an ImageNet-pretrained ConvNeXt-Tiny, plus a presence head, trained on the training strips and 2,918 pseudo-labelled test strips." />
      <div className="kpi-strip">
        <div><b className="num grad-text"><CountUp value={0.7209} decimals={4} /></b><span>final leaderboard, its 6-model ensemble</span></div>
        <div><b className="num"><CountUp value={ev.competition.official} decimals={4} /></b><span>official score of this model, {ev.n_strips} holdout strips</span></div>
        <div><b className="num"><CountUp value={ev.competition.strict} decimals={4} /></b><span>strict score, same strips</span></div>
        <div><b className="num"><CountUp value={meta.model.params_m} decimals={2} /> M</b><span>parameters, 64 MB on disk</span></div>
      </div>

      <div className="grid g-12">
        <Card className="span-12 glow" title="Architecture" icon={Network} right={<Hud>U-Net with a ConvNeXt-Tiny encoder</Hud>}>
          <ArchitectureDiagram />
          <p className="tiny muted arch-hint" style={{ marginTop: 8 }}>Swipe the diagram sideways to see all of it.</p>
        </Card>

        <Card className="span-7" title="How a strip is processed" icon={Workflow}>
          <ol className="steps-rich">
            {STEPS.map(([h, t]) => <li key={h}><b>{h}</b> {t}</li>)}
          </ol>
          <div className="callout small" style={{ marginTop: 12 }}><ShieldCheck size={17} color="var(--green)" /><span>All of this runs in your browser with ONNX Runtime Web, on WebGPU or WebAssembly. Uploaded images never leave your device.</span></div>
        </Card>
        <Card className="span-5" title="Decision rules" icon={SlidersHorizontal} right={<a className="small link" href="#/playground">Try them</a>}>
          <div className="table-wrap">
            <table className="table">
              <thead><tr><th>Class</th><th>Gate</th><th>Pixel</th><th>Peak</th><th>Min px</th></tr></thead>
              <tbody>
                {CLASS_NAMES.map((c) => {
                  const r = meta.rules[c];
                  return (
                    <tr key={c}>
                      <td><span className="row" style={{ gap: 6 }}><i className="dot-sw" style={swatch(c)} />{c}</span></td>
                      <td>{r.cls_threshold || "–"}</td><td>{r.pixel_threshold}</td><td>{r.component_threshold || "–"}</td><td>{r.min_area || "–"}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          <p className="small text-2" style={{ marginTop: 10 }}>Tuned on the similarity-weighted holdout at the estimated test class mix, where defect_b is in about {Math.round(meta.estimated_test_prior.defect_b * 100)}% of strips (2.4% in training).</p>
        </Card>

        <Card className="span-7" title={`Quality per class on ${ev.n_strips} unseen strips`} icon={BarChart3} right={<Badge tone="violet">holdout split</Badge>}>
          <div className="quality-grid">
            <div>
              <b className="small">Dice on defective strips</b>
              <Bars max={1} labelWidth={84} rows={CLASS_NAMES.map((c) => ({ label: c, value: pc[c].fg_dice, display: pc[c].fg_dice.toFixed(2), color: swatch(c).background }))} />
            </div>
            <div>
              <b className="small">Defective strips found</b>
              <Bars max={1} labelWidth={84} rows={CLASS_NAMES.map((c) => ({ label: c, value: pc[c].detected, display: `${(pc[c].detected * 100).toFixed(0)}%`, color: "var(--green)" }))} />
            </div>
            <div>
              <b className="small">False alarms on clean strips</b>
              <Bars max={0.2} labelWidth={84} rows={CLASS_NAMES.map((c) => ({ label: c, value: pc[c].false_alarm, display: `${(pc[c].false_alarm * 100).toFixed(1)}%`, color: "var(--rose)" }))} />
            </div>
          </div>
          <p className="small text-2" style={{ marginTop: 10 }}>{CLASS_NAMES.map((c) => `${c}: ${pc[c].positives} defective strips`).join(", ")}. With the plain 0.5 rules the strict score drops from {ev.competition.strict.toFixed(4)} to {ev.plain.strict.toFixed(4)}.</p>
        </Card>
        <Card className="span-5" title="How it was trained" icon={Dumbbell}>
          <div className="spec-list small">
            <div><span>Loss</span><b>weighted BCE + Dice on defective pairs + presence BCE</b></div>
            <div><span>Optimiser</span><b>AdamW, lr 3 × 10⁻⁴, 1-epoch warmup + cosine</b></div>
            <div><span>Data</span><b>9,114 training strips + 2,918 pseudo-labelled test strips</b></div>
            <div><span>Input</span><b>2× upscaled 256 × 800 crops, flips, test-matched noise</b></div>
            <div><span>Epochs</span><b>best of {meta.model.epochs} at epoch {meta.model.best_epoch}, batch 16, EMA weights</b></div>
            <div><span>Hardware</span><b>Kaggle, Tesla T4, mixed precision</b></div>
          </div>
        </Card>

        <Card className="span-12" title="What the defect types look like" icon={Info}>
          <div className="grid g4 keep-2">
            {CLASS_NAMES.map((c) => (
              <div key={c} className="class-chip-card" style={{ "--tone": swatch(c).background }}>
                <i className="dot-sw lg" style={swatch(c)} /><b>{c}</b><span className="small text-2">{CLASS_INFO[c]}</span>
              </div>
            ))}
          </div>
        </Card>
      </div>
    </div>
  );
}
