import { Trophy, Workflow, SlidersHorizontal, BarChart3, LineChart as LineIcon, Network, Info, ShieldCheck } from "lucide-react";
import { Card, PageHead, Stat, Hud, Progress, Fade, Badge } from "../ui";
import { LineChart } from "../ui/charts";
import { swatch } from "../components.jsx";
import { CLASS_NAMES } from "../engine/pipeline.js";
import { CLASS_INFO } from "../engine/client.js";
import meta from "../data/meta.json";
import ArchitectureDiagram from "../ArchitectureDiagram.jsx";

const ev = meta.evaluation;
const pc = ev.competition.per_class;
const REPO = "https://github.com/nitya-prakash-pandey-2005/dl-genai-project-26-t3";

export default function Model() {
  const journey = meta.journey.map(([v, s]) => ({ v, lb: s, cutoff: meta.leaderboard.cutoff }));
  return (
    <div>
      <PageHead kicker="Model card" title="ConvNeXt-Tiny U-Net"
        sub="The best single model of the SurfaceGuard project: a U-Net with an ImageNet-pretrained ConvNeXt-Tiny encoder and a presence head, trained on the training strips plus pseudo-labelled test strips (third self-training round)." />
      <div className="grid g4 keep-2" style={{ marginBottom: 16 }}>
        <Card className="tight"><Stat value={meta.leaderboard.final.toFixed(5)} label="Final Kaggle leaderboard (its ensemble)" tone="green" /></Card>
        <Card className="tight"><Stat value={ev.competition.official.toFixed(4)} label={`Official score, ${ev.n_strips} holdout strips`} /></Card>
        <Card className="tight"><Stat value={ev.competition.strict.toFixed(4)} label="Strict score, same strips" /></Card>
        <Card className="tight"><Stat value={meta.model.params_m} unit="M" label="Parameters" /></Card>
      </div>
      <div className="grid g-12">
        <Fade className="span-7"><Card title="How a strip is processed" icon={Workflow} style={{ height: "100%" }}>
          <ol className="steps">
            <li><b>Normalise</b> the grayscale strip with the training statistics (mean 0.344, std 0.186).</li>
            <li><b>Upscale 2×</b> to 256 × 1600 and cut three overlapping 256 × 800 windows.</li>
            <li><b>Predict</b> each window as is, flipped horizontally and flipped vertically; undo the flips and average (test-time augmentation).</li>
            <li><b>Stitch</b> the windows, average-pool back to 128 × 800; presence = maximum over windows.</li>
            <li><b>Decide</b> per class: the presence probability gates the class, pixels above the class threshold are kept, and regions that are too small or never confident enough are removed.</li>
            <li><b>Encode</b> each mask as run-length pairs (1-based, column by column), the competition's submission format.</li>
          </ol>
          <div className="callout small" style={{ marginTop: 12 }}><ShieldCheck size={17} color="var(--green)" /><span>The model runs in your browser with ONNX Runtime Web (WebGPU or WebAssembly). Uploaded images are never sent anywhere.</span></div>
        </Card></Fade>
        <Fade className="span-5" delay={0.04}><Card title="Decision rules" icon={SlidersHorizontal} right={<Hud>tuned in v19</Hud>} style={{ height: "100%" }}>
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
          <p className="small muted" style={{ marginTop: 10 }}>Tuned on the similarity-weighted holdout at the estimated test class mix (defect_b ≈ {Math.round(meta.estimated_test_prior.defect_b * 100)}% of test strips vs. 2.4% in training).</p>
        </Card></Fade>

        <Fade className="span-7" delay={0.06}><Card title={`Per-class quality on ${ev.n_strips} holdout strips`} icon={BarChart3} right={<Badge tone="violet">never used in training</Badge>}>
          <div className="stack">
            {CLASS_NAMES.map((c) => (
              <div key={c} className="quality-row">
                <span className="row" style={{ gap: 8 }}><i className="dot-sw lg" style={swatch(c)} /><span><b>{c}</b><div className="tiny muted">{CLASS_INFO[c]} · {pc[c].positives} defective strips</div></span></span>
                <div className="quality-bars">
                  <div><span className="tiny muted">Dice {pc[c].fg_dice.toFixed(2)}</span><Progress value={pc[c].fg_dice * 100} /></div>
                  <div><span className="tiny muted">Found {(pc[c].detected * 100).toFixed(0)}%</span><Progress value={pc[c].detected * 100} color="var(--green)" /></div>
                  <div><span className="tiny muted">False alarms {(pc[c].false_alarm * 100).toFixed(1)}%</span><Progress value={pc[c].false_alarm * 100} color="var(--rose)" /></div>
                </div>
              </div>
            ))}
            <p className="small muted">Dice is measured on defective strips; false alarms are the share of clean strips where the class was predicted. Competition rules: strict {ev.competition.strict.toFixed(4)}, foreground Dice {ev.competition.fg_dice.toFixed(3)}, empty accuracy {ev.competition.empty_acc.toFixed(3)}; plain 0.5 rules: strict {ev.plain.strict.toFixed(4)}.</p>
          </div>
        </Card></Fade>
        <Fade className="span-5" delay={0.08}><Card title="Leaderboard journey" icon={LineIcon} right={<Hud>v1 → v19</Hud>} style={{ height: "100%" }}>
          <LineChart data={journey} xKey="v" fmtX={(v) => v} fmtY={(v) => v.toFixed(2)} height={210} yMin={0.2} yMax={0.8}
            lines={[{ key: "lb", label: "Leaderboard", color: "#22d3ee", fill: true, glow: true }, { key: "cutoff", label: "Course cut-off", color: "#7d86a8" }]} />
          <p className="small muted" style={{ marginTop: 8 }}>Cyan: leaderboard score per version, from 0.273 (empty masks) to 0.72090. Grey: course cut-off 0.65. Leaderboard top {meta.leaderboard.top}.</p>
        </Card></Fade>

        <Fade className="span-12" delay={0.1}><Card title="Architecture" icon={Network} className="glow" right={<Hud>U-Net · ConvNeXt-Tiny encoder · 3 skips</Hud>}>
          <ArchitectureDiagram />
          <p className="tiny muted arch-hint" style={{ marginTop: 8 }}>Swipe the diagram sideways to see all of it.</p>
        </Card></Fade>
        <Fade className="span-12" delay={0.12}><Card title="About" icon={Info}>
          <div className="grid g2">
            <div className="stack-sm small text-2">
              <p><b>Task.</b> Semantic segmentation of four steel-surface defect types in 128 × 800 grayscale line-scan strips. Score per (image, class) pair: 0.7 × foreground Dice + 0.2 × false-positive score + 0.1 × empty accuracy.</p>
              <p><b>Training.</b> AdamW (lr 3 × 10⁻⁴), 1-epoch warmup + cosine, positive-weighted BCE + Dice on defective pairs + presence BCE, flips and test-matched noise, 2× resolution crops, EMA weights. Best of {meta.model.epochs} epochs at epoch {meta.model.best_epoch}.</p>
            </div>
            <div className="stack-sm small text-2">
              <p><b>Limits.</b> Trained only on 128 × 800 strips from one camera; other images are resized and the result is not meaningful. The thin, rare classes (defect_a, defect_b) are the hardest.</p>
              <p><b>Project.</b> Introduction to Deep Learning &amp; GenAI (T3-2026) · Nitya Prakash Pandey (24f1001238) · <a className="link" href={REPO} target="_blank" rel="noreferrer">code, notebooks and report on GitHub</a>.</p>
            </div>
          </div>
        </Card></Fade>
      </div>
    </div>
  );
}
