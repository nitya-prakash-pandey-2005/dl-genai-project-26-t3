import { Info, CalendarDays, Wrench, Palette, ShieldCheck, Github, FileText, Activity } from "lucide-react";
import { Card, PageHead } from "../ui";
import { Timeline, ThemePicker, CountUp } from "../kit2.jsx";
import project from "../data/project.json";

const REPO = "https://github.com/nitya-prakash-pandey-2005/dl-genai-project-26-t3";
const STACK = [
  { group: "Training", items: ["PyTorch", "segmentation-models-pytorch", "timm (ConvNeXt-Tiny)", "Kaggle · 2 × Tesla T4", "Weights & Biases", "mixed precision + EMA"] },
  { group: "This app", items: ["ONNX export (float16 storage)", "ONNX Runtime Web", "WebGPU / WebAssembly", "React + Vite", "anime.js", "Hugging Face static Space"] },
];

export default function About() {
  return (
    <div>
      <PageHead kicker="Learn" title="About SurfaceGuard"
        sub="A course project for Introduction to Deep Learning & GenAI (T3-2026): semantic segmentation of four steel-surface defect types, built and tested on Kaggle, and deployed here." />
      <div className="grid g-12">
        <Card className="span-7 glow" title="The project" icon={Info}>
          <div className="stack small text-2">
            <p>Steel sheets are inspected by a line-scan camera that produces grayscale strips of 128 × 800 pixels. For every strip the model draws one mask per defect type, and an empty mask means the defect is absent. Scores are computed for each of the 12,000 (strip, class) test pairs and pooled.</p>
            <p>The best submission, version 19, averaged six self-trained U-Nets and scored <b className="num">0.72090</b> on the final leaderboard. This app runs its best single member, a U-Net with a ConvNeXt-Tiny encoder, with the same test-time augmentation and decision rules.</p>
            <div className="author-card">
              <span className="avatar-badge">NP</span>
              <span><b>Nitya Prakash Pandey</b><span className="small muted">Roll no. 24f1001238 · IIT Madras BS, T3-2026</span></span>
            </div>
            <div className="about-numbers">
              <div><b className="num"><CountUp value={19} /></b><span>Kaggle versions, each committed with its score</span></div>
              <div><b className="num grad-text"><CountUp value={0.7209} decimals={4} /></b><span>final leaderboard score (v19)</span></div>
              <div><b className="num"><CountUp value={project.pool.length} /></b><span>trained models compared for the final ensemble</span></div>
              <div><b className="num"><CountUp value={2918} /></b><span>test strips pseudo-labelled for self-training</span></div>
            </div>
            <div className="row wrap" style={{ gap: 8 }}>
              <a className="btn sm" href={REPO} target="_blank" rel="noreferrer"><Github size={15} />Code and notebooks</a>
              <a className="btn sm" href={`${REPO}/blob/main/reports/24f1001238_DG_T32026.pdf`} target="_blank" rel="noreferrer"><FileText size={15} />Final report</a>
              <a className="btn sm" href="https://forge.coreweave.com/wandb/24f1001238-dl-genai-project/24f1001238-t32026" target="_blank" rel="noreferrer"><Activity size={15} />Training runs (W&B)</a>
            </div>
          </div>
        </Card>
        <Card className="span-5" title="Milestones" icon={CalendarDays}>
          <Timeline items={project.milestones.map((m, k) => ({
            key: m.date, title: m.title, text: m.detail,
            right: <span className="tiny muted nowrap">{m.date}</span>,
            color: k === project.milestones.length - 1 ? "var(--pink)" : undefined,
          }))} />
        </Card>

        <Card className="span-7" title="Built with" icon={Wrench}>
          <div className="grid g2">
            {STACK.map((s) => (
              <div key={s.group} className="stack-sm">
                <b className="small">{s.group}</b>
                <div className="row wrap" style={{ gap: 6 }}>{s.items.map((i) => <span key={i} className="chip sm">{i}</span>)}</div>
              </div>
            ))}
          </div>
        </Card>
        <Card className="span-5" title="Appearance" icon={Palette}>
          <div className="stack-sm">
            <ThemePicker />
            <p className="tiny muted">Temper uses the colours steel takes on when it is heat-tinted: straw, bronze, violet and blue.</p>
          </div>
        </Card>

        <Card className="span-12" title="Privacy and limits" icon={ShieldCheck}>
          <div className="grid g2 small text-2">
            <p>Images are processed on your device by a 64 MB model that your browser downloads once and caches. Nothing you upload is sent to a server. The ten example strips come from the competition's training data.</p>
            <p>The model was trained only on 128 × 800 strips from one camera. Other images are resized and the result is not meaningful. The thin, rare classes (defect_a, defect_b) are the hardest: Dice 0.47 and 0.57 on 600 holdout strips.</p>
          </div>
        </Card>
      </div>
    </div>
  );
}
