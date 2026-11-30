import { FlaskConical, GitCommit, Boxes, Trophy, Scale } from "lucide-react";
import { Card, PageHead, Hud, Badge } from "../ui";
import { LineChart } from "../ui/charts";
import { Bars, CountUp, Timeline } from "../kit2.jsx";
import project from "../data/project.json";

const GROUP = { "v17 base": "#7d8aa3", "round-3 ResNet-34": "#4ea8ff", "round-3 ConvNeXt": "#f08a4b", "3x fine-tune": "#9b5de5" };

export default function Experiments() {
  const J = project.journey;
  const chart = J.map((j) => ({ v: j.v, lb: j.lb, holdout: j.holdout }));
  const best = Math.max(...project.pool.map((p) => p.strict));
  return (
    <div>
      <PageHead kicker="Explore" title="Experiments"
        sub="Nineteen Kaggle versions, one idea at a time. Every version is committed with its score; the timeline shows what each change taught." />
      <div className="kpi-strip">
        <div><b className="num"><CountUp value={0.27337} decimals={3} /></b><span>first submission (every mask empty)</span></div>
        <div><b className="num grad-text"><CountUp value={0.7209} decimals={4} /></b><span>final leaderboard (v19)</span></div>
        <div><b className="num">+<CountUp value={0.1} decimals={2} /></b><span>largest single step (v7)</span></div>
        <div><b className="num"><CountUp value={0.0004} decimals={4} /></b><span>gap between expected and real final score</span></div>
      </div>

      <div className="grid g-12">
        <Card className="span-12" title="Leaderboard and holdout by version" icon={FlaskConical} right={<Hud>strict holdout · public leaderboard</Hud>}>
          <LineChart data={chart} xKey="v" fmtX={(v) => v} fmtY={(v) => v.toFixed(2)} height={220} yMin={0.2} yMax={0.8}
            lines={[{ key: "lb", label: "Leaderboard", color: "#e07b39", fill: true, glow: true }, { key: "holdout", label: "Holdout", color: "#4ea8ff" }]} />
          <p className="small text-2" style={{ marginTop: 8 }}>Orange: leaderboard. Blue: score on the holdout split. Up to v17 the holdout was 0.024–0.030 too optimistic; v19 re-weights it by similarity to the test set and lands within 0.0004.</p>
        </Card>

        <Card className="span-7" title="What each version changed" icon={GitCommit}>
          <Timeline items={J.map((j, k) => ({
            key: j.v,
            title: `${j.v} · ${j.change}`,
            text: j.lesson,
            color: k === J.length - 1 ? "var(--pink)" : undefined,
            right: <Badge tone={k === J.length - 1 ? "amber" : "muted"}>{j.lb.toFixed(5)}</Badge>,
          }))} />
        </Card>

        <div className="span-5 stack">
          <Card title="The three required models" icon={Scale} right={<Hud>tuned holdout score</Hud>}>
            <Bars max={0.75} labelWidth={150} rows={project.three_models.map((m, k) => ({
              label: m.name, value: m.tuned, display: m.tuned.toFixed(3), color: ["#7d8aa3", "#4ea8ff", "#9b5de5"][k],
              sub: `${m.params_m} M params · ${m.s_epoch} s/epoch · presence accuracy ${(m.pres_acc * 100).toFixed(1)}%`,
            }))} />
            <p className="takeaway small">Same data, epochs and settings. Pretraining is worth about +0.1; scSE attention adds +0.010 and the best Dice for 33% more time per epoch.</p>
          </Card>
          <Card title="Choosing the final ensemble" icon={Trophy} right={<Hud>strict, tuned rules</Hud>}>
            <Bars max={0.75} labelWidth={110} rows={project.candidates.map((c) => ({
              label: c.ensemble, value: c.weighted, display: c.weighted.toFixed(4),
              color: c.ensemble === "new+hi" ? "var(--grad)" : "var(--line-2)",
              sub: `unweighted holdout ${c.unweighted.toFixed(4)}`,
            }))} />
            <p className="takeaway small">base = 7 v17 models, new = 4 round-3 students, hi = 2 models fine-tuned at 3× resolution. The similarity-weighted holdout picked new+hi: expected 0.7213, scored 0.72090.</p>
          </Card>
        </div>

        <Card className="span-12" title="Every model in the v19 pool" icon={Boxes} right={<Hud>best holdout score, single model</Hud>}>
          <div className="row wrap" style={{ gap: 14, marginBottom: 12 }}>
            {Object.entries(GROUP).map(([g, c]) => <span key={g} className="legend-item small"><i style={{ background: c }} />{g}</span>)}
          </div>
          <Bars max={0.074} labelWidth={190} rows={[...project.pool].sort((a, b) => b.strict - a.strict).map((p) => ({
            label: p.model, value: p.strict - 0.66, display: p.strict.toFixed(4), color: GROUP[p.group],
            sub: p.strict === best ? "best single model: the one in this app" : undefined,
          }))} />
          <p className="takeaway small">Bars start at 0.66 to make the differences visible. Trained on the same data and pseudo-labels, the ConvNeXt-Tiny student beat every ResNet-34 model by about 0.013.</p>
        </Card>
      </div>
    </div>
  );
}
