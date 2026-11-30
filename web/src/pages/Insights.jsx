import { BarChart3, Ruler, Layers, Fingerprint, Shuffle, Scale } from "lucide-react";
import { Card, PageHead, Hud } from "../ui";
import { Bars, CountUp } from "../kit2.jsx";
import { swatch } from "../components.jsx";
import project from "../data/project.json";

const D = project.dataset;
const col = (id) => swatch(id).background;

function Takeaway({ children }) {
  return <p className="takeaway small">{children}</p>;
}

export default function Insights() {
  const shiftRows = D.classes.flatMap((c) => [
    { label: `${c.id} · holdout`, value: D.shift.holdout[c.id], display: `${D.shift.holdout[c.id]}%`, color: "var(--line-2)", swatch: col(c.id) },
    { label: `${c.id} · test (est.)`, value: D.shift.test[c.id], display: `${D.shift.test[c.id]}%`, color: col(c.id), swatch: col(c.id) },
  ]);
  return (
    <div>
      <PageHead kicker="Explore" title="Dataset insights"
        sub="What the 11,393 training strips look like, and how the 3,000 test strips differ. Each finding below changed how the model was built." />
      <div className="kpi-strip">
        <div><b className="num"><CountUp value={D.train_strips} /></b><span>training strips, 128 × 800 px</span></div>
        <div><b className="num"><CountUp value={D.clean_pct} decimals={1} />%</b><span>strips without any defect</span></div>
        <div><b className="num"><CountUp value={D.empty_pairs_pct} decimals={1} />%</b><span>of (strip, class) pairs are empty</span></div>
        <div><b className="num"><CountUp value={13} />×</b><span>gap between the most and least common class</span></div>
      </div>

      <div className="grid g-12">
        <Card className="span-6" title="How often each defect appears" icon={BarChart3} right={<Hud>% of training strips</Hud>}>
          <Bars max={40} rows={D.classes.map((c) => ({ label: c.id, value: c.pct, display: `${c.pct}%`, color: col(c.id), swatch: col(c.id), sub: `${c.strips.toLocaleString()} strips · ${c.shape}` }))} />
          <Takeaway>defect_b is in fewer than 3% of strips, so rare classes are oversampled during training and their positive pixels get a higher loss weight.</Takeaway>
        </Card>
        <Card className="span-6" title="How much of a strip they cover" icon={Layers} right={<Hud>% of all pixels</Hud>}>
          <Bars max={2} rows={D.classes.map((c) => ({ label: c.id, value: c.pixel_pct, display: `${c.pixel_pct}%`, color: col(c.id), swatch: col(c.id) }))} />
          <Takeaway>Defects are about 3% of all pixels and defect_b only 0.018%. Pixel accuracy is therefore useless: predicting nothing is 97% accurate. Dice and the competition score are used instead.</Takeaway>
        </Card>

        <Card className="span-6" title="Typical defect size" icon={Ruler} right={<Hud>median area, pixels</Hud>}>
          <Bars max={5500} rows={D.classes.map((c) => ({ label: c.id, value: c.median_area, display: c.median_area.toLocaleString(), color: col(c.id), swatch: col(c.id), sub: c.shape }))} />
          <Takeaway>From 11-pixel-wide lines to strip-wide patches: each class gets its own threshold and minimum region size, and the input is upscaled 2× so thin defects keep their pixels.</Takeaway>
        </Card>
        <Card className="span-6" title="Texture tells defects apart, brightness does not" icon={Fingerprint} right={<Hud>effect size d</Hud>}>
          <Bars max={1.3} labelWidth={150} rows={D.classes.flatMap((c) => [
            { label: `${c.id} · texture`, value: c.texture_d, display: c.texture_d.toFixed(2), color: col(c.id), swatch: col(c.id) },
            { label: `${c.id} · brightness`, value: Math.abs(c.brightness_d), display: c.brightness_d.toFixed(2), color: "var(--line-2)", swatch: col(c.id) },
          ])} />
          <Takeaway>Inside a defect the surface is rougher, not darker or brighter. A CNN pretrained on ImageNet already has texture filters, which is why pretrained encoders beat the U-Net built from scratch by about 0.1.</Takeaway>
        </Card>

        <Card className="span-7" title="The test strips contain far more defects" icon={Shuffle} right={<Hud>share of strips</Hud>}>
          <Bars max={50} labelWidth={150} rows={shiftRows} />
          <Takeaway>Estimated without labels (black-box label-shift estimation): defect_b is in about 12% of test strips against 2.4% in the holdout. The decision rules are tuned for this test mix, not the training mix.</Takeaway>
        </Card>
        <Card className="span-5" title="…and they are noisier" icon={Scale}>
          <div className="duo-stats">
            <div><span className="tiny muted">Noise σ, training</span><b className="num">{D.noise.train}</b></div>
            <div><span className="tiny muted">Noise σ, test</span><b className="num c-warm">{D.noise.test}</b></div>
            <div><span className="tiny muted">JPEG size, training</span><b className="num">{D.jpeg_kb.train} KB</b></div>
            <div><span className="tiny muted">JPEG size, test</span><b className="num c-warm">{D.jpeg_kb.test} KB</b></div>
            <div><span className="tiny muted">Similarity to training, holdout</span><b className="num">{D.similarity.holdout_median}</b></div>
            <div><span className="tiny muted">Similarity to training, test</span><b className="num c-warm">{D.similarity.test_median}</b></div>
          </div>
          <Takeaway>Same brightness (median {D.brightness_median}) but 58% more noise, and holdout strips resemble training strips more than test strips do ({D.similarity.holdout_near_copies} near-copies vs. {D.similarity.test_near_copies}). Training adds test-like noise, and v19 re-weights the holdout by similarity so it predicts the leaderboard.</Takeaway>
        </Card>

        <Card className="span-12" title="Why simple scores mislead" icon={BarChart3} right={<Hud>trivial submissions</Hud>}>
          <div className="table-wrap">
            <table className="table">
              <thead><tr><th>Submission</th><th>Competition score</th><th>Naive mean Dice</th></tr></thead>
              <tbody>
                {D.baselines.map((b) => <tr key={b.name}><td>{b.name}</td><td className="num">{b.official.toFixed(4)}</td><td className="num">{b.naive_dice.toFixed(4)}</td></tr>)}
              </tbody>
            </table>
          </div>
          <Takeaway>Leaving every mask empty earns 0.842 on a naive Dice average but only 0.300 on the competition score. Every model, threshold and ensemble in this project was chosen with the competition score.</Takeaway>
        </Card>
      </div>
    </div>
  );
}
