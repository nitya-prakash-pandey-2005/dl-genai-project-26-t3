import { useMemo, useState } from "react";
import { Calculator, Sigma, HelpCircle } from "lucide-react";
import { Card, PageHead, Seg, Hud } from "../ui";
import { RangeField } from "../kit2.jsx";

const N_PIX = 128 * 800;

// Fixed pseudo-random stray-pixel positions, so the picture does not jump while the slider moves.
const DOTS = (() => {
  let s = 12345;
  const r = () => { s = (s * 1103515245 + 12345) % 2147483648; return s / 2147483648; };
  return Array.from({ length: 400 }, () => [24 + r() * 752, 30 + r() * 70]);
})();

function PairPicture({ kind, t, p, o }) {
  if (kind === "clean") {
    const n = Math.min(p, DOTS.length);
    return (
      <svg className="pair-svg" viewBox="0 0 800 124" role="img" aria-label={`Clean strip with ${p} pixels painted by mistake`}>
        <rect x="0" y="0" width="800" height="124" rx="12" className="pair-bg" />
        <rect x="20" y="26" width="760" height="78" rx="8" className="pair-clean" />
        {DOTS.slice(0, n).map(([x, y], k) => <rect key={k} x={x} y={y} width="4" height="4" rx="1" className="pair-dot" />)}
        <text x="24" y="18" className="pair-label">clean strip: the true mask is empty</text>
        <text x="776" y="118" textAnchor="end" className="pair-label">{p ? `${p.toLocaleString()} stray pixel${p > 1 ? "s" : ""}${p > n ? ` (${n} drawn)` : ""}` : "prediction: empty, as it should be"}</text>
      </svg>
    );
  }
  // The union of the two masks fills the width, so the overlap reads as a share of both areas.
  const union = Math.max(1, t + p - o);
  const sc = 740 / union, x0 = 30;
  const tw = t * sc, pw = p * sc, ow = o * sc, px = x0 + tw - ow;
  return (
    <svg className="pair-svg" viewBox="0 0 800 124" role="img" aria-label="True mask, predicted mask and their overlap">
      <rect x="0" y="0" width="800" height="124" rx="12" className="pair-bg" />
      <rect x={x0} y="28" width={Math.max(tw, 2)} height="72" rx="6" className="pair-true" />
      {pw > 0 && <rect x={px} y="28" width={Math.max(pw, 2)} height="72" rx="6" className="pair-pred" />}
      {ow > 0 && <rect x={px} y="28" width={ow} height="72" className="pair-over" />}
      {ow > 70 && <text x={px + ow / 2} y="69" textAnchor="middle" className="pair-label strong">overlap</text>}
      <text x={x0} y="20" className="pair-label">true defect · {t.toLocaleString()} px</text>
      <text x="770" y="118" textAnchor="end" className="pair-label">{p ? `prediction · ${p.toLocaleString()} px` : "prediction: empty"}</text>
    </svg>
  );
}

const SCENARIOS = [
  { label: "Good outline", kind: "defect", t: 4000, p: 4600, o: 3400 },
  { label: "Missed defect", kind: "defect", t: 4000, p: 0, o: 0 },
  { label: "Painted too much", kind: "defect", t: 4000, p: 20000, o: 4000 },
  { label: "Clean and empty", kind: "clean", fp: 0 },
  { label: "One stray pixel", kind: "clean", fp: 1 },
  { label: "Speckle noise", kind: "clean", fp: 300 },
];

function PointsMeter({ label, value, max }) {
  return (
    <div className="points-meter">
      <div className="row between small"><span className="text-2">{label}</span><b className="num">{value.toFixed(3)} <span className="muted">of {max.toFixed(1)}</span></b></div>
      <div className="pm-track"><div className="pm-fill" style={{ width: `${(value / max) * 100}%` }} /></div>
    </div>
  );
}

export default function Scoring() {
  const [kind, setKind] = useState("defect");
  const [t, setT] = useState(4000);
  const [p, setP] = useState(4600);
  const [o, setO] = useState(3400);
  const [fp, setFp] = useState(0);
  const ov = Math.min(o, t, p);
  const s = useMemo(() => {
    if (kind === "defect") {
      const dice = p + t ? (2 * ov) / (p + t) : 1;
      return { dice, official: 0.7 * dice, strict: 0.7 * dice, note: p === 0 ? "Predicting nothing on a defective pair scores 0." : "" };
    }
    const fpScore = 1 - fp / N_PIX, empty = fp === 0 ? 1 : 0;
    return { fpScore, empty, official: 0.2 * fpScore + 0.1 * empty, strict: 0.3 * empty, note: fp > 0 && fp < 50 ? "Even a few stray pixels cost the whole empty-accuracy point." : "" };
  }, [kind, t, p, ov, fp]);

  return (
    <div>
      <PageHead kicker="Learn" title="How scoring works"
        sub="The competition scores every (strip, class) pair, 12,000 for the test set, and pools them. Try one pair below to see what each part of the formula rewards." />
      <Card className="formula-card glow">
        <div className="formula">
          <span>Score =</span>
          <span className="term t1"><b>0.70</b> × foreground Dice</span><span>+</span>
          <span className="term t2"><b>0.20</b> × false-positive score</span><span>+</span>
          <span className="term t3"><b>0.10</b> × empty accuracy</span>
        </div>
        <div className="formula-keys grid g3">
          <p className="small text-2"><b className="k1">Foreground Dice</b> is averaged over pairs that really contain the defect: twice the overlap divided by the two areas.</p>
          <p className="small text-2"><b className="k2">False-positive score</b> is averaged over clean pairs: one minus the share of the strip painted by mistake.</p>
          <p className="small text-2"><b className="k3">Empty accuracy</b> is the share of clean pairs left completely empty. One stray pixel makes the pair wrong.</p>
        </div>
      </Card>

      <div className="grid g-12" style={{ marginTop: 16 }}>
        <Card className="span-7" title="Score one pair" icon={Calculator} right={<Seg options={[{ value: "defect", label: "Defective pair" }, { value: "clean", label: "Clean pair" }]} value={kind} onChange={setKind} />}>
          <div className="stack">
            <div className="row wrap scenario-row">
              <span className="small text-2">Try</span>
              {SCENARIOS.map((sc) => {
                const on = sc.kind === kind && (sc.kind === "defect" ? sc.t === t && sc.p === p && sc.o === ov : sc.fp === fp);
                return (
                  <button key={sc.label} className={`chip sm scenario ${on ? "on" : ""}`} onClick={() => {
                    setKind(sc.kind);
                    if (sc.kind === "defect") { setT(sc.t); setP(sc.p); setO(sc.o); } else setFp(sc.fp);
                  }}>{sc.label}</button>
                );
              })}
            </div>
            <PairPicture kind={kind} t={t} p={kind === "defect" ? p : fp} o={ov} />
            {kind === "defect" ? (
              <div className="grid g3">
                <RangeField label="True defect area" value={t} min={100} max={20000} step={100} onChange={setT} fmt={(v) => `${v.toLocaleString()} px`} />
                <RangeField label="Predicted area" value={p} min={0} max={20000} step={100} onChange={setP} fmt={(v) => `${v.toLocaleString()} px`} />
                <RangeField label="Overlap" value={ov} min={0} max={Math.min(t, p) || 0} step={50} onChange={setO} fmt={(v) => `${v.toLocaleString()} px`} />
              </div>
            ) : (
              <RangeField label="Pixels painted by mistake" value={fp} min={0} max={4000} step={10} onChange={setFp} fmt={(v) => `${v.toLocaleString()} px (${((v / N_PIX) * 100).toFixed(2)}% of the strip)`} />
            )}
            <div className="sim-out">
              {kind === "defect" ? (
                <div><span className="tiny muted">Dice of this pair</span><b className="num big k1">{s.dice.toFixed(3)}</b></div>
              ) : (
                <>
                  <div><span className="tiny muted">False-positive score</span><b className="num big k2">{s.fpScore.toFixed(4)}</b></div>
                  <div><span className="tiny muted">Empty accuracy</span><b className="num big k3">{s.empty}</b></div>
                </>
              )}
              <div><span className="tiny muted">Pair's points (official)</span><b className="num big">{s.official.toFixed(3)}</b></div>
              <div><span className="tiny muted">Pair's points (strict)</span><b className="num big">{s.strict.toFixed(3)}</b></div>
            </div>
            <div className="stack-sm">
              <PointsMeter label="Official points for this pair" value={s.official} max={kind === "defect" ? 0.7 : 0.3} />
              <PointsMeter label="Strict points for this pair" value={s.strict} max={kind === "defect" ? 0.7 : 0.3} />
            </div>
            <p className="tiny muted">A defective pair can earn at most 0.7 (its Dice term); a clean pair at most 0.3 (false-positive score and empty accuracy). The strict score gives a clean pair 0.3 only when it is left completely empty.</p>
            {s.note && <p className="callout small warn-callout">{s.note}</p>}
          </div>
        </Card>

        <div className="span-5 stack">
          <Card title="Why emptiness decides the score" icon={Sigma}>
            <div className="stack-sm small text-2">
              <p>84% of the pairs are empty. A submission that leaves every mask empty gets the empty-pair points for free and scores <b className="num">0.300</b>, yet a naive average of Dice would call it <b className="num">0.842</b>.</p>
              <p>That is why the model has a presence head and why each class has a gate, a threshold and a minimum region size: a confident empty answer is worth as much as a careful outline.</p>
            </div>
          </Card>
          <Card title="Questions that came up" icon={HelpCircle} right={<Hud>from the project</Hud>}>
            <div className="faq">
              <details open><summary>Strict score vs. official score?</summary><p className="small text-2">The strict score (0.7 × Dice + 0.3 × empty accuracy) ignores the forgiving false-positive term and tracked the leaderboard better, so it was used to pick models and rules.</p></details>
              <details><summary>Why is the score pooled, not averaged per class?</summary><p className="small text-2">The competition pools all 12,000 pairs. The same v17 ensemble scored 0.71737 with rules tuned on the pooled score and 0.71135 with rules tuned on the per-class average.</p></details>
              <details><summary>“&gt;” or “≥” for the pixel threshold?</summary><p className="small text-2">A pixel is marked when its probability is strictly greater than the threshold, the same convention in training, tuning and this app; with probabilities stored in 1/255 steps the choice matters.</p></details>
              <details><summary>How is a mask written in the submission?</summary><p className="small text-2">As run-length pairs (start, length) over the strip read column by column, 1-based. An empty mask is a single space.</p></details>
            </div>
          </Card>
        </div>
      </div>
    </div>
  );
}
