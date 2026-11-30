import { useEffect, useState } from "react";
import { Play } from "lucide-react";
import { Card, PageHead, Badge, Fade } from "../ui";
import { StripCanvas, Legend, swatch } from "../components.jsx";
import { decodeToGray, overlayImage, rleDecode } from "../engine/client.js";
import { CLASS_NAMES } from "../engine/pipeline.js";
import { navigate } from "../lib/router";
import EXAMPLES from "../data/examples.json";

function ExampleCard({ e, i }) {
  const [img, setImg] = useState(null);
  useEffect(() => {
    let live = true;
    decodeToGray(e.file).then((d) => {
      if (live) setImg(overlayImage(d.gray, CLASS_NAMES.map((c) => (e.truth_rle[c] ? rleDecode(e.truth_rle[c]) : null))));
    });
    return () => { live = false; };
  }, [e]);
  return (
    <Fade delay={i * 0.03}>
      <Card className="interactive" onClick={() => navigate(`/analyse?example=${e.id}`)}>
        <div className="stack-sm">
          <div className="row between">
            <span className="row" style={{ gap: 8 }}>
              {e.truth.length ? e.truth.map((t) => <span key={t} className="chip sm"><i className="dot-sw" style={swatch(t)} />{t}</span>) : <Badge tone="green" dot>clean</Badge>}
            </span>
            <span className="mono tiny muted">{e.id}</span>
          </div>
          <StripCanvas image={img} label={`ground truth of ${e.id}`} />
          <div className="row between small">
            <span className="muted">{e.truth.length ? `Ground truth: ${e.truth.map((t) => `${e.truth_px[t].toLocaleString()} px`).join(" + ")}` : "Ground truth: no defect"}</span>
            <span className="row" style={{ gap: 6, color: "var(--text)" }}><Play size={14} />Analyse</span>
          </div>
        </div>
      </Card>
    </Fade>
  );
}

export default function Examples() {
  return (
    <div>
      <PageHead kicker="Examples" title="Holdout strips with ground truth"
        sub="Ten strips from the 2,279-strip holdout split, which the model never saw in training: two per defect type, one with two defect types and one clean strip. The coloured areas are the true masks; open one to compare with the model's prediction."
        right={<Legend compact />} />
      <div className="grid g2">
        {EXAMPLES.map((e, i) => <ExampleCard key={e.id} e={e} i={i} />)}
      </div>
    </div>
  );
}
