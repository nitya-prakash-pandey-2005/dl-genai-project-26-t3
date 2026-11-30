import { PageHead } from "../ui";
import { SectionCard } from "../kit2.jsx";
import { SECTIONS } from "./Home.jsx";

export default function More() {
  return (
    <div>
      <PageHead kicker="Sections" title="Everything in SurfaceGuard" sub="All nine sections of the app." />
      <div className="section-grid one-col">
        {SECTIONS.map((s) => <SectionCard key={s.to} {...s} />)}
      </div>
    </div>
  );
}
