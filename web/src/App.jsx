import { useEffect } from "react";
import { ScanSearch, Layers, Images, Cpu, Github } from "lucide-react";
import { useRoute } from "./lib/router";
import AppShell from "./shell/AppShell";
import { Toasts } from "./ui";
import { ModelStatus } from "./components.jsx";
import { startModel } from "./engine/client.js";
import Analyse from "./pages/Analyse";
import Batch from "./pages/Batch";
import Examples from "./pages/Examples";
import Model from "./pages/Model";

const NAV = [
  { group: "Inspect", items: [
    { to: "/analyse", label: "Analyse a strip", short: "Analyse", icon: ScanSearch },
    { to: "/batch", label: "Batch → CSV", short: "Batch", icon: Layers },
  ] },
  { group: "Learn", items: [
    { to: "/examples", label: "Examples", icon: Images },
    { to: "/model", label: "Model card", short: "Model", icon: Cpu },
  ] },
];
const TITLES = [
  ["/analyse", "Analyse a strip", "Pixel masks for four defect types"],
  ["/batch", "Batch", "Many strips to submission.csv"],
  ["/examples", "Examples", "Holdout strips with ground truth"],
  ["/model", "Model card", "ConvNeXt-Tiny U-Net · 0.72090"],
];
const ROUTES = { "/analyse": Analyse, "/batch": Batch, "/examples": Examples, "/model": Model };

export default function App() {
  const route = useRoute();
  useEffect(() => { startModel(); }, []);
  useEffect(() => { if (!ROUTES[route.path]) window.location.hash = "/analyse"; }, [route.path]);
  const Page = ROUTES[route.path] || Analyse;
  return (
    <>
      <AppShell
        path={route.path}
        brand={{ name: "SurfaceGuard", sub: "Defect segmentation", logo: "icons/icon.svg", href: "#/analyse" }}
        nav={NAV}
        titles={TITLES}
        topRight={<ModelStatus />}
        footer={
          <div className="stack-sm tiny muted sidebar-foot">
            <span>Runs in your browser. Images never leave your device.</span>
            <a className="row link" style={{ gap: 6 }} href="https://github.com/nitya-prakash-pandey-2005/dl-genai-project-26-t3" target="_blank" rel="noreferrer"><Github size={14} />Project on GitHub</a>
          </div>
        }
      >
        <Page query={route.query} key={route.path} />
      </AppShell>
      <Toasts />
    </>
  );
}
