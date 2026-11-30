import { useEffect } from "react";
import { Home as HomeIcon, ScanSearch, SlidersHorizontal, Layers, Images, BarChart3, FlaskConical, Cpu, Calculator, Info, LayoutGrid, Github } from "lucide-react";
import { useRoute } from "./lib/router";
import AppShell from "./shell/AppShell";
import { Toasts } from "./ui";
import { ModelStatus } from "./components.jsx";
import { startModel } from "./engine/client.js";
import Home from "./pages/Home";
import Analyse from "./pages/Analyse";
import Playground from "./pages/Playground";
import Batch from "./pages/Batch";
import Gallery from "./pages/Gallery";
import Insights from "./pages/Insights";
import Experiments from "./pages/Experiments";
import Model from "./pages/Model";
import Scoring from "./pages/Scoring";
import About from "./pages/About";
import More from "./pages/More";

const NAV = [
  { group: "", items: [{ to: "/home", label: "Home", icon: HomeIcon }] },
  { group: "Inspect", items: [
    { to: "/analyse", label: "Analyse a strip", short: "Analyse", icon: ScanSearch },
    { to: "/playground", label: "Rule playground", short: "Playground", icon: SlidersHorizontal },
    { to: "/batch", label: "Batch → CSV", short: "Batch", icon: Layers },
  ] },
  { group: "Explore", items: [
    { to: "/gallery", label: "Gallery", icon: Images },
    { to: "/insights", label: "Dataset insights", icon: BarChart3 },
    { to: "/experiments", label: "Experiments", icon: FlaskConical },
  ] },
  { group: "Learn", items: [
    { to: "/model", label: "Model card", icon: Cpu },
    { to: "/scoring", label: "How scoring works", icon: Calculator },
    { to: "/about", label: "About", icon: Info },
  ] },
];
const MOBILE_TABS = [
  { to: "/home", label: "Home", icon: HomeIcon },
  { to: "/analyse", label: "Analyse", icon: ScanSearch },
  { to: "/playground", label: "Playground", icon: SlidersHorizontal },
  { to: "/batch", label: "Batch", icon: Layers },
  { to: "/more", label: "More", icon: LayoutGrid },
];
const TITLES = [
  ["/home", "SurfaceGuard AI", "Steel-surface defect segmentation"],
  ["/analyse", "Analyse a strip", "Pixel masks for four defect types"],
  ["/playground", "Rule playground", "Thresholds you can move"],
  ["/batch", "Batch", "Many strips to submission.csv"],
  ["/gallery", "Gallery", "Model vs. ground truth"],
  ["/insights", "Dataset insights", "What the strips look like"],
  ["/experiments", "Experiments", "From 0.273 to 0.721"],
  ["/model", "Model card", "ConvNeXt-Tiny U-Net"],
  ["/scoring", "How scoring works", "The competition metric"],
  ["/about", "About", "Project and stack"],
  ["/more", "All sections", "SurfaceGuard AI"],
];
const ROUTES = {
  "/home": Home, "/analyse": Analyse, "/playground": Playground, "/batch": Batch, "/gallery": Gallery,
  "/insights": Insights, "/experiments": Experiments, "/model": Model, "/scoring": Scoring, "/about": About, "/more": More,
};
const ALIASES = { "/examples": "/gallery", "/": "/home" };

export default function App() {
  const route = useRoute();
  useEffect(() => { startModel(); }, []);
  useEffect(() => {
    if (ALIASES[route.path]) window.location.hash = ALIASES[route.path];
    else if (!ROUTES[route.path]) window.location.hash = "/home";
  }, [route.path]);
  useEffect(() => { window.scrollTo({ top: 0 }); }, [route.path]);
  const Page = ROUTES[route.path] || Home;
  return (
    <>
      <AppShell
        path={route.path}
        brand={{ name: "SurfaceGuard", sub: "Defect segmentation", logo: "icons/icon.svg", href: "#/home" }}
        nav={NAV}
        mobileTabs={MOBILE_TABS}
        titles={TITLES}
        topRight={<ModelStatus />}
        footer={
          <div className="stack-sm tiny muted sidebar-foot">
            <span>Runs in your browser. Images never leave your device.</span>
            <a className="row link" style={{ gap: 6 }} href="https://github.com/nitya-prakash-pandey-2005/dl-genai-project-26-t3" target="_blank" rel="noreferrer"><Github size={14} />Project on GitHub</a>
          </div>
        }
      >
        <div className="page-enter" key={route.path}><Page query={route.query} /></div>
      </AppShell>
      <Toasts />
    </>
  );
}
