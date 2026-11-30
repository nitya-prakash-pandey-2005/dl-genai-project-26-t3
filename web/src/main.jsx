import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import "@fontsource-variable/inter";
import "@fontsource-variable/space-grotesk";
import "@fontsource-variable/jetbrains-mono";
import "./styles/tokens.css";
import "./styles/base.css";
import "./styles/components.css";
import "./styles/layout.css";
import "./styles/app.css";
import "./styles/app2.css";
import { applySavedTheme } from "./lib/theme";
import App from "./App";

applySavedTheme();
createRoot(document.getElementById("root")).render(<StrictMode><App /></StrictMode>);
