import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Cross-origin isolation lets ONNX Runtime Web use several WASM threads (the Hugging Face Space sets the same
// headers through `custom_headers` in its README).
const isolation = {
  "Cross-Origin-Opener-Policy": "same-origin",
  "Cross-Origin-Embedder-Policy": "require-corp",
  "Cross-Origin-Resource-Policy": "cross-origin",
};

export default defineConfig({
  plugins: [react()],
  base: "./",
  server: { port: 5191, headers: isolation },
  preview: { port: 5192, headers: isolation },
  worker: { format: "es" },
  optimizeDeps: { exclude: ["onnxruntime-web"] },
  build: { target: "es2022", chunkSizeWarningLimit: 1500 },
});
