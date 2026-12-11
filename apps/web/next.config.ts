import type { NextConfig } from "next";

// A static export: the Planner container serves the built files, so the demo has one public URL.
const config: NextConfig = { output: "export" };

export default config;
