import { defineConfig } from "vite";

export default defineConfig({
  // GitHub Pages 서브패스 배포와 로컬 루트 실행을 모두 지원하도록 환경변수로 base 제어
  base: process.env.VITE_BASE_PATH ?? "./",
  server: {
    host: "127.0.0.1",
    port: 5173,
    strictPort: true,
  },
  build: {
    target: "es2022",
    sourcemap: true,
  },
});
