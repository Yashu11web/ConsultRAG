/** @type {import('next').NextConfig} */
const nextConfig = {
  output: "standalone",
  // Browser → Next server → FastAPI. The API key never reaches the browser; the
  // backend URL is server-side config (BACKEND_URL), so the frontend has no secrets at all.
  async rewrites() {
    const backend = process.env.BACKEND_URL || "http://localhost:8000";
    return [{ source: "/api/:path*", destination: `${backend}/api/:path*` }];
  },
};
export default nextConfig;
