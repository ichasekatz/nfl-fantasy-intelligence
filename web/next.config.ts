import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  output: "standalone",
  cacheComponents: true,
  partialPrefetching: true,
  // Allow images from any external source (player headshots, etc.)
  images: {
    remotePatterns: [{ protocol: "https", hostname: "**" }],
  },
  // Ensure API URL is available at build time for static generation
  env: {
    NEXT_PUBLIC_API_URL: process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000",
  },
};

export default nextConfig;
