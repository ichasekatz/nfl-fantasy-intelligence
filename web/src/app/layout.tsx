import type { Metadata } from "next";
import { Geist, Geist_Mono } from "next/font/google";
import { Suspense } from "react";
import "./globals.css";
import Sidebar from "@/components/Sidebar";
import QueryProvider from "@/components/QueryProvider";

const geistSans = Geist({
  variable: "--font-geist-sans",
  subsets: ["latin"],
});

const geistMono = Geist_Mono({
  variable: "--font-geist-mono",
  subsets: ["latin"],
});

export const metadata: Metadata = {
  title: "NFL Fantasy Intelligence",
  description: "Professional NFL analytics, predictions, and market research platform",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en" className={`${geistSans.variable} ${geistMono.variable}`}>
      <body className="flex h-screen overflow-hidden">
        <QueryProvider>
          <Suspense fallback={<div style={{ width: 224 }} />}>
            <Sidebar />
          </Suspense>
          <main className="flex-1 overflow-y-auto bg-[var(--bg-primary)]">
            {children}
          </main>
        </QueryProvider>
      </body>
    </html>
  );
}
