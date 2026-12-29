import type { Metadata } from "next";
import AccessGate from "@/components/AccessGate";
import Nav from "@/components/Nav";
import "./globals.css";

export const metadata: Metadata = {
  title: "Job Copilot",
  description: "Reads job posts, scores your resume with RAG, drafts outreach and tracks applications.",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <body>
        <Nav />
        <main><AccessGate>{children}</AccessGate></main>
      </body>
    </html>
  );
}
