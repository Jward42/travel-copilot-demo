import type { Metadata } from "next";
import "./styles.css";

export const metadata: Metadata = {
  title: "Harbor & Pine Travel · Trip copilot",
  description:
    "A demo agent workspace: the model reads the request, code computes every amount and ranking, and each step is shown as it runs.",
};

export default function RootLayout({
  children,
}: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
