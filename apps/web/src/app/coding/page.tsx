import type { Metadata } from "next";

import { CodingPage } from "@/features/coding/coding-page";

export const metadata: Metadata = { title: "Coding Agents" };

export default function Page() {
  return <CodingPage />;
}
