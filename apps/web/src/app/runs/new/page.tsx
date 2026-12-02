import type { Metadata } from "next";

import { RunWizardPage } from "@/features/runs/run-wizard";

export const metadata: Metadata = { title: "New evaluation" };

export default function Page() {
  return <RunWizardPage />;
}
