import type { Metadata } from "next";

import { FinetuningPage } from "@/features/finetuning/finetuning-page";

export const metadata: Metadata = { title: "Fine-Tuning" };

export default function Page() {
  return <FinetuningPage />;
}
