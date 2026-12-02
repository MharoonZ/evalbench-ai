import type { Metadata } from "next";

import { MlPage } from "@/features/ml/ml-page";

export const metadata: Metadata = { title: "ML Laboratory" };

export default function Page() {
  return <MlPage />;
}
