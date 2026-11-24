"use client";
import Link from "next/link";
import { use } from "react";
import { ArrowLeft } from "lucide-react";
import { RunView } from "@/components/run-view";
import { Button } from "@/components/ui/button";

export default function RunPage({ params }: { params: Promise<{ id: string }> }) {
  const { id } = use(params);
  return (
    <>
      <Button asChild variant="ghost" size="sm" className="mb-4">
        <Link href="/history"><ArrowLeft /> History</Link>
      </Button>
      <RunView runId={id} />
    </>
  );
}
