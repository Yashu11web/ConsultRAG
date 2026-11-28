"use client";
import { useCallback, useEffect, useRef, useState } from "react";
import { Check, Eye, FileText, Pencil, Trash2, Upload, X } from "lucide-react";
import { api, fileUrl } from "@/lib/api";
import type { DocumentRow } from "@/lib/types";
import { fmtBytes, fmtDate } from "@/lib/utils";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input, Label } from "@/components/ui/input";
import { EmptyState, ErrorBox, PageHeader, Skeleton, Spinner } from "@/components/ui/misc";
import { Table, TBody, TD, TH, THead, TR } from "@/components/ui/table";

function EditableRow({ d, onChange, onView }: { d: DocumentRow; onChange: () => void; onView: (d: DocumentRow) => void }) {
  const [edit, setEdit] = useState(false);
  const [company, setCompany] = useState(d.company ?? "");
  const [year, setYear] = useState(d.financial_year ?? "");
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  const save = async () => {
    setBusy(true);
    try {
      await api.updateDocument(d.id, { company, financial_year: year });
      setEdit(false);
      onChange();
    } catch (e) {
      setErr((e as Error).message);
    } finally {
      setBusy(false);
    }
  };
  const remove = async () => {
    if (!window.confirm(`Delete "${d.name}" and its ${d.chunks} indexed chunks?`)) return;
    setBusy(true);
    try {
      await api.deleteDocument(d.id);
      onChange();
    } catch (e) {
      setErr((e as Error).message);
      setBusy(false);
    }
  };

  return (
    <TR>
      <TD className="max-w-[260px]">
        <div className="flex items-center gap-2">
          <FileText className="size-4 shrink-0 text-muted-foreground" />
          <span className="truncate font-medium" title={d.name}>{d.name}</span>
        </div>
        {(d.error || err) && <div className="mt-1 text-xs text-destructive">{d.error || err}</div>}
      </TD>
      <TD>
        {edit ? <Input value={company} onChange={(e) => setCompany(e.target.value)} className="h-8 min-w-[160px]" aria-label="Company" />
          : d.company ?? <span className="text-muted-foreground">—</span>}
      </TD>
      <TD>
        {edit ? <Input value={year} onChange={(e) => setYear(e.target.value)} className="h-8 w-20" aria-label="Report year" />
          : d.financial_year ?? <span className="text-muted-foreground">—</span>}
      </TD>
      <TD className="tabular-nums">{d.pages}</TD>
      <TD className="tabular-nums">{d.chunks}</TD>
      <TD>
        <Badge variant={d.status === "indexed" ? "success" : d.status === "failed" ? "destructive" : "default"}>{d.status}</Badge>
      </TD>
      <TD className="whitespace-nowrap text-xs text-muted-foreground">{fmtBytes(d.size_bytes)} · {fmtDate(d.uploaded_at)}</TD>
      <TD>
        <div className="flex justify-end gap-1">
          {edit ? (
            <>
              <Button size="icon" variant="ghost" onClick={save} disabled={busy} aria-label="Save">{busy ? <Spinner /> : <Check />}</Button>
              <Button size="icon" variant="ghost" onClick={() => setEdit(false)} aria-label="Cancel"><X /></Button>
            </>
          ) : (
            <>
              <Button size="icon" variant="ghost" onClick={() => onView(d)} disabled={d.status !== "indexed"} aria-label="View"><Eye /></Button>
              <Button size="icon" variant="ghost" onClick={() => setEdit(true)} aria-label="Edit metadata"><Pencil /></Button>
              <Button size="icon" variant="ghost" onClick={remove} disabled={busy} aria-label="Delete"><Trash2 className="text-destructive" /></Button>
            </>
          )}
        </div>
      </TD>
    </TR>
  );
}

export default function DocumentsPage() {
  const [docs, setDocs] = useState<DocumentRow[] | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [uploading, setUploading] = useState<string[]>([]);
  const [uploadErrs, setUploadErrs] = useState<string[]>([]);
  const [company, setCompany] = useState("");
  const [year, setYear] = useState("");
  const [drag, setDrag] = useState(false);
  const [viewing, setViewing] = useState<DocumentRow | null>(null);
  const input = useRef<HTMLInputElement>(null);

  const load = useCallback(() => {
    api.documents().then(setDocs).catch((e) => setErr(e.message));
  }, []);
  useEffect(load, [load]);

  const upload = async (files: FileList | File[]) => {
    const list = Array.from(files);
    setUploadErrs([]);
    for (const f of list) {
      if (!f.name.toLowerCase().endsWith(".pdf")) {
        setUploadErrs((e) => [...e, `${f.name}: only PDF files are supported`]);
        continue;
      }
      setUploading((u) => [...u, f.name]);
      try {
        await api.upload(f, company.trim() || undefined, year.trim() || undefined);
      } catch (e) {
        setUploadErrs((x) => [...x, `${f.name}: ${(e as Error).message}`]);
      } finally {
        setUploading((u) => u.filter((n) => n !== f.name));
        load();
      }
    }
  };

  const openView = async (d: DocumentRow) => {
    try {
      setViewing(await api.document(d.id));
    } catch (e) {
      setErr((e as Error).message);
    }
  };

  return (
    <>
      <PageHeader title="Document library" description="Upload annual reports and industry studies. Text is extracted page by page, chunked, embedded and indexed." />
      <Card className="mb-6">
        <CardHeader>
          <CardTitle>Upload PDFs</CardTitle>
          <CardDescription>Company and report year are detected from the first page when left blank; you can edit them afterwards. Years mentioned inside each passage are indexed separately for figure-year filtering.</CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="grid gap-3 sm:grid-cols-2">
            <div className="space-y-1"><Label htmlFor="co">Company (optional)</Label><Input id="co" value={company} onChange={(e) => setCompany(e.target.value)} placeholder="e.g. Northwind Retail Group" /></div>
            <div className="space-y-1"><Label htmlFor="fy">Report year (optional)</Label><Input id="fy" value={year} onChange={(e) => setYear(e.target.value)} placeholder="e.g. FY2025, 2025 or 2024-25" /></div>
          </div>
          <div
            onDragOver={(e) => { e.preventDefault(); setDrag(true); }}
            onDragLeave={() => setDrag(false)}
            onDrop={(e) => { e.preventDefault(); setDrag(false); upload(e.dataTransfer.files); }}
            onClick={() => input.current?.click()}
            className={`flex cursor-pointer flex-col items-center justify-center gap-2 rounded-lg border-2 border-dashed p-8 text-center transition-colors ${drag ? "border-primary bg-primary/5" : "hover:bg-muted/50"}`}
          >
            <Upload className="size-6 text-muted-foreground" />
            <p className="text-sm font-medium">Drop PDFs here or click to browse</p>
            <p className="text-xs text-muted-foreground">PDF only · duplicates are detected · encrypted or image-only PDFs are rejected</p>
            <input ref={input} type="file" accept="application/pdf,.pdf" multiple hidden onChange={(e) => e.target.files && upload(e.target.files)} />
          </div>
          {uploading.map((n) => <div key={n} className="flex items-center gap-2 text-sm"><Spinner /> Indexing {n}…</div>)}
          {uploadErrs.map((m) => <ErrorBox key={m} message={m} />)}
        </CardContent>
      </Card>

      {err && <ErrorBox message={err} />}
      {!docs && !err && <Skeleton className="h-40" />}
      {docs && docs.length === 0 && (
        <EmptyState icon={FileText} title="Your library is empty">
          Upload a PDF above, or load the fictional samples with <code className="rounded bg-muted px-1">python scripts/load_sample_documents.py</code>.
        </EmptyState>
      )}
      {docs && docs.length > 0 && (
        <Card>
          <Table>
            <THead><TR><TH>Document</TH><TH>Company</TH><TH title="The year the document reports on — not the years of every figure inside it">Report year</TH><TH>Pages</TH><TH>Chunks</TH><TH>Status</TH><TH>Size · uploaded</TH><TH /></TR></THead>
            <TBody>{docs.map((d) => <EditableRow key={`${d.id}-${d.company}-${d.financial_year}`} d={d} onChange={load} onView={openView} />)}</TBody>
          </Table>
        </Card>
      )}

      {viewing && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/50 p-4" onClick={() => setViewing(null)}>
          <div className="flex h-[90vh] w-full max-w-5xl flex-col overflow-hidden rounded-lg bg-card shadow-xl md:flex-row" onClick={(e) => e.stopPropagation()}>
            <div className="w-full shrink-0 border-b p-4 md:w-64 md:border-b-0 md:border-r">
              <div className="flex items-start justify-between gap-2">
                <h3 className="text-sm font-semibold">{viewing.name}</h3>
                <Button size="icon" variant="ghost" onClick={() => setViewing(null)} aria-label="Close"><X /></Button>
              </div>
              <p className="mt-1 text-xs text-muted-foreground">{viewing.company ?? "No company"} · {viewing.financial_year ?? "no year"} · {viewing.pages} pages</p>
              <div className="mt-4 text-xs font-medium text-muted-foreground">Detected sections</div>
              <ul className="mt-2 space-y-1 text-sm">
                {viewing.sections?.map((s, i) => <li key={i} className="flex justify-between gap-2"><span className="truncate">{s.section ?? "(untitled)"}</span><span className="shrink-0 text-xs text-muted-foreground">p.{s.first_page}</span></li>)}
              </ul>
            </div>
            <iframe title={viewing.name} src={fileUrl(viewing.id)} className="h-full w-full flex-1" />
          </div>
        </div>
      )}
    </>
  );
}
