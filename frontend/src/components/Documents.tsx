"use client";

import Link from "next/link";
import { type FormEvent, useEffect, useRef, useState } from "react";
import { LoadError } from "@/components/Shell";
import { CheckField, DocumentStatus, Empty, Field, SelectField } from "@/components/ui";
import { ApiError, upload, useLoad } from "@/lib/api";
import { day, DOCUMENT_TYPE } from "@/lib/labels";
import { readPdfText } from "@/lib/pdf-text";
import type { CaseDocument } from "@/lib/types";

const REFRESH_MS = 4000;

export function Documents({ casePath, open, maxMb }: { casePath: string; open: boolean; maxMb: number }) {
  const { data, error, reload } = useLoad<CaseDocument[]>(`${casePath}/documents`);
  const waiting = open && data?.some((d) => d.status === "queued" || d.status === "processing");
  useEffect(() => {
    if (!waiting) return;
    const timer = setInterval(reload, REFRESH_MS);
    return () => clearInterval(timer);
  }, [waiting, reload]);

  return (
    <section>
      <h2>Documents</h2>
      <LoadError message={error?.message} />
      {data && (data.length ? (
        <div className="scroll" tabIndex={0} role="region" aria-label="Documents table">
          <table>
            <thead><tr><th>File</th><th>Type</th><th>Status</th><th>Pages</th><th>Added</th></tr></thead>
            <tbody>
              {data.map((d) => (
                <tr key={d.doc_id}>
                  <th scope="row"><Link href={`${casePath}/documents/${d.doc_id}`}>{d.filename}</Link>{d.local_only && <small>Local only</small>}</th>
                  <td>{DOCUMENT_TYPE[d.doc_type]}</td>
                  <td><DocumentStatus status={d.status} />{d.problem && <small>{d.problem}</small>}</td>
                  <td>{d.page_count || ""}</td>
                  <td>{day(d.created_at)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : <Empty>No documents yet.</Empty>)}
      {open && <Upload path={`${casePath}/documents`} maxMb={maxMb} onAdded={reload} />}
    </section>
  );
}

interface Sending {
  name: string;
  state: string;
  sent?: number;
  failed?: boolean;
}

function Upload({ path, maxMb, onAdded }: { path: string; maxMb: number; onAdded: () => void }) {
  const [files, setFiles] = useState<Sending[]>([]);
  const [busy, setBusy] = useState(false);
  const [missing, setMissing] = useState(false);
  const form = useRef<HTMLFormElement>(null);

  // Leaving the page would cut the upload off.
  useEffect(() => {
    if (!busy) return;
    const warn = (event: BeforeUnloadEvent) => event.preventDefault();
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, [busy]);

  async function send(file: File, fields: FormData, show: (change: Omit<Sending, "name">) => void) {
    if (!/\.(pdf|jpe?g|png)$/i.test(file.name)) return show({ state: "Not added: only PDF, JPEG and PNG files are accepted.", failed: true });
    if (file.size > maxMb * 1024 ** 2) return show({ state: `Not added: larger than the limit of ${maxMb} MB.`, failed: true });
    const body = new FormData();
    body.set("doc_type", fields.get("doc_type")!);
    body.set("local_only", String(fields.has("local_only")));
    if (/\.pdf$/i.test(file.name)) {
      show({ state: "Reading text" });
      const pages = await readPdfText(file);
      if (pages) body.set("pages", pages);
    }
    body.set("file", file);
    try {
      await upload(path, body, (sent) => show({ state: sent < 1 ? "Uploading" : "Saving", sent }));
      show({ state: "Added" });
      onAdded();
    } catch (reason) {
      if (!(reason instanceof ApiError)) throw reason;
      show({ state: `Not added: ${reason.message}`, failed: true });
    }
  }

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const fields = new FormData(event.currentTarget);
    const chosen = (fields.getAll("file") as File[]).filter((f) => f.name);
    setMissing(!chosen.length);
    if (!chosen.length) return;
    setBusy(true);
    setFiles(chosen.map((f) => ({ name: f.name, state: "Waiting" })));
    try {
      for (const [index, file] of chosen.entries()) {
        await send(file, fields, (change) => setFiles((all) => all.map((f, i) => (i === index ? { name: f.name, ...change } : f))));
      }
      form.current?.reset();
    } finally {
      setBusy(false);
    }
  }

  return (
    <>
      <h3>Add documents</h3>
      <form ref={form} onSubmit={(event) => void submit(event)} noValidate className="narrow">
        <Field label="Files" name="file" type="file" multiple accept=".pdf,.jpg,.jpeg,.png" hint={`PDF, JPEG or PNG, up to ${maxMb} MB each.`} error={missing ? "Choose at least one file." : undefined} />
        <SelectField label="Type" name="doc_type" options={DOCUMENT_TYPE} defaultValue="fir" />
        <CheckField label="Local only: never send these files to the AI" name="local_only" />
        <button disabled={busy}>{busy ? "Uploading" : "Upload"}</button>
      </form>
      <ul className="rows narrow" aria-live="polite">
        {files.map((f, index) => (
          <li key={index}>
            <div>{f.name}<small className={f.failed ? "field-error" : undefined}>{f.state}</small></div>
            {f.sent !== undefined && f.sent < 1 && <progress max={1} value={f.sent} aria-label={`Upload of ${f.name}`} />}
          </li>
        ))}
      </ul>
    </>
  );
}
