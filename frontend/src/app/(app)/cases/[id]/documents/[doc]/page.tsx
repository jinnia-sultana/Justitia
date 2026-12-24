"use client";

import Link from "next/link";
import { useParams, useRouter } from "next/navigation";
import { useEffect, useId, useState } from "react";
import { LoadError, PageTitle, useMe } from "@/components/Shell";
import { Alert, ConfirmButton, DocumentStatus, useSubmit } from "@/components/ui";
import { api, useLoad } from "@/lib/api";
import { day, DOCUMENT_TYPE } from "@/lib/labels";
import type { CaseDocument } from "@/lib/types";

interface Page {
  page_number: number;
  needs_review: boolean;
  corrected: boolean;
}
interface Detail extends CaseDocument {
  uploaded_by_name: string | null;
  pages: Page[];
}

export default function DocumentPage() {
  const { id, doc } = useParams<{ id: string; doc: string }>();
  const casePath = `/cases/${id}`;
  const path = `${casePath}/documents/${doc}`;
  const router = useRouter();
  const me = useMe();
  const parent = useLoad<{ name: string; status: string }>(casePath);
  const { data, error, reload } = useLoad<Detail>(path);
  const [chosen, setChosen] = useState<number>();
  const [saved, setSaved] = useState<number>();
  const { busy, run, formError } = useSubmit();
  // What was just picked, shown until the server's answer replaces it.
  const [picked, setPicked] = useState<{ doc_type?: string; local_only?: boolean }>({});
  useEffect(() => setPicked({}), [data, formError]);
  const waiting = data?.status === "queued" || data?.status === "processing";
  useEffect(() => {
    if (!waiting) return;
    const timer = setInterval(reload, 4000);
    return () => clearInterval(timer);
  }, [waiting, reload]);

  if (!data || !parent.data) return error ? <><PageTitle>Document not found</PageTitle><p>It may have been deleted, or you are not on its case.</p></> : null;

  const open = parent.data.status === "open";
  const page = chosen ?? data.pages.find((p) => p.needs_review)?.page_number ?? data.pages[0]?.page_number;
  const change = (method: string, url: string, body?: unknown) => run(async () => {
    await api(method, url, body);
    reload();
  });
  const pick = (choice: typeof picked) => {
    setPicked(choice);
    void change("PATCH", path, choice);
  };
  const label = (p: Page) => `Page ${p.page_number}${p.needs_review ? ", needs review" : p.corrected ? ", corrected" : ""}`;

  return (
    <>
      <p><Link href={casePath}>{parent.data.name}</Link></p>
      <PageTitle action={<DocumentStatus status={data.status} />}>{data.filename}</PageTitle>
      <Alert>{formError}</Alert>
      <LoadError message={error?.message} />
      {data.problem && <p>{data.problem}</p>}

      <section>
        <dl className="facts">
          <div>
            <dt><label htmlFor="type">Type</label></dt>
            <dd>
              <select id="type" value={picked.doc_type ?? data.doc_type} disabled={busy || !open} onChange={(event) => pick({ doc_type: event.target.value })}>
                {Object.entries(DOCUMENT_TYPE).map(([value, text]) => <option key={value} value={value}>{text}</option>)}
              </select>
            </dd>
          </div>
          <div><dt>Added</dt><dd>{day(data.created_at)}{data.uploaded_by_name && ` by ${data.uploaded_by_name}`}</dd></div>
          <div><dt>Pages</dt><dd>{data.page_count || "Not read yet"}</dd></div>
        </dl>
        <label className="check">
          <input type="checkbox" checked={picked.local_only ?? data.local_only} disabled={busy || !open} onChange={(event) => pick({ local_only: event.target.checked })} />
          <span>Local only: never send this document to the AI</span>
        </label>
        <div className="actions">
          <a className="button" href={`/api${path}/file`} download>Download</a>
          {open && data.status === "failed" && <button type="button" disabled={busy} onClick={() => void change("POST", `${path}/retry`)}>Try again</button>}
          {open && me.role !== "clerk" && (
            <ConfirmButton question="Delete this document and everything taken from it? Arguments that rely on it will be flagged." onConfirm={() => run(async () => {
              await api("DELETE", path);
              router.replace(casePath);
            })}>Delete</ConfirmButton>
          )}
        </div>
      </section>

      {page !== undefined && (
        <section>
          <h2>Text</h2>
          <Alert kind="ok">{saved && `Page ${saved} is saved. Search will use the corrected text in a moment.`}</Alert>
          <div className="inline">
            <label htmlFor="page">Page</label>
            <select id="page" value={page} onChange={(event) => setChosen(Number(event.target.value))}>
              {data.pages.map((p) => <option key={p.page_number} value={p.page_number}>{label(p)}</option>)}
            </select>
          </div>
          <PageReview key={page} path={`${path}/pages/${page}`} number={page} editable={open} onSaved={() => {
            setSaved(page);
            setChosen(data.pages.find((p) => p.needs_review && p.page_number !== page)?.page_number ?? page);
            reload();
          }} />
        </section>
      )}
    </>
  );
}

interface PageText {
  source_mode: string;
  raw_text: string;
  corrected_text: string | null;
  needs_review: boolean;
  is_handwritten: boolean;
  ocr_confidence: number | null;
  has_image: boolean;
}

/** The scan with its text beside it, to compare and correct (FR-28). */
function PageReview({ path, number, editable, onSaved }: { path: string; number: number; editable: boolean; onSaved: () => void }) {
  const id = useId();
  const { data, error, reload } = useLoad<PageText>(path);
  const { busy, onSubmit, formError } = useSubmit();
  if (!data) return <LoadError message={error?.message} />;
  const save = onSubmit(async (fields) => {
    await api("PUT", path, { text: fields.get("text") });
    reload();
    onSaved();
  });
  const reason = data.is_handwritten ? "This page looks handwritten, so the text may be wrong." : "The text on this page was hard to read and may be wrong.";

  return (
    <>
      {data.needs_review && <p>{reason} Compare it with the scan and correct it.</p>}
      <div className="review">
        {data.has_image && <div className="scan" tabIndex={0} role="region" aria-label={`Scan of page ${number}`}><img src={`/api${path}/image`} alt={`Scan of page ${number}`} /></div>}
        <form onSubmit={save}>
          <Alert>{formError}</Alert>
          <div className="field">
            <label htmlFor={id}>Text of page {number}</label>
            <textarea id={id} name="text" defaultValue={data.corrected_text ?? data.raw_text} readOnly={!editable} />
          </div>
          {editable && <button disabled={busy}>Save text</button>}
          {data.corrected_text !== null && <details><summary>Text before correction</summary><p className="original">{data.raw_text}</p></details>}
        </form>
      </div>
    </>
  );
}
