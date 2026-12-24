"use client";

import { useParams } from "next/navigation";
import { useState } from "react";
import { CASE_DATES, caseBody, type CaseDetails, CaseFields } from "@/components/CaseFields";
import { DeleteCase } from "@/components/DeleteCase";
import { Documents } from "@/components/Documents";
import { LoadError, PageTitle } from "@/components/Shell";
import { Alert, ConfirmButton, Tag, useSubmit } from "@/components/ui";
import { api, useLoad } from "@/lib/api";
import { ACCESS, day, ROLE, words } from "@/lib/labels";
import type { Role } from "@/lib/types";

interface Case extends CaseDetails {
  case_id: string;
  status: "open" | "closed";
  access: string;
  max_upload_mb: number;
  members: { id: string; name: string; role: Role; status: string; access: string }[];
}
export default function CasePage() {
  const { id } = useParams<{ id: string }>();
  const path = `/cases/${id}`;
  const { data, error, reload } = useLoad<Case>(path);
  const [editing, setEditing] = useState(false);
  const { busy, run, form, onSubmit, fieldError, formError } = useSubmit();
  const owner = data?.access === "owner";
  const manages = owner && data.status === "open";
  const candidates = useLoad<{ id: string; name: string; role: Role }[]>(manages ? `${path}/member-candidates` : null);

  if (!data) return error ? <><PageTitle>Case not found</PageTitle><p>It may have been deleted, or you are not on it.</p></> : null;

  const refresh = () => {
    reload();
    candidates.reload();
  };
  const change = (method: string, url: string, body?: unknown) => run(async () => {
    await api(method, url, body);
    refresh();
  });
  const save = onSubmit(async (fields) => {
    await api("PATCH", path, caseBody(fields));
    setEditing(false);
    reload();
  });
  const removable = (role: Role) => manages && (role === "junior" || role === "clerk");

  return (
    <>
      <PageTitle action={<Tag tone={data.status === "open" ? "good" : "plain"}>{words(data.status)}</Tag>}>{data.name}</PageTitle>
      {!editing && <Alert>{formError}</Alert>}
      <LoadError message={error?.message} />
      {data.status === "closed" && <p>This case is closed, so it is read-only until {owner ? "you reopen it" : "its owner reopens it"}.</p>}

      <section>
        <h2>Details</h2>
        {editing ? (
          <form ref={form} onSubmit={save} noValidate className="narrow">
            <Alert>{formError}</Alert>
            <CaseFields value={data} fieldError={fieldError} />
            <div className="actions"><button disabled={busy}>Save details</button><button type="button" className="quiet" onClick={() => setEditing(false)}>Cancel</button></div>
          </form>
        ) : (
          <>
            <dl className="facts">
              <div><dt>Thana and district</dt><dd>{[data.thana, data.district].filter(Boolean).join(", ") || "Not set"}</dd></div>
              <div><dt>Court</dt><dd>{data.court ?? "Not set"}</dd></div>
              <div><dt>Charged sections</dt><dd>{data.charged_sections.join(", ") || "Not set"}</dd></div>
              {Object.entries(CASE_DATES).map(([name, label]) => {
                const value = data[name as keyof typeof CASE_DATES];
                return value && <div key={name}><dt>{label}</dt><dd>{day(value)}</dd></div>;
              })}
            </dl>
            {owner && (
              <div className="actions">
                {manages && <button type="button" className="quiet" onClick={() => setEditing(true)}>Edit details</button>}
                {manages
                  ? <ConfirmButton question="Close this case and make it read-only?" onConfirm={() => change("PATCH", path, { status: "closed" })}>Close case</ConfirmButton>
                  : <button type="button" onClick={() => void change("PATCH", path, { status: "open" })}>Reopen case</button>}
              </div>
            )}
          </>
        )}
      </section>

      <section>
        <h2>People</h2>
        <ul className="rows">
          {data.members.map((m) => (
            <li key={m.id}>
              <div>{m.name}<small>{ROLE[m.role]}, {ACCESS[m.access].toLowerCase()}{m.status !== "active" && ", deactivated"}</small></div>
              {removable(m.role) && (
                <ConfirmButton question={`Remove ${m.name} from this case?`} onConfirm={() => change("DELETE", `${path}/members/${m.id}`)}>Remove</ConfirmButton>
              )}
            </li>
          ))}
        </ul>
        {manages && candidates.data && (candidates.data.length > 0 ? (
          <form className="inline" onSubmit={(event) => {
            event.preventDefault();
            void change("PUT", `${path}/members/${new FormData(event.currentTarget).get("member")}`);
          }}>
            <label htmlFor="member">Add a Junior advocate or Clerk</label>
            <select id="member" name="member">
              {candidates.data.map((c) => <option key={c.id} value={c.id}>{c.name} ({ROLE[c.role]})</option>)}
            </select>
            <button disabled={busy}>Add</button>
          </form>
        ) : <p className="muted">Every Junior advocate and Clerk is already on this case.</p>)}
      </section>

      <Documents casePath={path} open={data.status === "open"} maxMb={data.max_upload_mb} />

      {owner && <DeleteCase path={path} name={data.name} />}
    </>
  );
}
