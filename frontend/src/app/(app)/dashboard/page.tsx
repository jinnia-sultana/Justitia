"use client";

import Link from "next/link";
import { type ReactNode, useEffect } from "react";
import { LoadError, PageTitle, useMe } from "@/components/Shell";
import { Alert, Empty, Tag, useSubmit } from "@/components/ui";
import { api, useLoad } from "@/lib/api";
import { ACCESS, actionLabel, day, dollars, megabytes, NOTIFICATION, number, resultLabel, ROLE, seconds, when, words } from "@/lib/labels";
import type { AdminCase, CaseRow, Panels } from "@/lib/types";

function Panel({ title, wide, action, children }: { title: string; wide?: boolean; action?: ReactNode; children: ReactNode }) {
  return (
    <section className={wide ? "panel wide" : "panel"} aria-label={title}>
      <header><h2>{title}</h2>{action}</header>
      {children}
    </section>
  );
}

function Rows<T>({ items, empty, children }: { items: T[]; empty: string; children: (item: T) => ReactNode }) {
  return items.length ? <ul className="rows">{items.map(children)}</ul> : <Empty>{empty}</Empty>;
}

function Progress({ row }: { row: CaseRow }) {
  if (!row.documents) return <span className="muted">No documents yet</span>;
  const notes = [
    row.documents_need_review && `${row.documents_need_review} to review`,
    row.documents_failed && `${row.documents_failed} failed`,
  ].filter(Boolean);
  return (
    <div className="progress">
      <progress max={row.documents} value={row.documents_done} aria-label={`Documents processed for ${row.name}`} />
      <span>{row.documents_done} of {row.documents} done{notes.length > 0 && `, ${notes.join(", ")}`}</span>
    </div>
  );
}

const Status = ({ status }: { status: string }) => <Tag tone={status === "open" ? "good" : "plain"}>{words(status)}</Tag>;

function MyCases({ cases }: { cases: CaseRow[] }) {
  if (!cases.length) return <Empty>You are not on any case yet.</Empty>;
  return (
    <div className="scroll" tabIndex={0} role="region" aria-label="My cases table">
      <table>
        <thead><tr><th>Case</th><th>Status</th><th>Documents</th><th>Your access</th></tr></thead>
        <tbody>
          {cases.map((row) => (
            <tr key={row.case_id}>
              <th scope="row"><Link href={`/cases/${row.case_id}`}>{row.name}</Link>{row.court && <small>{row.court}</small>}</th>
              <td><Status status={row.status} /></td>
              <td><Progress row={row} /></td>
              <td>{ACCESS[row.access]}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function AllCases({ cases }: { cases: AdminCase[] }) {
  if (!cases.length) return <Empty>No cases yet. A Senior advocate creates the first one.</Empty>;
  return (
    <div className="scroll" tabIndex={0} role="region" aria-label="All cases table">
      <table>
        <thead><tr><th>Case</th><th>Status</th><th>Owner</th><th>Other members</th></tr></thead>
        <tbody>
          {cases.map((row) => (
            <tr key={row.case_id}>
              <th scope="row">{row.name}</th>
              <td><Status status={row.status} /></td>
              <td>{row.members.find((m) => m.access === "owner")?.name ?? "None"}</td>
              <td>{row.members.filter((m) => m.access !== "owner").map((m) => m.name).join(", ") || "None"}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

const Doc = ({ doc, children }: { doc: { doc_id: string; filename: string; case_id: string; case_name: string }; children: ReactNode }) => (
  <li>
    <div><Link href={`/cases/${doc.case_id}/documents/${doc.doc_id}`}>{doc.filename}</Link><small>{doc.case_name}</small></div>
    {children}
  </li>
);

function Backup({ newest, last_finished: last, reload }: NonNullable<Panels["installation"]>["backup"] & { reload: () => void }) {
  const { busy, run, formError } = useSubmit();
  const active = newest?.status === "queued" || newest?.status === "running";
  useEffect(() => {
    if (!active) return;
    const timer = setInterval(reload, 4000);
    return () => clearInterval(timer);
  }, [active, reload]);
  const start = () => run(async () => {
    await api("POST", "/admin/backups");
    reload();
  });
  return (
    <>
      <h3>Backup</h3>
      <p>{last ? `The last backup finished on ${when(last.finished_at)}: ${last.file_name}, ${megabytes(last.size_bytes)}.` : "There is no backup yet."}</p>
      {newest?.status === "failed" && <Alert>The backup started on {when(newest.created_at)} failed. {newest.error}</Alert>}
      <Alert>{formError}</Alert>
      <button type="button" disabled={busy || active} onClick={() => void start()}>
        {newest?.status === "queued" ? "Waiting to start" : active ? "Backing up" : "Back up now"}
      </button>
    </>
  );
}

export default function DashboardPage() {
  const me = useMe();
  const { data, error, reload } = useLoad<{ panels: Panels }>("/dashboard");
  if (!data) return <LoadError message={error?.message} />;
  const p = data.panels;
  const admin = me.role === "admin";

  return (
    <>
      <PageTitle action={p.my_cases.can_create && <Link className="button" href="/cases/new">New case</Link>}>Dashboard</PageTitle>
      <LoadError message={error?.message} />
      <div className="panels">
        <Panel wide title={admin ? "All cases" : "My cases"}>
          {admin ? <AllCases cases={p.my_cases.cases as AdminCase[]} /> : <MyCases cases={p.my_cases.cases as CaseRow[]} />}
        </Panel>

        <Panel title="Notifications">
          <Rows items={p.notifications.items} empty="Nothing new.">
            {(n) => (
              <li key={n.id} className={n.read_at ? "read" : undefined}>
                <div>{NOTIFICATION[n.kind]}<small>{[n.case_name, when(n.created_at)].filter(Boolean).join(", ")}</small></div>
                {!n.read_at && (
                  <button className="quiet" onClick={() => void api("POST", `/notifications/${n.id}/read`).then(reload)}>Mark read</button>
                )}
              </li>
            )}
          </Rows>
        </Panel>

        {p.ocr_review && (
          <Panel title="Needs OCR review">
            <Rows items={p.ocr_review.documents} empty="No pages are waiting for review.">
              {(d) => <Doc key={d.doc_id} doc={d}><span>{d.pages.length === 1 ? "Page" : "Pages"} {d.pages.slice(0, 8).join(", ")}{d.pages.length > 8 && ` and ${d.pages.length - 8} more`}</span></Doc>}
            </Rows>
          </Panel>
        )}

        {p.processing && (
          <Panel title="Processing queue">
            <Rows items={p.processing.documents} empty="Nothing is being processed.">
              {(d) => <Doc key={d.doc_id} doc={d}><Tag tone={d.status === "failed" ? "bad" : "plain"}>{words(d.status)}</Tag></Doc>}
            </Rows>
          </Panel>
        )}

        {p.research && (
          <Panel title="Research tasks">
            <Rows items={p.research.tasks} empty="No research tasks yet.">
              {(t) => (
                <li key={t.task_id}>
                  <div>
                    <Link href={`/cases/${t.case_id}`}>{t.case_name}</Link>
                    <small>{t.current_step && `${t.current_step}, `}{number(t.steps_used)} steps, {number(t.tokens)} tokens, {when(t.created_at)}</small>
                  </div>
                  <Tag tone={t.status === "failed" ? "bad" : "plain"}>{words(t.stop_reason ?? t.status)}</Tag>
                </li>
              )}
            </Rows>
          </Panel>
        )}

        {p.arguments && (
          <Panel title="Arguments to review">
            <Empty>Argument review is not part of Justitia yet. {p.arguments.can_decide ? "Arguments waiting for your decision will appear here." : "You will be able to read proposed arguments here."}</Empty>
          </Panel>
        )}

        {p.users && (
          <Panel title="Users and invitations" action={<Link href="/admin/users">Manage users</Link>}>
            <dl className="figures">
              <div><dt>Active</dt><dd>{p.users.counts.active}</dd></div>
              <div><dt>Locked</dt><dd>{p.users.counts.locked}</dd></div>
              <div><dt>Deactivated</dt><dd>{p.users.counts.deactivated}</dd></div>
            </dl>
            <ul className="rows">
              {p.users.locked.map((u) => (
                <li key={u.id}>
                  <div>{u.name}<small>Locked until {when(u.locked_until!)}</small></div>
                  <button className="quiet" onClick={() => void api("POST", `/admin/users/${u.id}/unlock`).then(reload)}>Unlock</button>
                </li>
              ))}
              {p.users.pending.map((i) => (
                <li key={i.id}>
                  <div>{i.email}<small>{i.email_error ? "Email not delivered" : i.status === "expired" ? "Invitation expired" : `Invited as ${ROLE[i.role]}`}</small></div>
                  <Link href="/admin/invitations">{i.email_error || i.status === "expired" ? "Resend" : "View"}</Link>
                </li>
              ))}
            </ul>
          </Panel>
        )}

        {p.security && (
          <Panel title="Security activity" action={<Link href="/admin/audit?action=auth">Open audit log</Link>}>
            <Rows items={p.security.entries.slice(0, 8)} empty="No sign-ins yet.">
              {(e) => (
                <li key={e.id}>
                  <div>{actionLabel(e.action)}<small>{e.actor_name ?? "Unknown email"}, {when(e.at)}</small></div>
                  {e.result !== "ok" && <Tag tone={e.result === "locked" ? "bad" : "warn"}>{resultLabel(e.result)}</Tag>}
                </li>
              )}
            </Rows>
          </Panel>
        )}

        {p.usage && (
          <Panel title="Usage this month" action={<Link href="/admin/usage">Open report</Link>}>
            {p.usage.tasks === 0 ? <Empty>No research tasks this month.</Empty> : (
              <dl className="figures">
                <div><dt>Tasks</dt><dd>{number(p.usage.tasks)}</dd></div>
                <div><dt>Tokens</dt><dd>{number(p.usage.tokens)}</dd></div>
                <div><dt>Cost</dt><dd>{dollars(p.usage.cost_usd)}</dd></div>
                <div><dt>Average time</dt><dd>{seconds(p.usage.avg_latency_ms)}</dd></div>
              </dl>
            )}
          </Panel>
        )}

        {p.installation && (
          <Panel title="Installation">
            <dl className="facts">
              <div><dt>Legal library</dt><dd>{number(p.installation.library.provisions)} provisions, {number(p.installation.library.judgments)} judgments</dd></div>
              <div><dt>Library last updated</dt><dd>{p.installation.library.updated_at ? day(p.installation.library.updated_at) : "Not loaded yet"}</dd></div>
            </dl>
            <Backup {...p.installation.backup} reload={reload} />
          </Panel>
        )}
      </div>
    </>
  );
}
