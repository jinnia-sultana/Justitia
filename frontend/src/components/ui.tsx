"use client";

import { type FormEvent, type InputHTMLAttributes, type ReactNode, useId, useRef, useState } from "react";
import { ApiError } from "@/lib/api";
import { words } from "@/lib/labels";

/** Runs one submit at a time and puts the server's message on the field it is about. */
export function useSubmit() {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<ApiError>();
  const form = useRef<HTMLFormElement>(null);

  async function run(action: () => Promise<void>) {
    setBusy(true);
    setError(undefined);
    try {
      await action();
    } catch (reason) {
      if (!(reason instanceof ApiError)) throw reason;
      setError(reason);
      const field = reason.field && form.current?.elements.namedItem(reason.field);
      if (field instanceof HTMLElement) field.focus();
    } finally {
      setBusy(false);
    }
  }

  const fieldError = (name: string) => (error?.field === name ? error.message : undefined);
  const formError = error && !(error.field && form.current?.elements.namedItem(error.field)) ? error.message : undefined;
  const onSubmit = (action: (data: FormData) => Promise<void>) => (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const data = new FormData(event.currentTarget);
    void run(() => action(data));
  };
  return { busy, run, form, onSubmit, fieldError, formError };
}

export function Alert({ children, kind = "error" }: { children?: ReactNode; kind?: "error" | "ok" }) {
  // The live region stays in the page so that a message put in it is announced.
  return (
    <div role={kind === "error" ? "alert" : "status"} className={children ? `alert ${kind}` : undefined}>
      {children}
    </div>
  );
}

function describedBy(...ids: (string | false | undefined)[]) {
  return ids.filter(Boolean).join(" ") || undefined;
}

type FieldProps = InputHTMLAttributes<HTMLInputElement> & { label: string; name: string; error?: string; hint?: string };

export function Field({ label, error, hint, ...input }: FieldProps) {
  const id = useId();
  return (
    <div className="field">
      <label htmlFor={id}>{label}</label>
      {hint && <p className="hint" id={`${id}-hint`}>{hint}</p>}
      <input id={id} aria-invalid={!!error} aria-describedby={describedBy(hint && `${id}-hint`, error && `${id}-error`)} {...input} />
      {error && <p className="field-error" id={`${id}-error`}>{error}</p>}
    </div>
  );
}

export function CodeField({ error, label = "6-digit code from your authenticator app" }: { error?: string; label?: string }) {
  return <Field label={label} name="code" inputMode="numeric" autoComplete="one-time-code" maxLength={7} className="code" required error={error} />;
}

export function CheckField({ label, error, ...input }: Omit<FieldProps, "hint">) {
  const id = useId();
  return (
    <div className="field">
      <label className="check">
        <input type="checkbox" aria-invalid={!!error} aria-describedby={describedBy(error && `${id}-error`)} {...input} />
        <span>{label}</span>
      </label>
      {error && <p className="field-error" id={`${id}-error`}>{error}</p>}
    </div>
  );
}

export function SelectField({ label, name, options, error, defaultValue, onChange }: {
  label: string;
  name: string;
  options: Record<string, string>;
  error?: string;
  defaultValue?: string;
  onChange?: (value: string) => void;
}) {
  const id = useId();
  return (
    <div className="field">
      <label htmlFor={id}>{label}</label>
      <select id={id} name={name} defaultValue={defaultValue} aria-invalid={!!error} aria-describedby={describedBy(error && `${id}-error`)} onChange={(e) => onChange?.(e.target.value)}>
        {Object.entries(options).map(([value, text]) => <option key={value} value={value}>{text}</option>)}
      </select>
      {error && <p className="field-error" id={`${id}-error`}>{error}</p>}
    </div>
  );
}

/** A button that asks once more, in place, before doing something that affects someone. */
export function ConfirmButton({ children, question, onConfirm }: { children: string; question: string; onConfirm: () => Promise<void> }) {
  const [asking, setAsking] = useState(false);
  if (!asking) return <button type="button" className="quiet" onClick={() => setAsking(true)}>{children}</button>;
  return (
    <span className="confirm" role="group" aria-label={question}>
      <span>{question}</span>
      <button type="button" className="danger" autoFocus onClick={() => void onConfirm().finally(() => setAsking(false))}>{children}</button>
      <button type="button" className="quiet" onClick={() => setAsking(false)}>Cancel</button>
    </span>
  );
}

export function Tag({ children, tone = "plain" }: { children: ReactNode; tone?: "plain" | "good" | "warn" | "bad" }) {
  return <span className={`tag ${tone}`}>{children}</span>;
}

const DOCUMENT_TONE = { queued: "plain", processing: "plain", needs_review: "warn", done: "good", failed: "bad" } as const;

export function DocumentStatus({ status }: { status: keyof typeof DOCUMENT_TONE }) {
  return <Tag tone={DOCUMENT_TONE[status]}>{words(status)}</Tag>;
}

export function Empty({ children }: { children: ReactNode }) {
  return <p className="empty">{children}</p>;
}

/** The frame around sign-in, invitation, reset and 2FA setup. */
export function Entry({ title, intro, children }: { title: string; intro?: ReactNode; children?: ReactNode }) {
  return (
    <main className="entry">
      <p className="wordmark">Justitia</p>
      <div className="entry-body">
        <h1>{title}</h1>
        {intro && <p className="intro">{intro}</p>}
        {children}
      </div>
    </main>
  );
}
