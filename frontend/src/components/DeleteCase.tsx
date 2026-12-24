"use client";

import { useRouter } from "next/navigation";
import { useState } from "react";
import { Alert, Field, useSubmit } from "@/components/ui";
import { api } from "@/lib/api";

/** Typing the name is the confirmation (FR-72). */
export function DeleteCase({ path, name }: { path: string; name: string }) {
  const router = useRouter();
  const [asking, setAsking] = useState(false);
  const { busy, form, onSubmit, fieldError, formError } = useSubmit();
  const remove = onSubmit(async (fields) => {
    await api("DELETE", path, { name: fields.get("name") });
    router.replace("/dashboard");
  });

  return (
    <section>
      <h2>Delete case</h2>
      <p>This removes every document, extracted fact and argument in the case, and the key that opens its files. It cannot be undone.</p>
      {asking ? (
        <form ref={form} onSubmit={remove} noValidate className="narrow">
          <Alert>{formError}</Alert>
          <Field label="Type the case name to confirm" name="name" hint={name} autoComplete="off" autoFocus error={fieldError("name")} />
          <div className="actions">
            <button className="danger" disabled={busy}>Delete this case</button>
            <button type="button" className="quiet" onClick={() => setAsking(false)}>Cancel</button>
          </div>
        </form>
      ) : <button type="button" className="quiet" onClick={() => setAsking(true)}>Delete case</button>}
    </section>
  );
}
