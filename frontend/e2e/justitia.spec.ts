import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { type Browser, expect, type Page, test } from "@playwright/test";
import { type Account, completeSetup, emailedLink, enterPassword, expectAccessible, PASSWORD, signIn, sql, totp } from "./helpers";

// One story, in order: each step needs the people the step before it made.
test.describe.configure({ mode: "serial" });

const SHOTS = process.env.SHOTS_DIR;
const people: Record<string, Account> = {};
let admin: Page;
let senior: Page;

async function newPage(browser: Browser) {
  return (await browser.newContext({ ignoreHTTPSErrors: true, viewport: { width: 1280, height: 900 } })).newPage();
}
async function shot(page: Page, name: string) {
  if (SHOTS) await page.screenshot({ path: `${SHOTS}/${name}.png`, fullPage: true });
}

test.beforeAll(async ({ browser }) => {
  expect(sql("SELECT count(*) FROM users"), "needs an empty database").toBe("0");
  admin = await newPage(browser);
  senior = await newPage(browser);
});

test("the first Admin is invited from the server and signs in", async ({ request }) => {
  const email = "admin@firm.example";
  execFileSync("docker", ["compose", "exec", "-T", "api", "python", "-m", "backend.api.create_admin", email], { cwd: ".." });
  const link = await emailedLink(request, email);
  people.admin = await completeSetup(admin, link, email, "Farida Karim");
  await admin.goto(link);
  await expect(admin.getByText("This link has already been used.")).toBeVisible();
  await signIn(admin, people.admin);
  for (const panel of ["All cases", "Notifications", "Users and invitations", "Security activity", "Usage this month", "Installation"]) {
    await expect(admin.getByRole("region", { name: panel, exact: true })).toBeVisible();
  }
  await expect(admin.getByRole("region", { name: "Processing queue" })).toHaveCount(0);
  await expectAccessible(admin);
});

test("the Admin invites the team by email", async ({ browser, request }) => {
  await admin.getByRole("link", { name: "Invitations" }).click();
  for (const [key, name, role] of [
    ["senior", "Anisul Haque", "Senior advocate"],
    ["senior2", "Shirin Akter", "Senior advocate"],
    ["junior", "Tanvir Rahman", "Junior advocate"],
    ["clerk", "Mitu Das", "Clerk"],
  ]) {
    const email = `${key}@firm.example`;
    await admin.getByLabel("Email").fill(email);
    await admin.getByLabel("Role").selectOption({ label: role });
    await admin.getByRole("button", { name: "Send invitation" }).click();
    await expect(admin.getByText(`An invitation is on its way to ${email}.`)).toBeVisible();
    const page = await newPage(browser);
    people[key] = await completeSetup(page, await emailedLink(request, email), email, name);
    if (key === "senior") await shot(page, "account-ready");
    await page.close();
  }
  await admin.getByLabel("Email").fill("senior@firm.example");
  await admin.getByRole("button", { name: "Send invitation" }).click();
  await expect(admin.getByLabel("Email")).toHaveAccessibleDescription(/already has an account/);
  await expect(admin.getByLabel("Email")).toBeFocused();
  await expectAccessible(admin);
});

test("a Senior creates a case and adds a Clerk", async () => {
  await signIn(senior, people.senior);
  await senior.getByRole("link", { name: "New case" }).click();
  await senior.getByRole("button", { name: "Create case" }).click();
  await expect(senior.getByLabel("Case name")).toHaveAccessibleDescription(/Enter a name/);
  await senior.getByLabel("Case name").fill("State v. রহিম উদ্দিন");
  await senior.getByLabel("Thana").fill("Teknaf");
  await senior.getByLabel("District").fill("Cox's Bazar");
  await senior.getByLabel("Date of FIR").fill("2026-03-05");
  await senior.getByLabel("Charged sections").fill("Penal Code s.302, Penal Code s.34");
  await expectAccessible(senior);
  await senior.getByRole("button", { name: "Create case" }).click();
  await expect(senior.getByRole("heading", { name: "State v. রহিম উদ্দিন" })).toBeVisible();
  await expect(senior.getByText("5 Mar 2026")).toBeVisible();
  await senior.getByLabel("Add a Junior advocate or Clerk").selectOption({ label: "Mitu Das (Clerk)" });
  await senior.getByRole("button", { name: "Add" }).click();
  await expect(senior.getByText("Clerk, upload only")).toBeVisible();
  await expectAccessible(senior);
});

test("documents are uploaded, corrected and deleted with their case", async ({ browser }) => {
  const writer = await newPage(browser);
  await writer.setContent("<p>এজাহার নম্বর ০৯। The witness saw the vehicle stop at the checkpoint.</p>");
  const pdf = await writer.pdf();
  await writer.close();

  await senior.goto("/cases/new");
  await senior.getByLabel("Case name").fill("State v. Temporary");
  await senior.getByRole("button", { name: "Create case" }).click();
  await senior.getByRole("button", { name: "Upload" }).click();
  await expect(senior.getByLabel("Files", { exact: true })).toHaveAccessibleDescription(/Choose at least one file/);
  await senior.getByLabel("Files", { exact: true }).setInputFiles([
    { name: "এজাহার.pdf", mimeType: "application/pdf", buffer: pdf },
    { name: "notes.txt", mimeType: "text/plain", buffer: Buffer.from("notes") },
    { name: "fake.pdf", mimeType: "application/pdf", buffer: Buffer.from("not a pdf") },
  ]);
  await senior.getByRole("button", { name: "Upload" }).click();
  await expect(senior.getByText("Not added: only PDF, JPEG and PNG files are accepted.")).toBeVisible();
  await expect(senior.getByText(/^Not added: File contents do not match/)).toBeVisible();
  await expect(senior.getByRole("link", { name: "এজাহার.pdf" })).toBeVisible();
  await expect(senior.locator("tbody tr")).toHaveCount(1);
  await expectAccessible(senior);
  await shot(senior, "case-documents");
  // The browser read the text layer, in Bangla too, and said where each run of text is.
  expect(sql("SELECT browser_pages->0->>'text' FROM case_documents")).toMatch(/এজাহার.*checkpoint/);
  expect(Number(sql("SELECT browser_pages->0->'word_boxes'->0->'bbox'->>1 FROM case_documents"))).toBeLessThan(0.2);

  // The worker's result, written directly: the models do not run in this test.
  sql(`
    INSERT INTO case_document_pages (doc_id, case_id, page_number, needs_review, source_mode, raw_text)
      SELECT doc_id, case_id, n, n = 2, 'ocr', 'page ' || n || ' as read' FROM case_documents, generate_series(1, 2) n;
    UPDATE case_documents SET status = 'needs_review', page_count = 2;
  `);
  await senior.getByRole("link", { name: "এজাহার.pdf" }).click();
  const [download] = await Promise.all([senior.waitForEvent("download"), senior.getByRole("link", { name: "Download" }).click()]);
  expect(download.suggestedFilename()).toBe("এজাহার.pdf");
  expect(readFileSync(await download.path()).equals(pdf)).toBe(true);
  await expect(senior.getByLabel("Text of page 2")).toHaveValue("page 2 as read");
  await expectAccessible(senior);
  await senior.getByLabel("Text of page 2").fill("GD entry 1088 is blank.");
  await senior.getByRole("button", { name: "Save text" }).click();
  await expect(senior.getByText("Page 2 is saved.")).toBeVisible();
  await expect(senior.getByText("page 2 as read")).toBeHidden();
  await expect(senior.getByText("Queued")).toBeVisible();
  await shot(senior, "document");
  await senior.getByLabel("Local only").check();
  await senior.getByLabel("Type", { exact: true }).selectOption({ label: "Seizure list" });
  await expect.poll(() => sql("SELECT local_only, doc_type FROM case_documents")).toBe("t|seizure_list");
  await senior.getByRole("button", { name: "Delete" }).click();
  await senior.getByRole("button", { name: "Delete" }).click();
  await expect(senior.getByText("No documents yet.")).toBeVisible();

  await senior.getByRole("button", { name: "Delete case" }).click();
  await senior.getByLabel("Type the case name to confirm").fill("State");
  await senior.getByRole("button", { name: "Delete this case" }).click();
  await expect(senior.getByLabel("Type the case name to confirm")).toHaveAccessibleDescription(/does not match/);
  await expectAccessible(senior);
  await senior.getByLabel("Type the case name to confirm").fill("State v. Temporary");
  await senior.getByRole("button", { name: "Delete this case" }).click();
  await expect(senior.getByRole("heading", { name: "Dashboard" })).toBeVisible();
  expect(sql("SELECT count(*) FROM cases")).toBe("1");
});

test("each role sees its own panels and only its own cases", async ({ browser }) => {
  const caseId = sql("SELECT case_id FROM cases");
  sql(`
    INSERT INTO case_documents (doc_id, case_id, filename, mime_type, file_size_bytes, sha256, storage_key, status, page_count, doc_type)
    SELECT 'd' || n, '${caseId}', f, 'application/pdf', 1, '', '', 'processing', 4, t
    FROM (VALUES (1, 'FIR.pdf', 'fir'), (2, 'Charge sheet.pdf', 'charge_sheet'), (3, 'Seizure list.pdf', 'seizure_list'), (4, 'Deposition PW-1.pdf', 'deposition')) v(n, f, t);
    UPDATE case_documents SET status = 'done' WHERE doc_id = 'd1';
    UPDATE case_documents SET status = 'needs_review' WHERE doc_id = 'd2';
    UPDATE case_documents SET status = 'failed' WHERE doc_id = 'd3';
    INSERT INTO case_document_pages (doc_id, case_id, page_number, needs_review) VALUES ('d2', '${caseId}', 2, TRUE), ('d2', '${caseId}', 3, TRUE);
    INSERT INTO research_tasks (case_id, started_by, status, steps_used, tokens_in, tokens_out, cost_usd, latency_ms, stop_reason)
    SELECT '${caseId}', id, 'finished', 7, 18200, 2400, 0.42, 41000, 'sufficient' FROM users WHERE email = 'senior@firm.example';
  `);
  await senior.goto("/dashboard");
  await expect(senior.getByText("1 of 4 done, 1 to review, 1 failed")).toBeVisible();
  await expect(senior.getByText("Pages 2, 3")).toBeVisible();
  await expect(senior.getByLabel("3 unread notifications")).toBeVisible();
  await expectAccessible(senior);
  await shot(senior, "dashboard-senior");
  await senior.getByRole("button", { name: "Mark read" }).first().click();
  await expect(senior.getByRole("button", { name: "Mark read" })).toHaveCount(2);

  const clerk = await newPage(browser);
  await signIn(clerk, people.clerk);
  await expect(clerk.getByRole("region", { name: "Processing queue" })).toBeVisible();
  for (const hidden of ["Research tasks", "Arguments to review", "Security activity"]) {
    await expect(clerk.getByRole("region", { name: hidden })).toHaveCount(0);
  }
  await expect(clerk.getByRole("link", { name: "New case" })).toHaveCount(0);

  const junior = await newPage(browser);
  await signIn(junior, people.junior);
  await expect(junior.getByText("You are not on any case yet.")).toBeVisible();
  await junior.goto(`/cases/${caseId}`);
  await expect(junior.getByRole("heading", { name: "Case not found" })).toBeVisible();
  await junior.goto("/admin/users");
  await expect(junior.getByText("Your role does not allow this.")).toBeVisible();
  await clerk.close();
  await junior.close();
});

test("the Admin gives access, transfers the case and ends a session", async ({ browser }) => {
  const junior = await newPage(browser);
  await signIn(junior, people.junior);
  await admin.goto("/admin/users");
  await admin.getByRole("button", { name: "Manage Tanvir Rahman" }).click();
  await admin.getByRole("button", { name: "Give access" }).click();
  await expect(admin.getByText("Tanvir Rahman now has access to State v. রহিম উদ্দিন.")).toBeVisible();
  await expectAccessible(admin);
  await shot(admin, "admin-users");
  await junior.goto("/dashboard");
  await expect(junior.getByRole("link", { name: "State v. রহিম উদ্দিন" }).first()).toBeVisible();

  await admin.getByRole("button", { name: "Manage Anisul Haque" }).click();
  await admin.getByLabel("Role").selectOption({ label: "Clerk" });
  await admin.getByRole("button", { name: "Change role" }).click();
  await admin.getByRole("button", { name: "Change role" }).click();
  await expect(admin.getByText(/still owns 1 case\. Transfer/)).toBeVisible();
  await admin.getByRole("button", { name: /^Transfer State/ }).click();
  await admin.getByLabel("Keep Anisul Haque on the case").check();
  await admin.getByRole("button", { name: "Transfer case" }).click();
  await expect(admin.getByText(/Shirin Akter now owns/)).toBeVisible();

  await admin.getByRole("button", { name: "Manage Tanvir Rahman" }).click();
  await admin.getByRole("button", { name: "Deactivate" }).click();
  await admin.getByRole("button", { name: "Deactivate" }).click();
  await expect(admin.getByText("Tanvir Rahman is deactivated.")).toBeVisible();
  await junior.reload();
  await expect(junior.getByText("You are signed out. Sign in to continue.")).toBeVisible();
  await junior.close();
});

test("a lockout can be lifted, and a recovery key forces new 2FA", async ({ browser }) => {
  const page = await newPage(browser);
  for (let i = 0; i < 5; i++) {
    await enterPassword(page, people.clerk.email, "not the password");
    await expect(page.getByRole("alert").getByText("Email or password is not right.")).toBeVisible();
  }
  await expectAccessible(page);
  await enterPassword(page, people.clerk.email);
  await expect(page.getByRole("alert").getByText("Email or password is not right.")).toBeVisible();
  await admin.goto("/dashboard");
  await expect(admin.getByText("Account locked")).toBeVisible();
  await expectAccessible(admin);
  await shot(admin, "dashboard-admin");
  await admin.getByRole("button", { name: "Unlock" }).click();
  await expect(admin.getByRole("button", { name: "Unlock" })).toHaveCount(0);

  await enterPassword(page, people.clerk.email);
  await expect(page.getByRole("heading", { name: "Enter your code" })).toBeVisible();
  await expectAccessible(page);
  await page.getByRole("button", { name: /Use your recovery key/ }).click();
  await page.getByLabel("Recovery key").fill(people.clerk.recoveryKey);
  await page.getByRole("button", { name: "Sign in" }).click();
  await expect(page.getByRole("heading", { name: "Set up your authenticator again" })).toBeVisible();
  await page.goto("/dashboard");
  await expect(page.getByRole("heading", { name: "Set up your authenticator again" })).toBeVisible();
  const secret = await page.locator(".qr .key").innerText();
  await page.getByRole("button", { name: "Finish and continue" }).click();
  await expect(page.getByLabel(/6-digit code/)).toBeFocused();
  await page.getByLabel(/6-digit code/).fill(totp(secret));
  await page.getByLabel("I have saved my recovery key").check();
  await page.getByRole("button", { name: "Finish and continue" }).click();
  await expect(page.getByRole("heading", { name: "Dashboard" })).toBeVisible();
  await page.close();
});

test("a login reset and a password change both end other sessions", async ({ browser, request }) => {
  await admin.goto("/admin/users");
  await admin.getByRole("button", { name: "Manage Anisul Haque" }).click();
  await admin.getByRole("button", { name: "Send login-reset link" }).click();
  await admin.getByRole("button", { name: "Send login-reset link" }).click();
  await expect(admin.getByText("A login-reset link was sent to senior@firm.example.")).toBeVisible();
  const page = await newPage(browser);
  people.senior = await completeSetup(page, await emailedLink(request, people.senior.email), people.senior.email);
  await senior.goto("/dashboard");
  await expect(senior.getByText("You are signed out.")).toBeVisible();
  await signIn(senior, people.senior);

  const elsewhere = await newPage(browser);
  await signIn(elsewhere, people.senior);
  await senior.goto("/account");
  await expectAccessible(senior);
  await senior.getByLabel("Current password").fill(PASSWORD);
  await senior.getByLabel("New password").fill("another good password");
  sql(`UPDATE users SET totp_last_step = 0`);
  await senior.getByLabel("6-digit code").fill(totp(people.senior.secret));
  await senior.getByRole("button", { name: "Change password" }).click();
  await expect(senior.getByText("Your password is changed.")).toBeVisible();
  await elsewhere.goto("/dashboard");
  await expect(elsewhere.getByText("You are signed out.")).toBeVisible();
});

test("the Admin makes a backup", async () => {
  await admin.goto("/dashboard");
  await expect(admin.getByText("There is no backup yet.")).toBeVisible();
  await admin.getByRole("button", { name: "Back up now" }).click();
  await expect(admin.getByText(/The last backup finished on .*justitia-.*\.backup/)).toBeVisible({ timeout: 30_000 });
  await expectAccessible(admin);
});

test("the audit log filters and the usage report adds up", async () => {
  await admin.goto("/admin/audit");
  await admin.getByLabel("Event").selectOption({ label: "Transferred a case" });
  await expect(admin.locator("tbody tr")).toHaveCount(1);
  await expect(admin.locator("tbody tr")).toContainText("Shirin Akter, State v. রহিম উদ্দিন");
  await admin.getByLabel("Event").selectOption({ label: "Every event" });
  await expect(admin.locator("tbody tr").nth(5)).toBeVisible();
  await expectAccessible(admin);
  await admin.goto("/admin/usage");
  await expect(admin.getByText("20,600").first()).toBeVisible();
  await expectAccessible(admin);
});

test("pages work on a phone and the dashboard loads within 2 seconds on a large firm", async () => {
  sql(`
    INSERT INTO cases (case_id, name, owner_user_id) SELECT 'c' || n, 'Case ' || n, (SELECT owner_user_id FROM cases LIMIT 1) FROM generate_series(1, 300) n;
    INSERT INTO case_documents (doc_id, case_id, filename, mime_type, file_size_bytes, sha256, storage_key, status)
      SELECT 'x' || n, 'c' || (n % 300 + 1), 'f.pdf', 'application/pdf', 1, '', '', 'done' FROM generate_series(1, 9000) n;
    INSERT INTO audit_log (action) SELECT 'auth.sign_in' FROM generate_series(1, 50000);
    UPDATE users SET locked_until = NULL;
  `);
  const owner = senior;
  await owner.context().clearCookies();
  await signIn(owner, people.senior2);
  for (const page of [owner, admin]) {
    const started = Date.now();
    await page.goto("/dashboard");
    await expect(page.locator("tbody tr").nth(299)).toBeVisible();
    const took = Date.now() - started;
    console.log(`dashboard with 300 cases shown after ${took} ms`);
    expect(took).toBeLessThan(2000);
  }
  for (const path of ["/dashboard", "/admin/users", "/admin/invitations", "/admin/audit", "/admin/usage", "/account"]) {
    await admin.setViewportSize({ width: 375, height: 800 });
    await admin.goto(path);
    await expect(admin.getByRole("heading", { level: 1 })).toBeVisible();
    await expectAccessible(admin);
  }
});
