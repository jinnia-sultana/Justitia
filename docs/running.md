# Running Justitia

Everything runs with Docker Compose: Postgres, the API (FastAPI), the web pages (Next.js),
Caddy for HTTPS, Garage for files, a worker that reads uploaded documents, a backup service, and
Mailpit to catch emails during development.

## First start

1. Copy `.env.example` to `.env`. Fill in `JUSTITIA_MASTER_KEY`, `BACKUP_PASSPHRASE` and the three
   empty `GARAGE_` values; the file says how to create each one. Keep a copy of the master key
   outside the server: without it nobody can sign in and no case file can be opened.
2. `docker compose up -d --build`
3. Invite the first Admin. Everyone else is invited from the Admin's own screens.

       docker compose exec api python -m backend.api.create_admin you@firm.example

   Add `--print-link` to see the link instead of emailing it.
4. Open the emailed link. During development, emails are at http://localhost:8025.
   The browser warns about the certificate on `localhost`; that is expected there.

In a real installation, set `SITE_ADDRESS`, `APP_BASE_URL`, the `SMTP_` settings and strong
database passwords, and remove `COMPOSE_PROFILES=dev`.

To run only the database, as before: `docker compose up -d postgres`. An installation from before
the worker existed needs the new values in `.env`, then `docker compose up -d --build`.

## Case files

A file is encrypted with its case's own key before it is stored, so Garage only holds unreadable
data. The case keys are in Postgres, encrypted with `JUSTITIA_MASTER_KEY`. Deleting a case deletes
its key and its files; if Garage is down at that moment, the worker deletes the files later.

Code that opens a case file must say who is asking, as with the database:

    CaseRepository(user_id=user.id).files().get(document.storage_key)

`STORAGE_BACKEND=local` keeps the same encrypted files in a folder, for tests and development.

## The worker

It takes documents from the queue in Postgres, reads them (PaddleOCR-VL for scans), and makes the
text searchable (BGE-M3). It downloads both models once, so it needs internet access the first
time. No case data leaves the server. Its image is several gigabytes.

- With an NVIDIA GPU and the NVIDIA Container Toolkit:
  `docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build`
- Without a GPU it uses the processor, which is slow for scans.
- Outside Docker, for example on Windows: `docker compose stop worker`, install
  `backend/requirements.txt` and `backend/requirements-models.txt`, set `STORAGE_BACKEND=garage`
  in `.env`, and run `python -m backend.cases.run_worker`.
- To leave it out: `docker compose up -d --build --scale worker=0`. Uploads then stay queued.

## Disk encryption

Per-case keys protect the files, but not the case text in Postgres or `.env`. In a real
installation, put Docker's data folder, this folder and the backup disk on LUKS2 volumes (NFR-03):

    cryptsetup luksFormat --type luks2 /dev/sdX
    cryptsetup luksAddKey /dev/sdX                                       # a recovery passphrase
    cryptsetup luksHeaderBackup /dev/sdX --header-backup-file justitia-luks-header.img

`luksFormat` erases the disk. Keep the header file and the recovery passphrase away from the server.

## Backups

The Admin presses "Back up now" on the dashboard. The backup holds the whole database and every case
file, encrypted with `BACKUP_PASSPHRASE`, and appears in `BACKUP_PATH`. It does not hold the master
key. A deleted case stays in older backups until they are deleted, `BACKUP_KEEP_DAYS` later.

To restore, install the same version of Justitia with the same `JUSTITIA_MASTER_KEY` and
`BACKUP_PASSPHRASE` and an empty database, put the file in `BACKUP_PATH`, and run:

    docker compose run --rm backup python -m backend.backup.restore justitia-20261223-101500.backup

Keep the master key and the passphrase together, outside the server. A backup is useless without both.

## Developing without rebuilding images

    docker compose --profile dev up -d postgres mailpit
    pip install -r backend/requirements.txt
    python -m backend.db.migrate
    python -m backend.cases.run_worker   # in its own terminal; needs requirements-models.txt
    SMTP_HOST=127.0.0.1 APP_BASE_URL=http://localhost:3000 uvicorn backend.api.app:app --reload
    cd frontend && npm install && API_URL=http://127.0.0.1:8000 npm run dev

## Tests

| Command | Covers |
| --- | --- |
| `python -m pytest tests/test_document_storage.py` | Case files, the queue and deletion. Also against a real Garage when `GARAGE_TEST_ENDPOINT` is set. |
| `python -m pytest tests/api` | The API and the database rules. Makes and drops its own database. |
| `cd frontend && npm run e2e` | The whole app in a browser. Needs the full stack running with an **empty** database, and adds test data to it. |

## Who can see a case

`case_members.access` decides, and Postgres row-level security enforces it on every case table,
so a query that forgets to check still returns nothing. Code that touches case data must say who
is asking:

    with db_session(case_id=case_id, user_id=user.id) as conn:

`access` is filled in by triggers: `owner` for the case's owner, `upload_only` for Clerks, `edit`
for other advocates. Never set it by hand. The Admin sees case names and members through
`admin_list_cases()` and nothing else.
