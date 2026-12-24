"""Restores a backup into an empty installation (see docs/running.md):

    python -m backend.backup.restore justitia-20261223-101500.backup
"""

from __future__ import annotations

import argparse
import sys

from backend.backup.archive import restore_backup
from backend.backup.run_service import backup_dir, passphrase
from backend.backup.stream import BackupError
from backend.storage import StorageUnavailableError, get_file_storage


def main() -> None:
    parser = argparse.ArgumentParser(description="Restore a Justitia backup into an empty installation.")
    parser.add_argument("file", help="File name in the backup folder, or a full path.")
    args = parser.parse_args()
    try:
        with open(backup_dir() / args.file, "rb") as source:
            result = restore_backup(source, get_file_storage(), passphrase())
    except FileNotFoundError:
        sys.exit(f"No such backup: {backup_dir() / args.file}")
    except (BackupError, StorageUnavailableError) as exc:
        sys.exit(f"The restore stopped and the database is unchanged. {exc}")
    print(f"Restored the backup of {result['created_at']}, with {result['files']} files. People can sign in again.")


if __name__ == "__main__":
    main()
