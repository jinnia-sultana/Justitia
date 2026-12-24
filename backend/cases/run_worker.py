"""Reads queued case documents until stopped: python -m backend.cases.run_worker"""

from __future__ import annotations

import logging
import signal
import sys

from backend.api.config import get_settings
from backend.cases.worker import IngestionWorker
from backend.db.connection import close_pool


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    get_settings()  # refuse to start without a valid master key
    # Stop at once when asked. The queue hands the unfinished document out again.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    try:
        IngestionWorker().run_forever()
    except KeyboardInterrupt:
        pass
    finally:
        close_pool()


if __name__ == "__main__":
    main()
