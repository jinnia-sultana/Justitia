"""Settings every test needs, whichever folder it is in."""

import base64
import os

os.environ.setdefault("JUSTITIA_MASTER_KEY", base64.b64encode(b"k" * 32).decode())
