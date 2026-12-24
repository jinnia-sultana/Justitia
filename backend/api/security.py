"""Password hashing, one-time codes, random tokens and key handling."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time

import pyotp
import segno
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError
from cryptography.fernet import Fernet, InvalidToken
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.hashes import SHA256
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from backend.api.config import get_settings

TOTP_PERIOD = 30
SETUP_TOKEN_TTL = 60 * 60
PREAUTH_TTL = 5 * 60

# NFR-04: 64 MiB, 3 iterations.
_hasher = PasswordHasher(memory_cost=64 * 1024, time_cost=3, parallelism=1)
_DUMMY_HASH = _hasher.hash(secrets.token_urlsafe(32))


def _key(purpose: str) -> bytes:
    """A separate key per purpose, so one kind of token can never pass for another."""
    return HKDF(SHA256(), 32, salt=None, info=f"justitia:{purpose}".encode()).derive(
        get_settings().master_key
    )


# --- Passwords and recovery keys --------------------------------------------------


def hash_secret(value: str) -> str:
    return _hasher.hash(value)


def verify_secret(stored: str | None, value: str) -> bool:
    """Check against `stored`; with none, spend the same time and return False."""
    try:
        return _hasher.verify(stored or _DUMMY_HASH, value) and stored is not None
    except (VerificationError, InvalidHashError):
        return False


_KEY_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"


def new_recovery_key() -> str:
    """120 bits, grouped for writing down, without characters that look alike."""
    raw = "".join(secrets.choice(_KEY_ALPHABET) for _ in range(24))
    return "-".join(raw[i : i + 4] for i in range(0, 24, 4))


def normalize_recovery_key(value: str) -> str:
    raw = "".join(c for c in value.upper() if c.isalnum())
    return "-".join(raw[i : i + 4] for i in range(0, len(raw), 4))


# --- Random tokens ----------------------------------------------------------------


def new_token() -> str:
    return secrets.token_urlsafe(32)


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def csrf_token(session_token: str) -> str:
    return hmac.new(_key("csrf"), session_token.encode(), hashlib.sha256).hexdigest()


# --- Short-lived sealed tokens, held by the browser and unreadable to it ------------


def _fernet(purpose: str) -> Fernet:
    return Fernet(base64.urlsafe_b64encode(_key(purpose)))


def seal(purpose: str, payload: dict) -> str:
    return _fernet(purpose).encrypt(json.dumps(payload).encode()).decode()


def unseal(purpose: str, token: str, ttl: int) -> dict | None:
    try:
        return json.loads(_fernet(purpose).decrypt(token.encode(), ttl=ttl))
    except InvalidToken:
        return None


# --- Encryption at rest -----------------------------------------------------------


def _encrypt(purpose: str, plain: bytes, bound_to: str) -> bytes:
    nonce = secrets.token_bytes(12)
    return nonce + AESGCM(_key(purpose)).encrypt(nonce, plain, bound_to.encode())


def encrypt_totp_secret(secret: str, user_id: str) -> bytes:
    return _encrypt("totp", secret.encode(), user_id)


def decrypt_totp_secret(blob: bytes, user_id: str) -> str:
    return AESGCM(_key("totp")).decrypt(blob[:12], blob[12:], user_id.encode()).decode()


def new_wrapped_case_key(case_id: str) -> bytes:
    """A fresh AES-256 data key for one case, wrapped by the master key (NFR-03)."""
    return _encrypt("case-key", AESGCM.generate_key(256), case_id)


def unwrap_case_key(blob: bytes, case_id: str) -> bytes:
    """Raises cryptography's InvalidTag for another case's key or another master key."""
    return AESGCM(_key("case-key")).decrypt(blob[:12], blob[12:], case_id.encode())


def master_key_check() -> str:
    """Tells whether two installations share a master key, without revealing it."""
    return _key("master-key-check").hex()


# --- Authenticator codes ----------------------------------------------------------


def match_totp(secret: str, code: str, last_step: int) -> int | None:
    """Return the time step `code` matches, one window either side, newer than `last_step`."""
    totp = pyotp.TOTP(secret)
    now = int(time.time()) // TOTP_PERIOD
    for step in (now, now - 1, now + 1):
        if step > last_step and hmac.compare_digest(totp.at(step * TOTP_PERIOD), code):
            return step
    return None


def new_two_factor(purpose: str, subject: str, email: str) -> dict:
    """What the 2FA setup screen needs. Nothing is stored until the user proves the code:
    the sealed setup_token carries the secret and is bound to `subject`."""
    secret = pyotp.random_base32()
    recovery_key = new_recovery_key()
    uri = pyotp.TOTP(secret).provisioning_uri(name=email, issuer_name="Justitia")
    return {
        "secret": secret,
        "qr": segno.make(uri, error="m").svg_data_uri(scale=5, border=4, light="#fff"),
        "recovery_key": recovery_key,
        "setup_token": seal(
            f"setup-{purpose}", {"sub": subject, "secret": secret, "recovery_key": recovery_key}
        ),
    }


def open_setup_token(purpose: str, subject: str, token: str) -> dict | None:
    data = unseal(f"setup-{purpose}", token, SETUP_TOKEN_TTL)
    return data if data and data["sub"] == subject else None
