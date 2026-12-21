# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Webhook HMAC-SHA256 verification, RFC 8017 RS256 App JWTs, and installation tokens."""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import importlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import httpx

    from finitum_platform.github_app.config import GitHubAppSettings

_SIGNATURE_PREFIX = "sha256="
_JWT_CLOCK_SKEW_SECONDS = 60
_JWT_LIFETIME_SECONDS = 540
_TOKEN_REFRESH_BUFFER_SECONDS = 60
_SHA256_DIGEST_INFO_PREFIX = bytes.fromhex("3031300d060960864801650304020105000420")


class WebhookAuthError(PermissionError):
    """Raised when ``X-Hub-Signature-256`` is missing, malformed, or invalid."""


def compute_webhook_signature(secret: str, payload: bytes) -> str:
    """Compute the ``sha256=<hex>`` GitHub webhook HMAC signature."""
    digest = hmac.new(secret.encode("utf-8"), payload, hashlib.sha256).hexdigest()
    return f"{_SIGNATURE_PREFIX}{digest}"


def verify_webhook_signature(
    *,
    secret: str,
    payload: bytes,
    signature_header: str | None,
) -> None:
    """Verify ``X-Hub-Signature-256`` in constant time or raise :class:`WebhookAuthError`."""
    if not secret:
        msg = "Webhook secret is not configured on this server."
        raise WebhookAuthError(msg)
    if not signature_header or not signature_header.startswith(_SIGNATURE_PREFIX):
        msg = "Missing or malformed X-Hub-Signature-256 header."
        raise WebhookAuthError(msg)
    expected = compute_webhook_signature(secret, payload)
    if not hmac.compare_digest(expected, signature_header.strip()):
        msg = "Webhook HMAC-SHA256 signature verification failed."
        raise WebhookAuthError(msg)


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _read_der_tlv(data: bytes, offset: int) -> tuple[int, bytes, int]:
    """Read a single ASN.1 DER ``(tag, value, next_offset)`` element."""
    if offset + 2 > len(data):
        msg = "Truncated ASN.1 DER header in RSA private key."
        raise ValueError(msg)
    tag = data[offset]
    first_len = data[offset + 1]
    if first_len < 0x80:
        length = first_len
        pos = offset + 2
    else:
        num_octets = first_len & 0x7F
        if num_octets == 0 or offset + 2 + num_octets > len(data):
            msg = "Malformed ASN.1 DER length prefix in RSA private key."
            raise ValueError(msg)
        length = int.from_bytes(data[offset + 2 : offset + 2 + num_octets], "big")
        pos = offset + 2 + num_octets
    end = pos + length
    if end > len(data):
        msg = "ASN.1 DER value exceeds buffer in RSA private key."
        raise ValueError(msg)
    return tag, data[pos:end], end


def _parse_pkcs1_rsa(der: bytes) -> tuple[int, int, int]:
    """Parse PKCS#1 ``RSAPrivateKey`` DER sequence into ``(n, e, d)``."""
    outer_tag, seq_bytes, _ = _read_der_tlv(der, 0)
    if outer_tag != 0x30:
        msg = "Expected ASN.1 SEQUENCE in PKCS#1 RSA key."
        raise ValueError(msg)
    integers: list[int] = []
    cursor = 0
    while cursor < len(seq_bytes) and len(integers) < 4:
        tag, val, cursor = _read_der_tlv(seq_bytes, cursor)
        if tag != 0x02:
            msg = "Expected ASN.1 INTEGER in PKCS#1 RSA key."
            raise ValueError(msg)
        integers.append(int.from_bytes(val, "big"))
    if len(integers) < 4:
        msg = "Incomplete PKCS#1 RSA private key parameters."
        raise ValueError(msg)
    return integers[1], integers[2], integers[3]


def _extract_rsa_private_key(pem: str) -> tuple[int, int, int]:
    """Extract ``(modulus_n, public_e, private_d)`` from PKCS#8 or PKCS#1 PEM."""
    body_lines = [
        line.strip()
        for line in pem.strip().splitlines()
        if line.strip() and not line.strip().startswith("-----")
    ]
    if not body_lines:
        msg = "Empty RSA private key PEM."
        raise ValueError(msg)
    try:
        der = base64.b64decode("".join(body_lines), validate=True)
    except binascii.Error as exc:
        msg = "Invalid Base64 body inside RSA private key PEM."
        raise ValueError(msg) from exc

    outer_tag, seq_bytes, _ = _read_der_tlv(der, 0)
    if outer_tag != 0x30:
        msg = "Expected outer ASN.1 SEQUENCE in RSA private key."
        raise ValueError(msg)
    _, _, cursor = _read_der_tlv(seq_bytes, 0)
    second_tag, _, cursor = _read_der_tlv(seq_bytes, cursor)
    if second_tag == 0x30:
        third_tag, pkcs1_bytes, _ = _read_der_tlv(seq_bytes, cursor)
        if third_tag != 0x04:
            msg = "Expected PKCS#8 privateKey OCTET STRING."
            raise ValueError(msg)
        return _parse_pkcs1_rsa(pkcs1_bytes)
    return _parse_pkcs1_rsa(der)


def _encode_rs256_stdlib(claims: dict[str, Any], private_key_pem: str) -> str:
    """Mint a deterministic RFC 7515 / RFC 8017 RSASSA-PKCS1-v1_5 SHA-256 JWT."""
    modulus_n, _, private_d = _extract_rsa_private_key(private_key_pem)
    key_bytes = (modulus_n.bit_length() + 7) // 8
    if key_bytes < 64:
        msg = f"RSA modulus too short ({modulus_n.bit_length()} bits) for RS256."
        raise ValueError(msg)

    header_b64 = _b64url_encode(b'{"alg":"RS256","typ":"JWT"}')
    payload_raw = json.dumps(claims, separators=(",", ":"), sort_keys=True).encode("utf-8")
    payload_b64 = _b64url_encode(payload_raw)
    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")

    digest_info = _SHA256_DIGEST_INFO_PREFIX + hashlib.sha256(signing_input).digest()
    pad_len = key_bytes - len(digest_info) - 3
    encoded_msg = b"\x00\x01" + (b"\xff" * pad_len) + b"\x00" + digest_info
    sig_int = pow(int.from_bytes(encoded_msg, "big"), private_d, modulus_n)
    sig_b64 = _b64url_encode(sig_int.to_bytes(key_bytes, "big"))
    return f"{header_b64}.{payload_b64}.{sig_b64}"


def create_app_jwt(
    *,
    app_id: str,
    private_key_pem: str,
    now_epoch: int | None = None,
) -> str:
    """Mint a short-lived RS256 JWT authenticating the GitHub App itself."""
    issued_now = int(datetime.now(tz=UTC).timestamp()) if now_epoch is None else now_epoch
    claims: dict[str, Any] = {
        "iat": issued_now - _JWT_CLOCK_SKEW_SECONDS,
        "exp": issued_now + _JWT_LIFETIME_SECONDS,
        "iss": app_id,
    }
    try:
        jwt_mod = importlib.import_module("jwt")
        token = jwt_mod.encode(claims, private_key_pem, algorithm="RS256")
        return str(token)
    except ModuleNotFoundError:
        return _encode_rs256_stdlib(claims, private_key_pem)


@dataclass(frozen=True, slots=True)
class CachedInstallationToken:
    """Short-lived 1-hour GitHub App installation token with UTC expiry."""

    token: str
    expires_at_epoch: int


class InstallationTokenProvider:
    """Exchanges App JWTs for short-lived, installation-scoped GitHub API tokens."""

    def __init__(self, settings: GitHubAppSettings) -> None:
        self._settings = settings
        self._cache: dict[int, CachedInstallationToken] = {}

    async def get_token(self, installation_id: int, http_client: httpx.AsyncClient) -> str:
        """Return a valid installation token, refreshing before expiration."""
        now_epoch = int(datetime.now(tz=UTC).timestamp())
        cached = self._cache.get(installation_id)
        if (
            cached is not None
            and cached.expires_at_epoch - now_epoch > _TOKEN_REFRESH_BUFFER_SECONDS
        ):
            return cached.token

        app_jwt = create_app_jwt(
            app_id=self._settings.app_id,
            private_key_pem=self._settings.private_key_pem,
            now_epoch=now_epoch,
        )
        url = f"{self._settings.github_api_base}/app/installations/{installation_id}/access_tokens"
        response = await http_client.post(
            url,
            headers={
                "Authorization": f"Bearer {app_jwt}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
            },
        )
        response.raise_for_status()
        body = response.json()
        token_str = str(body["token"])
        expires_raw = str(body["expires_at"])
        expires_dt = datetime.fromisoformat(expires_raw)
        self._cache[installation_id] = CachedInstallationToken(
            token=token_str,
            expires_at_epoch=int(expires_dt.timestamp()),
        )
        return token_str
