# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Shared tenant constants and deterministic stdlib PKCS#8 RSA fixtures."""

from __future__ import annotations

import base64
import hashlib
import math

import pytest

from finitum_platform import GitHubAppSettings

TENANT_A = "11111111-1111-4111-8111-111111111111"
TENANT_B = "22222222-2222-4222-8222-222222222222"


def _der_len(length: int) -> bytes:
    if length < 0x80:
        return bytes([length])
    encoded = length.to_bytes((length.bit_length() + 7) // 8, "big")
    return bytes([0x80 | len(encoded)]) + encoded


def _der_tlv(tag: int, payload: bytes) -> bytes:
    return bytes([tag]) + _der_len(len(payload)) + payload


def _der_int(value: int) -> bytes:
    if value == 0:
        return _der_tlv(0x02, b"\x00")
    raw = value.to_bytes((value.bit_length() + 7) // 8, "big")
    if raw[0] & 0x80:
        raw = b"\x00" + raw
    return _der_tlv(0x02, raw)


def _is_probable_prime(candidate: int) -> bool:
    for witness in (2, 3, 5, 7, 11, 13, 17, 19, 23):
        if candidate % witness == 0:
            return candidate == witness
    d_val = candidate - 1
    rounds = 0
    while d_val % 2 == 0:
        d_val //= 2
        rounds += 1
    for base in (2, 3, 5, 7, 11, 13, 17):
        x_val = pow(base, d_val, candidate)
        if x_val in (1, candidate - 1):
            continue
        for _ in range(rounds - 1):
            x_val = pow(x_val, 2, candidate)
            if x_val == candidate - 1:
                break
        else:
            return False
    return True


def _deterministic_prime(seed_label: bytes, bits: int = 512) -> int:
    digest = hashlib.sha512(seed_label).digest()
    raw = int.from_bytes(digest * ((bits // 512) + 1), "big")
    candidate = (raw & ((1 << bits) - 1)) | (1 << (bits - 1)) | 1
    while not _is_probable_prime(candidate):
        candidate += 2
    return candidate


def _build_ephemeral_pkcs8_rsa() -> tuple[str, int, int]:
    """Generate a deterministic 1024-bit PKCS#8 RSA keypair in pure Python stdlib."""
    pub_e = 65537
    prime_p = _deterministic_prime(b"finitum-ephemeral-rsa-p", 512)
    prime_q = _deterministic_prime(b"finitum-ephemeral-rsa-q", 512)
    while prime_p == prime_q or math.gcd(pub_e, (prime_p - 1) * (prime_q - 1)) != 1:
        prime_q = _deterministic_prime(str(prime_q).encode("ascii"), 512)

    mod_n = prime_p * prime_q
    phi_n = (prime_p - 1) * (prime_q - 1)
    priv_d = pow(pub_e, -1, phi_n)
    dp = priv_d % (prime_p - 1)
    dq = priv_d % (prime_q - 1)
    q_inv = pow(prime_q, -1, prime_p)

    pkcs1_seq = _der_tlv(
        0x30,
        b"".join(
            [
                _der_int(0),
                _der_int(mod_n),
                _der_int(pub_e),
                _der_int(priv_d),
                _der_int(prime_p),
                _der_int(prime_q),
                _der_int(dp),
                _der_int(dq),
                _der_int(q_inv),
            ]
        ),
    )
    rsa_oid = bytes.fromhex("06092a864886f70d0101010500")
    alg_id = _der_tlv(0x30, rsa_oid)
    pkcs8_der = _der_tlv(0x30, _der_int(0) + alg_id + _der_tlv(0x04, pkcs1_seq))
    b64_raw = base64.b64encode(pkcs8_der).decode("ascii")
    b64_lines = [b64_raw[idx : idx + 64] for idx in range(0, len(b64_raw), 64)]
    pem = "\n".join(["-----BEGIN PRIVATE KEY-----", *b64_lines, "-----END PRIVATE KEY-----"])
    return pem, mod_n, pub_e


@pytest.fixture(scope="module")
def rsa_key_bundle() -> tuple[str, int, int]:
    return _build_ephemeral_pkcs8_rsa()


@pytest.fixture
def gh_settings(rsa_key_bundle: tuple[str, int, int]) -> GitHubAppSettings:
    pem, _, _ = rsa_key_bundle
    return GitHubAppSettings(
        app_id="987654",
        private_key_pem=pem,
        webhook_secret="top-secret-hmac",
        enable_manifest_setup=True,
    )
