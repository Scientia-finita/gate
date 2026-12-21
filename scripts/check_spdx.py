# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Verify Apache-2.0 LICENSE, NOTICE, LF line endings, and 2-line SPDX source headers."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

EXPECTED_HEADERS: dict[str, tuple[str, str]] = {
    ".rs": ("// Copyright 2026 Zuhal Karadavut", "// SPDX-License-Identifier: Apache-2.0"),
    ".ts": ("// Copyright 2026 Zuhal Karadavut", "// SPDX-License-Identifier: Apache-2.0"),
    ".tsx": ("// Copyright 2026 Zuhal Karadavut", "// SPDX-License-Identifier: Apache-2.0"),
    ".js": ("// Copyright 2026 Zuhal Karadavut", "// SPDX-License-Identifier: Apache-2.0"),
    ".mjs": ("// Copyright 2026 Zuhal Karadavut", "// SPDX-License-Identifier: Apache-2.0"),
    ".wgsl": ("// Copyright 2026 Zuhal Karadavut", "// SPDX-License-Identifier: Apache-2.0"),
    ".lean": ("-- Copyright 2026 Zuhal Karadavut", "-- SPDX-License-Identifier: Apache-2.0"),
    ".sql": ("-- Copyright 2026 Zuhal Karadavut", "-- SPDX-License-Identifier: Apache-2.0"),
    ".py": ("# Copyright 2026 Zuhal Karadavut", "# SPDX-License-Identifier: Apache-2.0"),
    ".css": ("/* Copyright 2026 Zuhal Karadavut */", "/* SPDX-License-Identifier: Apache-2.0 */"),
}


def _check_root_legal_files(repo_root: Path) -> list[str]:
    errors: list[str] = []
    license_path = repo_root / "LICENSE"
    if not license_path.is_file():
        errors.append("Missing root LICENSE file")
    else:
        lic_text = license_path.read_text(encoding="utf-8")
        if len(lic_text) < 10000 or "Apache License" not in lic_text:
            errors.append("LICENSE does not contain full Apache License, Version 2.0 text")

    notice_path = repo_root / "NOTICE"
    if not notice_path.is_file():
        errors.append("Missing root NOTICE file")
    else:
        notice_text = notice_path.read_text(encoding="utf-8")
        if (
            "Copyright 2026 Zuhal Karadavut" not in notice_text
            or "Licensed under the Apache License, Version 2.0." not in notice_text
        ):
            errors.append("NOTICE is missing required attribution or Apache-2.0 statement")
    return errors


def _repo_files(repo_root: Path) -> list[Path]:
    proc = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=repo_root,
        check=True,
        capture_output=True,
        text=True,
    )
    return [repo_root / rel for rel in proc.stdout.splitlines() if rel.strip()]


def _check_source_file(path: Path, repo_root: Path) -> str | None:
    expected = EXPECTED_HEADERS.get(path.suffix)
    if expected is None or not path.is_file():
        return None
    raw_bytes = path.read_bytes()
    rel = path.relative_to(repo_root).as_posix()
    if b"\r\n" in raw_bytes:
        return f"{rel}: contains CRLF line endings"
    lines = raw_bytes.decode("utf-8").splitlines()
    start = 1 if (lines and lines[0].startswith("#!")) else 0
    if len(lines) < start + 2 or (lines[start], lines[start + 1]) != expected:
        return f"{rel}: missing expected 2-line Apache-2.0 SPDX header"
    return None


def main() -> int:
    """Audit repository legal files and tracked source headers."""
    repo_root = Path(__file__).resolve().parent.parent
    errors = _check_root_legal_files(repo_root)
    checked = 0
    for path in _repo_files(repo_root):
        if path.suffix in EXPECTED_HEADERS and path.is_file():
            checked += 1
            err = _check_source_file(path, repo_root)
            if err is not None:
                errors.append(err)

    if errors:
        for msg in errors:
            print(f"SPDX check failed: {msg}", file=sys.stderr)
        return 1

    print(f"Verified Apache-2.0 LICENSE, NOTICE, and SPDX headers across {checked} source files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
