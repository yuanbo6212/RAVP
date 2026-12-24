"""Verify the source tree, documentation and synthetic fixtures."""

from hashlib import file_digest
import json
from pathlib import Path, PurePosixPath
import sys


def main():
    root = Path(__file__).resolve().parent
    manifest = json.loads((root / "SHA256_MANIFEST.json").read_bytes())
    entries = manifest["files"]
    seen = set()
    errors = []
    for row in entries:
        name = PurePosixPath(row["path"])
        if name.is_absolute() or any(part in ("", ".", "..") for part in name.parts) or name in seen:
            raise ValueError(f"Invalid manifest path: {row['path']}")
        seen.add(name)
        path = root.joinpath(*name.parts)
        if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(root):
            errors.append(f"{name}: missing or invalid path")
            continue
        if path.stat().st_size != row["bytes"]:
            errors.append(f"{name}: unexpected size")
            continue
        with path.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != row["sha256"]:
                errors.append(f"{name}: SHA-256 mismatch")
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    print(f"Verified {len(entries)} release files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
