"""Verify the frozen replication files before rebuilding. Uses Python's standard library."""
from pathlib import Path
from hashlib import file_digest

def main():
    base = Path(__file__).resolve().parent
    manifest = (base / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
    failed = []
    for entry in manifest:
        expected, name = entry.split("  ", 1)
        path = (base / name).resolve()
        if not path.is_relative_to(base) or not path.is_file():
            failed.append(name)
            continue
        with path.open("rb") as f:
            if file_digest(f, "sha256").hexdigest() != expected:
                failed.append(name)
    if not manifest or failed:
        raise SystemExit("Missing or changed files: " + ", ".join(failed))
    print(f"PASS. Verified {len(manifest)} files.")

if __name__ == "__main__":
    main()

