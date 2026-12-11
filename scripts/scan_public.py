"""Pre-publish scan: fail when a file that Git would publish contains a secret or a private identifier.

Generic patterns live here. Project-private terms (names, internal IDs, old hostnames) are read from
`scan-terms.local.txt`, one regular expression per line; that file is ignored by Git, so the terms
themselves are never published. Values in a local `.env` are matched literally.

    uv run poe scan
"""
import re
import subprocess
import sys
from pathlib import Path

PATTERNS = {
    "api key": r"\b(?:sk-(?:proj|ant|lf)-[A-Za-z0-9_-]{16,}|pk-lf-[A-Za-z0-9-]{16,}|AIza[0-9A-Za-z_-]{30,}|ghp_[A-Za-z0-9]{30,})",
    "url with password": r"\b(?:postgres(?:ql)?|rediss?)://[^\s:@/]+:(?!\$|planner-local)[^\s@/]{6,}@",
    "jwt": r"\beyJ[A-Za-z0-9_-]{20,}\.[A-Za-z0-9_-]{20,}\.",
    "private key": r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    "home path": r"/(?:Users|home)/[a-z][a-z0-9_-]+/",
    "personal email": r"\b[A-Za-z0-9._%+-]+@(?:gmail|outlook|hotmail|qq|163|icloud)\.com\b",
    "hosted url": r"\b[a-z0-9-]+-[a-z0-9]{10}-[a-z]{2}\.a\.run\.app\b|\b[a-z0-9-]+\.vercel\.app\b",
}
SKIP_SUFFIXES = {".png", ".jpg", ".ico", ".woff", ".woff2", ".lock", ".csv"}
SKIP_NAMES = {"package-lock.json", "uv.lock"}


def published_files() -> list[Path]:
    out = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"],
                         capture_output=True, text=True, check=True).stdout
    return [Path(line) for line in out.splitlines()
            if Path(line).suffix not in SKIP_SUFFIXES and Path(line).name not in SKIP_NAMES]


def private_patterns() -> dict[str, str]:
    patterns = {}
    terms = Path("scan-terms.local.txt")
    if terms.exists():
        for line in terms.read_text().splitlines():
            if line.strip() and not line.startswith("#"):
                patterns[f"private term {len(patterns) + 1}"] = line.strip()
    env = Path(".env")
    if env.exists():
        for line in env.read_text().splitlines():
            _, _, value = line.partition("=")
            value = value.strip().strip("\"'")
            if len(value) >= 12 and not line.lstrip().startswith("#"):
                patterns[f"value of {line.split('=')[0].strip()}"] = re.escape(value)
    return patterns


def main() -> int:
    patterns = {name: re.compile(rule) for name, rule in PATTERNS.items()}
    patterns |= {name: re.compile(rule, re.I) for name, rule in private_patterns().items()}
    hits = 0
    for path in published_files():
        try:
            text = path.read_text()
        except (UnicodeDecodeError, FileNotFoundError):
            continue
        for number, line in enumerate(text.splitlines(), 1):
            for name, rule in patterns.items():
                if rule.search(line):
                    hits += 1
                    print(f"{path}:{number}: {name}")  # the matched text is not printed
    print(f"{hits} finding(s) in {len(published_files())} files")
    return 1 if hits else 0


if __name__ == "__main__":
    sys.exit(main())
