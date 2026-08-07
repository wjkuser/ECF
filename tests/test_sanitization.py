import re
import subprocess
from pathlib import Path


def test_repository_has_no_private_machine_literals() -> None:
    root = Path(__file__).resolve().parents[1]
    separator = re.escape("/")
    forbidden = (
        ("root absolute path", re.compile(separator + "root" + separator)),
        (
            "home absolute path",
            re.compile(separator + "home" + separator + r"[^/\s\"']+" + separator),
        ),
        (
            "IPv4 host literal",
            re.compile(r"(?<!==)(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])"),
        ),
        (
            "Windows user path",
            re.compile(r"[A-Za-z]:[\\/]Users[\\/][^\\/\s\"']+[\\/]", re.IGNORECASE),
        ),
        ("inline ssh password", re.compile("ssh" + r"pass\s+-p\s+\S+", re.IGNORECASE)),
    )
    suffixes = {".py", ".sh", ".md", ".toml", ".txt", ".yaml", ".yml"}
    violations = []
    tracked_or_public = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=root,
        check=True,
        stdout=subprocess.PIPE,
    ).stdout.decode("utf-8")
    for relative in filter(None, tracked_or_public.split("\0")):
        path = root / relative
        if not path.is_file() or path.suffix not in suffixes:
            continue
        text = path.read_text(encoding="utf-8")
        for label, pattern in forbidden:
            if pattern.search(text):
                violations.append((path.relative_to(root), label))
    assert not violations
