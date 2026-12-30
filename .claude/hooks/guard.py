"""Runs before Claude edits a file or runs a command. Exit code 2 blocks the action.

This is a safety net against accidents, not a perfect lock.
"""
import json
import re
import subprocess
import sys

PRIVATE = re.compile(r"\.(mp4|mov|avi|mkv|wav|mp3|m4a)$|^data/(raw|clips|consent|demo)/(?!\.gitkeep$)", re.I)


def block(reason):
    print(f"Blocked by FaunaSense guard: {reason}", file=sys.stderr)
    sys.exit(2)


def main():
    event = json.load(sys.stdin)
    tool, given = event.get("tool_name", ""), event.get("tool_input", {})
    if tool in ("Edit", "Write"):
        path = str(given.get("file_path", "")).replace("\\", "/")
        if re.search(r"(^|/)data/+(raw|consent)/", path):
            block("data/raw and data/consent are changed only by the students.")
        return
    cmd = str(given.get("command", "")).replace("\\", "/")
    if "data/consent" in cmd:
        block("consent forms are private.")
    if re.search(r"\b(rm|del|erase|rmdir|mv|move|Remove-Item|Move-Item)\b[^|;&]*data/raw", cmd, re.I):
        block("raw recordings cannot be replaced, so Claude never deletes or moves them.")
    if re.search(r"\bgit\b[^|;&]*\bpush\b[^|;&]*(\s-f\b|--force)", cmd):
        block("force push can erase your partner's work.")
    if re.search(r"\bgit\b[^|;&]*\b(commit|push)\b", cmd):
        names = subprocess.run(["git", "ls-files", "--cached"], capture_output=True, text=True,
                               cwd=event.get("cwd") or None).stdout.splitlines()
        bad = [n for n in names if PRIVATE.search(n)]
        if bad:
            block(f"private recordings are staged for GitHub: {bad[:3]}. Run: git rm --cached <file>")


main()
