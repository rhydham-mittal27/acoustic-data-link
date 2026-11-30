"""Publish the public part of this repository to GitHub without its private history.

    uv run python tools/publish_public.py            # build the 'public' branch commit and show what it contains
    uv run python tools/publish_public.py --push     # ... and push it to origin/main

How it works (git plumbing, nothing in the working tree changes):
  1. take the tree of HEAD into a temporary index;
  2. remove the PRIVATE paths below from that index;
  3. scan every remaining file: forbidden paths and extensions, file size, e-mail addresses other than the author's;
  4. write the tree and commit it on the local branch 'public', whose only parent is the previous 'public' commit.
The private history (which contains the private paths) is never pushed: the public branch shares no commit with it.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ["docs/prompt_library"]                 # career plans, applications, internal prompt text
FORBIDDEN_PARTS = ("docs/correspondence", "docs/related_work/cache", "security/refs", "experiment-4/watermark",
                   "experiment-4/runtime", ".logger")
FORBIDDEN_EXT = (".wav", ".flac", ".mp3", ".m4a", ".zip", ".tgz", ".env", ".key", ".pem")
MAX_BYTES = 20 * 1024 * 1024
ALLOWED_EMAILS = {"rhydham937@gmail.com", "noreply@anthropic.com"}
EMAIL = re.compile(rb"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
TEXT_EXT = (".py", ".tex", ".md", ".txt", ".bib", ".toml", ".m", ".json", ".gitignore")


def git(*args, env=None, input_=None) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, env=env, input=input_, capture_output=True, text=True,
                          check=True).stdout.strip()


def main(push: bool) -> None:
    if git("status", "--porcelain", "--untracked-files=no"):
        sys.exit("commit or stash tracked changes first: the public commit is built from HEAD")
    head = git("rev-parse", "HEAD")
    with tempfile.TemporaryDirectory() as d:
        env = dict(os.environ, GIT_INDEX_FILE=str(Path(d) / "index"))
        git("read-tree", "HEAD", env=env)
        for p in PRIVATE:
            git("rm", "--cached", "-r", "-q", "--ignore-unmatch", p, env=env)
        files = git("ls-files", env=env).splitlines()
        problems = []
        for f in files:
            if any(part in f for part in FORBIDDEN_PARTS) or f.lower().endswith(FORBIDDEN_EXT):
                problems.append(f"forbidden path: {f}")
            blob = subprocess.run(["git", "show", f"{head}:{f}"], cwd=ROOT, capture_output=True).stdout
            if len(blob) > MAX_BYTES:
                problems.append(f"too large ({len(blob)} B): {f}")
            if f.endswith(TEXT_EXT):
                for m in set(EMAIL.findall(blob)):
                    addr = m.decode(errors="replace").lower()
                    if addr not in ALLOWED_EMAILS and not addr.endswith((".png", ".pdf", ".json")):
                        problems.append(f"e-mail address {addr} in {f}")
        if problems:
            sys.exit("NOT published:\n  " + "\n  ".join(problems))
        tree = git("write-tree", env=env)
    parent = subprocess.run(["git", "rev-parse", "--verify", "-q", "public"], cwd=ROOT, capture_output=True,
                            text=True).stdout.strip()
    if parent and git("rev-parse", f"{parent}^{{tree}}") == tree:
        print(f"public branch already up to date ({parent[:7]})")
    else:
        msg = f"Public snapshot of {head[:7]}\n\nPrivate paths excluded: {', '.join(PRIVATE)}."
        args = ["commit-tree", tree, "-m", msg] + (["-p", parent] if parent else [])
        commit = git(*args)
        git("update-ref", "refs/heads/public", commit)
        print(f"public branch -> {commit[:7]} ({len(files)} files, tree {tree[:7]}, from {head[:7]})")
    if push:
        print(git("push", "origin", "public:main"))


if __name__ == "__main__":
    main("--push" in sys.argv)
