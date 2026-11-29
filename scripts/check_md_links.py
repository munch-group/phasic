#!/usr/bin/env python3
"""Broken relative links in the project's Markdown (phase 0a, plan §2.6).

usage: check_md_links.py [--count FILE] [FILE ...]

Default files: plans-and-findings/*.md, OPEN-ITEMS.md, PROJECT-OVERVIEW.md,
CLAUDE.md. Markdown is parsed with markdown-it-py (CommonMark), so text that
renders as code (inline code spans, fenced blocks) contains no links. Each
relative link target (anchor stripped; http(s)/mailto and pure anchors
skipped) is resolved from the LINKING file's directory and counts as present
only if it is git-tracked, or is a directory containing tracked files. So the
verdict is the same in the main checkout and in any worktree.
Prints "broken: <file>:<line>: <target>" per broken link and a summary; exit
1 if any link is broken. --count FILE also prints how many links FILE renders.
"""
import glob
import os
import subprocess
import sys

from markdown_it import MarkdownIt

ROOT = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True,
                      text=True, check=True).stdout.strip()


def tracked_sets():
    out = subprocess.run(["git", "-C", ROOT, "ls-files"], capture_output=True,
                         text=True, check=True).stdout
    files = set(out.splitlines())
    dirs = set()
    for f in files:
        d = os.path.dirname(f)
        while d:
            dirs.add(d)
            d = os.path.dirname(d)
    return files, dirs


def links(path):
    md = MarkdownIt("commonmark")
    with open(path, encoding="utf-8", errors="replace") as fh:
        tokens = md.parse(fh.read())
    for tok in tokens:
        if tok.type != "inline" or not tok.children:
            continue
        line = tok.map[0] + 1 if tok.map else 0
        for ch in tok.children:
            if ch.type == "link_open":
                yield line, ch.attrs.get("href", "")


def main():
    args = sys.argv[1:]
    count_file = None
    if "--count" in args:
        i = args.index("--count")
        count_file = args[i + 1]
        del args[i:i + 2]
    files = args or (sorted(glob.glob(os.path.join(ROOT, "plans-and-findings", "*.md")))
                     + [os.path.join(ROOT, f) for f in ("OPEN-ITEMS.md", "PROJECT-OVERVIEW.md", "CLAUDE.md")])
    tracked, tdirs = tracked_sets()
    broken = 0
    for path in files:
        path = os.path.abspath(path)
        rel_file = os.path.relpath(path, ROOT)
        for line, href in links(path):
            if not href or href.startswith(("http://", "https://", "mailto:", "#")):
                continue
            target = href.split("#", 1)[0]
            if not target:
                continue
            resolved = os.path.normpath(os.path.join(os.path.dirname(rel_file), target))
            if resolved not in tracked and resolved not in tdirs:
                print(f"broken: {rel_file}:{line}: {href}")
                broken += 1
    if count_file:
        n = sum(1 for _ in links(count_file))
        print(f"rendered links in {os.path.relpath(os.path.abspath(count_file), ROOT)}: {n}")
    print(f"summary: {broken} broken relative link(s)")
    sys.exit(1 if broken else 0)


if __name__ == "__main__":
    main()
