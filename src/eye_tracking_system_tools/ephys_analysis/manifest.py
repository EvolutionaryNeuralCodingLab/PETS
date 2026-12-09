"""The record each run leaves next to its results: what code, what settings, what inputs, what came out."""
from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]


def git_state() -> dict:
    def g(*a):
        try:
            return subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True,
                                  timeout=20).stdout.strip()
        except Exception:
            return ""
    # tracked changes anywhere, plus files not yet in git under src/ and configs/ (code that ran
    # but has no commit to point to)
    status = "\n".join(x for x in (g("status", "--porcelain", "--untracked-files=no"),
                                    g("status", "--porcelain", "--untracked-files=all", "--", "src", "configs"))
                        if x)
    status = "\n".join(dict.fromkeys(status.splitlines()))
    return {"commit": g("rev-parse", "HEAD"), "branch": g("rev-parse", "--abbrev-ref", "HEAD"),
            "describe": g("describe", "--tags", "--always", "--dirty"),
            "clean": status == "", "modified": status.splitlines()[:50]}


def versions() -> dict:
    out = {"python": sys.version.split()[0], "platform": platform.platform()}
    for m in ("numpy", "scipy", "pandas", "matplotlib"):
        try:
            out[m] = __import__(m).__version__
        except Exception:
            pass
    return out


def file_record(p) -> dict:
    p = Path(p)
    try:
        st = p.stat()
        return {"path": str(p), "bytes": st.st_size,
                "mtime": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime))}
    except FileNotFoundError:
        return {"path": str(p), "missing": True}


class Run:
    """A run folder written as ``<dir>.partial`` and renamed when it finishes."""

    def __init__(self, final_dir: Path, analysis: str, cfg: dict, params: dict):
        self.final = Path(final_dir)
        self.dir = self.final.with_name(self.final.name + ".partial")
        if self.final.exists() or self.dir.exists():
            raise FileExistsError(f"{self.final} (or its .partial) exists; runs are never overwritten")
        self.dir.mkdir(parents=True)
        self.t0 = time.time()
        self.m = {"analysis": analysis, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
                  "git": git_state(), "versions": versions(), "command": sys.argv,
                  "config": {k: v for k, v in cfg.items() if k != "analyses"}, "params": params,
                  "inputs": [], "counts": {}, "outputs": [], "notes": []}

    def input(self, *paths):
        for p in paths:
            self.m["inputs"].append(file_record(p))

    def count(self, **kw):
        self.m["counts"].update(kw)

    def note(self, text: str):
        self.m["notes"].append(text)

    def path(self, name: str) -> Path:
        return self.dir / name

    def finish(self, readme: str) -> Path:
        self.m["seconds"] = round(time.time() - self.t0)
        self.m["outputs"] = sorted(str(p.relative_to(self.dir)) for p in self.dir.rglob("*") if p.is_file())
        (self.dir / "run_manifest.json").write_text(json.dumps(self.m, indent=1, default=str))
        g = self.m["git"]
        head = (f"Code: PETS {g['describe']} ({g['branch']}, {g['commit'][:10]})"
                + ("" if g["clean"] else " with uncommitted changes, listed in run_manifest.json"))
        (self.dir / "README.md").write_text(readme.rstrip() + f"\n\n{head}.\n"
                                            f"Settings, inputs and counts: run_manifest.json.\n")
        os.replace(self.dir, self.final)
        return self.final
