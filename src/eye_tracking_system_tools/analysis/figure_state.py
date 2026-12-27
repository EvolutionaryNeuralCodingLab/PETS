"""Figure states (provisional / useful / finalized), their logs, and the overwrite guard.

The rules are in ``docs/figures.md``. In short:

* provisional: drafts; nothing here is needed.
* useful: ``<root>/<figure_id>/<figure_id>.pdf`` (vector, Type 42 Arial) and ``log.md``.
  Overwritten in place; each overwrite adds a line to the log's history.
* finalized: the full PLOS bundle; never written by code. Every function here refuses to
  write into a folder whose ``log.md`` says ``state: finalized``.
"""
from __future__ import annotations

import os
import shutil
import stat
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import matplotlib.pyplot as plt
import yaml

STATES = ("provisional", "useful", "finalized")
LOG = "log.md"
SANS = ["Arial", "Helvetica", "DejaVu Sans"]
SECTIONS = ("what it shows", "data sources", "selection and filters", "parameters",
            "how to remake it")


class FinalizedFigureError(RuntimeError):
    """Raised on any attempt to write into a finalized figure."""


def use_editable_fonts() -> None:
    """Arial, embedded as TrueType (Type 42). Call before drawing; leaves sizes alone."""
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = list(SANS)


def read_log(fig_dir: Path | str) -> tuple[dict[str, Any], str]:
    """The log's header and body; ({}, "") when there is no log."""
    p = Path(fig_dir) / LOG
    if not p.is_file():
        return {}, ""
    text = p.read_text(encoding="utf-8")
    if not text.startswith("---\n"):
        return {}, text
    head, _, body = text[4:].partition("\n---\n")
    return yaml.safe_load(head) or {}, body


def state_of(fig_dir: Path | str) -> str | None:
    return read_log(fig_dir)[0].get("state")


def assert_writable(fig_dir: Path | str) -> None:
    if state_of(fig_dir) == "finalized":
        raise FinalizedFigureError(
            f"{fig_dir} is finalized: code never writes there. Start a new figure id instead.")


def git_info(repo: Path | str | None = None) -> dict[str, Any]:
    repo = Path(repo or Path(__file__).resolve().parents[3])

    def g(*a):
        r = subprocess.run(["git", *a], cwd=repo, capture_output=True, text=True)
        return r.stdout.strip()

    return {"repository": "https://github.com/EvolutionaryNeuralCodingLab/PETS",
            "commit": g("rev-parse", "HEAD"), "branch": g("branch", "--show-current"),
            "clean": g("status", "--porcelain", "--untracked-files=no") == ""}


def _write_log(fig_dir: Path, header: dict[str, Any], sections: dict[str, str]) -> Path:
    body = []
    for name in SECTIONS:
        if sections.get(name):
            body.append(f"## {name.capitalize()}\n\n{sections[name].strip()}\n")
    for name, text in sections.items():
        if name not in SECTIONS and text:
            body.append(f"## {name.capitalize()}\n\n{text.strip()}\n")
    hist = header.get("history") or []
    if hist:
        body.append("## History\n\n" + "\n".join(f"- {h}" for h in hist) + "\n")
    text = "---\n" + yaml.safe_dump(header, sort_keys=False, allow_unicode=True) + "---\n\n"
    text += f"# {header.get('title', header['figure'])}\n\n" + "\n".join(body)
    p = fig_dir / LOG
    p.write_text(text, encoding="utf-8")
    return p


def publish_useful(files: dict[str, Path | str], root: Path | str, figure_id: str, *,
                   title: str, sections: dict[str, str], change: str,
                   meta: dict[str, Any] | None = None, code: dict[str, Any] | None = None) -> Path:
    """Put already-drawn PDFs into ``root/figure_id/`` as a useful figure and write its log.

    ``files`` maps a part name ("" for the figure itself) to a file; the file keeps its suffix
    and is named ``<figure_id>[_<part>]<suffix>``. ``change`` is the history line for this
    version. ``meta`` goes into the log header (animal, days, blocks, counts, …).
    """
    fig_dir = Path(root) / figure_id
    assert_writable(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    old, _ = read_log(fig_dir)
    names = []
    for part, src in files.items():
        src = Path(src)
        dest = fig_dir / f"{figure_id}{'_' + part if part else ''}{src.suffix}"
        shutil.copyfile(src, dest)
        names.append(dest.name)
    now = datetime.now().isoformat(timespec="seconds")
    code = dict(code or git_info())
    header = {"figure": figure_id, "state": "useful", "title": title,
              "made": old.get("made", now), "updated": now, **(meta or {}),
              "code": code, "files": sorted(set(names) | set(old.get("files") or [])),
              "history": [f"{now[:10]}: {change} (commit {code.get('commit', '?')[:7]}"
                          f"{'' if code.get('clean', True) else ', uncommitted changes'})"]
              + list(old.get("history") or [])}
    _write_log(fig_dir, header, sections)
    return fig_dir


def save_useful(fig, root: Path | str, figure_id: str, *, title: str, sections: dict[str, str],
                change: str, meta: dict[str, Any] | None = None, png: bool = True,
                **savefig_kwargs) -> Path:
    """Save a matplotlib figure as a useful figure (PDF, optional PNG preview) with its log."""
    tmp = Path(root) / figure_id / ".incoming"
    assert_writable(tmp.parent)
    tmp.mkdir(parents=True, exist_ok=True)
    try:
        plt.rcParams["pdf.fonttype"] = 42
        kw = {"bbox_inches": "tight", **savefig_kwargs}
        fig.savefig(tmp / "f.pdf", **kw)
        files = {"": tmp / "f.pdf"}
        if png:
            fig.savefig(tmp / "f.png", dpi=kw.pop("dpi", 200), **kw)
            files["preview"] = tmp / "f.png"
        return publish_useful(files, root, figure_id, title=title, sections=sections,
                              change=change, meta=meta)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def finalize(fig_dir: Path | str, *, approved_by: str, required: Iterable[str] = (
        "plots", "metadata/params.yaml", "metadata/cohort.yaml", "metadata/LOGIC.md",
        "replot.py", "caption.md")) -> None:
    """Mark a verified bundle finalized and make its files read-only. Only on Nimrod's word."""
    fig_dir = Path(fig_dir)
    assert_writable(fig_dir)
    missing = [r for r in required if not (fig_dir / r).exists()]
    if missing:
        raise FileNotFoundError(f"not a complete bundle, missing: {missing}")
    head, body = read_log(fig_dir)
    now = datetime.now().isoformat(timespec="seconds")
    head.update(state="finalized", finalized=now, approved_by=approved_by)
    head["history"] = [f"{now[:10]}: finalized, approved by {approved_by}"] + list(
        head.get("history") or [])
    (fig_dir / LOG).write_text("---\n" + yaml.safe_dump(head, sort_keys=False, allow_unicode=True)
                               + "---\n" + body, encoding="utf-8")
    for p in [fig_dir, *fig_dir.rglob("*")]:
        if p.is_file():
            os.chmod(p, p.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
