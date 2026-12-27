"""Per-block annotation JSON save/load."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from eye_tracking_system_tools.annotation.shared.models import (
    AnnotatorConfig,
    AnnotationEvent,
    BlockSession,
)


SCHEMA_VERSION = 1


def write_json(path: Path, payload: dict) -> None:
    """Written beside the file and then swapped in, so a crash never leaves half a file."""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def annotation_filename(session: BlockSession) -> str:
    date_part = f"{session.experiment_date}_" if session.experiment_date else ""
    return (
        f"{session.animal_call}_{date_part}block_{session.block_num}_annotations.json"
    )


def annotation_path(output_folder: Path, session: BlockSession) -> Path:
    return Path(output_folder) / annotation_filename(session)


def save_annotations(
    output_folder: Path,
    session: BlockSession,
    events: list[AnnotationEvent],
    *,
    created_at: str | None = None,
) -> Path:
    path = annotation_path(output_folder, session)
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    if created_at is None and path.exists():
        try:
            created_at = json.loads(path.read_text(encoding="utf-8")).get("created_at")
        except (ValueError, AttributeError):
            pass  # unreadable file: AnnotationStore keeps a copy of it before this write
    created_at = created_at or now

    payload = {
        "schema_version": SCHEMA_VERSION,
        "animal_call": session.animal_call,
        "experiment_date": session.experiment_date,
        "block_num": session.block_num,
        "block_path": str(session.block_path),
        "created_at": created_at,
        "modified_at": now,
        "sync_source": session.sync_source,
        "sample_rate_hz": session.sample_rate_hz,
        "ms_axis_range": [session.ms_min, session.ms_max],
        "config_snapshot": {"event_types": list(session.config.event_types)},
        "events": [e.to_dict() for e in events],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, payload)
    return path


def load_annotations(output_folder: Path, session: BlockSession) -> list[AnnotationEvent]:
    """Load events from JSON; returns empty list if file missing."""
    path = annotation_path(output_folder, session)
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return [AnnotationEvent.from_dict(e) for e in data.get("events", [])]


class KeptFile:
    """One block's file in one output folder. Never overwrites work it has not kept.

    A file that was there before this session, or that something else changed since the last
    load or save, is first copied to ``_superseded_<time>_annotator/`` in the output folder.
    """

    def __init__(self, output_folder: Path, session: BlockSession):
        self.output_folder = Path(output_folder)
        self.session = session
        self.last_backup: Path | None = None
        self._written: str | None = None  # digest of what this session last wrote

    @property
    def path(self) -> Path:
        raise NotImplementedError

    def _write(self, content) -> None:
        raise NotImplementedError

    def save(self, content) -> Path:
        if self.path.exists():
            current = self.path.read_bytes()
            if hashlib.sha256(current).hexdigest() != self._written:
                self.last_backup = self._keep_copy(current)
        self._write(content)
        self._written = hashlib.sha256(self.path.read_bytes()).hexdigest()
        return self.path

    def _keep_copy(self, content: bytes) -> Path:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        folder = self.output_folder / f"_superseded_{stamp}_annotator"
        folder.mkdir()
        # Not named *_annotations.json, so Event Explorer does not read it as a second set.
        copy = folder / f"{self.path.stem}_before_{stamp}.json"
        copy.write_bytes(content)
        return copy


class AnnotationStore(KeptFile):
    """The block's annotated events."""

    @property
    def path(self) -> Path:
        return annotation_path(self.output_folder, self.session)

    def load(self) -> list[AnnotationEvent]:
        return load_annotations(self.output_folder, self.session)

    def _write(self, content: list[AnnotationEvent]) -> None:
        save_annotations(self.output_folder, self.session, content)
