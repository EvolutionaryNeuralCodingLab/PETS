"""Suggestions and what was decided about them, in their own file beside the annotations.

Only accepted ones become events, so the analysis never reads a suggestion by mistake.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from eye_tracking_system_tools.annotation.block_annotator.detect import Suggestion
from eye_tracking_system_tools.annotation.shared.persistence import (
    KeptFile,
    annotation_path,
    write_json,
)

SUGGESTIONS_VERSION = 1


class SuggestionStore(KeptFile):
    @property
    def path(self) -> Path:
        # Not named *_annotations.json: Event Explorer reads only those.
        stem = annotation_path(self.output_folder, self.session).stem.removesuffix("_annotations")
        return self.output_folder / f"{stem}_suggestions.json"

    def load(self) -> list[Suggestion]:
        """Those the user rejected, or moved but did not decide on yet."""
        if not self.path.exists():
            return []
        data = json.loads(self.path.read_text(encoding="utf-8"))
        return [Suggestion.from_dict(d) for d in data.get("kept", [])]

    def _write(self, content: dict) -> None:
        self.output_folder.mkdir(parents=True, exist_ok=True)
        session = self.session
        write_json(self.path, {
            "schema_version": SUGGESTIONS_VERSION,
            "animal_call": session.animal_call,
            "experiment_date": session.experiment_date,
            "block_num": session.block_num,
            "block_path": str(session.block_path),
            "modified_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            **content,
        })
