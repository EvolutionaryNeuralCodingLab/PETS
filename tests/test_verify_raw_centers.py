"""Verify tab: blocks whose ellipse tables have no jitter-corrected centers.

Ported from f5d1d75 (Sep 2026, published code). When ``le_df`` / ``re_df`` have
``center_x`` / ``center_y`` but no corrected columns, the Verify tab offers to use
the raw centers. Before it rewrites any file, the old files are copied into
``analysis/_superseded_<time>_raw_centers/``.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from eye_tracking_system_tools.preprocessing.data_verification_utils import (
    corrected_centers_usable,
    promote_raw_centers_to_corrected,
    raw_centers_usable,
)


def test_center_helpers() -> None:
    df = pd.DataFrame({"center_x": [1.0, np.nan], "center_y": [2.0, 3.0]})
    assert raw_centers_usable(df)
    assert not corrected_centers_usable(df)
    assert not raw_centers_usable(None)

    out = promote_raw_centers_to_corrected(df)
    assert corrected_centers_usable(out)
    assert out["center_x_corrected"].iloc[0] == 1.0
    assert "center_x_corrected" not in df.columns  # input untouched

    with pytest.raises(ValueError):
        promote_raw_centers_to_corrected(pd.DataFrame({"center_x": [np.nan], "center_y": [np.nan]}))


def test_move_aside_copies_every_rewritten_file(tmp_path: Path) -> None:
    from eye_tracking_system_tools.annotation.preprocessing_gui.tabs.verify_tab import VerifyTab

    for name in ("le_df.csv", "re_df.csv", "left_eye_data.csv"):
        (tmp_path / name).write_text(name)
    backup = VerifyTab._move_aside_before_promote(tmp_path)
    assert backup.parent == tmp_path and backup.name.startswith("_superseded_")
    assert sorted(p.name for p in backup.iterdir()) == ["le_df.csv", "left_eye_data.csv", "re_df.csv"]
    assert (tmp_path / "le_df.csv").read_text() == "le_df.csv"  # originals still in place


def test_verify_tab_promotes_raw_centers_on_sample_block(
    sample_block_path: Path, sample_block_ids, qapp_session, tmp_path: Path, monkeypatch
) -> None:
    from PyQt6 import QtWidgets

    from eye_tracking_system_tools.annotation.preprocessing_gui.config_io import (
        ensure_config_template,
        load_config,
    )
    from eye_tracking_system_tools.annotation.preprocessing_gui.models import BlockHandle, GuiState
    from eye_tracking_system_tools.annotation.preprocessing_gui.tabs.verify_tab import VerifyTab
    from eye_tracking_system_tools.preprocessing.block_sync_core import load_eye_tracking_df_csv

    analysis = sample_block_path / "analysis"
    if not (analysis / "le_df.csv").is_file() or not (analysis / "re_df.csv").is_file():
        pytest.skip("Sample block has no le_df.csv / re_df.csv.")

    # Work on a copy of the block whose ellipse tables lack the corrected columns.
    block_dir = tmp_path / "data" / sample_block_ids["animal_call"] / sample_block_ids["experiment_date"] / sample_block_path.name
    block_dir.mkdir(parents=True)
    for child in sample_block_path.iterdir():
        dst = block_dir / child.name
        if child.name == "analysis":
            shutil.copytree(child, dst)
        else:
            dst.symlink_to(child, target_is_directory=child.is_dir())
    for name in ("le_df.csv", "re_df.csv"):
        df = load_eye_tracking_df_csv(block_dir / "analysis" / name)
        df.drop(columns=["center_x_corrected", "center_y_corrected"], errors="ignore").to_csv(
            block_dir / "analysis" / name
        )
    before = (block_dir / "analysis" / "le_df.csv").read_bytes()

    # Click "Use raw centers as corrected" in the dialog.
    monkeypatch.setattr(QtWidgets.QMessageBox, "exec", lambda self: 0)
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "clickedButton",
        lambda self: next(b for b in self.buttons() if b.text() == "Use raw centers as corrected"),
    )

    ensure_config_template(tmp_path)
    tab = VerifyTab(GuiState(output_folder=tmp_path), load_config(None, tmp_path))
    block = BlockHandle(
        **sample_block_ids,
        block_path=block_dir,
        path_to_animal_folder=block_dir.parents[2],
    )
    tab.set_block(block)
    tab._load_verifiers(block)

    le_after = load_eye_tracking_df_csv(block_dir / "analysis" / "le_df.csv")
    assert corrected_centers_usable(le_after)
    np.testing.assert_allclose(
        le_after["center_x_corrected"].to_numpy(), le_after["center_x"].to_numpy(), equal_nan=True
    )
    backups = list((block_dir / "analysis").glob("_superseded_*_raw_centers"))
    assert len(backups) == 1
    assert (backups[0] / "le_df.csv").read_bytes() == before
    assert tab._left_verifier is not None and tab._right_verifier is not None
