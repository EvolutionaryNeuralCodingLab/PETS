"""Per-stage tabs for the Preprocessing GUI.

Each tab subclasses :class:`BaseTab` and declares:

* ``tab_id`` (stable string used by the status bus)
* ``tab_label`` (display name)
* ``status_signature(block)`` (list of files whose existence implies done)

Explore (Data Exploration) is a post-sync inspection tab.
Calibration writes ``LR_pix_size.csv``.
Saccades (after Kerr) covers velocity thresholding, detection, and finalize
to ``analysis/saccades/``.

Imports are lazy, so importing one tab module does not pull in the rest of
the GUI.

Experimental tabs: a working branch may add ``tabs/experimental.py`` with an
``EXPERIMENTAL_TABS`` tuple. Each entry is a dict with ``name`` (class name),
``module`` (relative module, e.g. ``".my_tab"``), ``after`` (the tab_id it
follows) and ``upstream`` (tab_ids it depends on). When that file is absent,
as on main, the GUI shows the stable tabs only.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS = {
    "BaseTab": ".base",
    "SyncTab": ".sync_tab",
    "VerifyTab": ".verify_tab",
    "KerrTab": ".kerr_tab",
    "CalibrationTab": ".calibration_tab",
    "SaccadesTab": ".saccades_tab",
    "BehaviorTab": ".behavior_tab",
    "SyncFreeTab": ".syncfree_tab",
    "ExploreTab": ".explore_tab",
}

# Stable tabs, in the order the window shows them.
_STABLE_ORDER = (
    "SyncTab",
    "VerifyTab",
    "KerrTab",
    "CalibrationTab",
    "ExploreTab",
    "SaccadesTab",
    "BehaviorTab",
    "SyncFreeTab",
)

__all__ = [*_EXPORTS, "experimental_tab_specs", "tab_classes"]


def experimental_tab_specs() -> tuple[dict, ...]:
    """Entries of ``tabs/experimental.py``, or ``()`` when it is absent."""
    try:
        mod = import_module(".experimental", __name__)
    except ModuleNotFoundError as exc:
        if exc.name == f"{__name__}.experimental":
            return ()
        raise
    return tuple(getattr(mod, "EXPERIMENTAL_TABS", ()))


def tab_classes() -> tuple[type, ...]:
    """Stable tabs, plus any experimental tabs inserted after their ``after`` tab."""
    classes = [__getattr__(name) for name in _STABLE_ORDER]
    for spec in experimental_tab_specs():
        cls = getattr(import_module(spec["module"], __name__), spec["name"])
        ids = [c.tab_id for c in classes]
        after = spec.get("after")
        pos = ids.index(after) + 1 if after in ids else len(classes)
        classes.insert(pos, cls)
    return tuple(classes)


def __getattr__(name: str) -> Any:
    modname = _EXPORTS.get(name)
    if modname is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(modname, __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS))
