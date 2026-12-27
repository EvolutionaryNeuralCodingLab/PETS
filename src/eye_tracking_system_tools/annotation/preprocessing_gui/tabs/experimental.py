"""Experimental tabs on this working branch. Never graduated to main.

See ``tabs/__init__.py``: the GUI adds these after the stable tabs they name.
"""

EXPERIMENTAL_TABS = (
    {
        "name": "RefineTab",
        "module": ".refine_tab",
        "after": "verify",
        "upstream": ("sync", "verify"),
    },
    {
        "name": "ConicoidTab",
        "module": ".conicoid_tab",
        "after": "refine",
        "upstream": ("sync", "verify"),
    },
)
