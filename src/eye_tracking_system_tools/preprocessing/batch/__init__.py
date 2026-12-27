"""Headless batch steps for PETS blocks, run on the compute server (or the Mac for ROI picking).

One command line for all of them::

    python -m eye_tracking_system_tools.preprocessing.batch <step> [options]
    python -m eye_tracking_system_tools.preprocessing.batch --help      # the list of steps

Every step only adds files: an existing output is left as it is, and anything a step replaces
is copied aside first. Each file is also runnable by path (``python <file>.py``), which is how
the Kilosort steps are run in an environment that has Kilosort but not the rest of PETS.
See docs/preprocessing_batch.md for the order of the steps and what each writes.
"""
