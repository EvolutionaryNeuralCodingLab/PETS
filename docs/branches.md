# Branches: how PETS is developed

## The rule

- **main holds only finished, tested work:** `src/`, `tests/`, `docs/`, `configs/`, `examples/`, the environments and the top-level files.
- **Work in progress lives on a working branch**, in `development/<piece of work>/`. That folder is tracked in git, so anything can be gone back to. Each piece of work has its own folder with a short `README.md`: what it is, its status, and what has graduated from it.
- **main never has a `development/` folder, and nothing on main points into one:** no code, default path, test, comment or doc. The check `scripts/check_main_has_no_development.py` runs on every pull request into main and fails if either happens. It runs as a test on main too.

## Graduation: from a working branch to main

When a piece of work is finished and tested, its code goes into `src/`, as a new subfolder or into an existing module's folder, with its tests.

1. Cut a short branch from main that takes only the finished paths from the working branch:

   ```bash
   python scripts/graduate.py <name> --from <working-branch> src/eye_tracking_system_tools/<module> tests/test_<module>.py
   ```

   This makes `graduate/<name>` from the latest main and copies those paths from the working branch. It refuses anything under `development/`.
2. Remove anything that still points into `development/`: a default output folder becomes a parameter, a test input becomes a small file in `tests/data/`, and a comment names the `archive/` tag instead of the path. Run the check and the tests:

   ```bash
   python scripts/check_main_has_no_development.py
   python -m pytest tests
   ```

3. Commit, push, and open a pull request from `graduate/<name>` into main. Nimrod reviews and merges it.
4. **After it is merged, merge main back into the working branch** (`git switch <working-branch> && git merge origin/main`). This is clean, because main never touches `development/`.

Why not a pull request straight from the working branch? It would bring `development/` along with the finished code.

## Branch names

| Name | What it is |
|---|---|
| `main` | Finished, tested work |
| `<piece of work>` (e.g. `conicoid`, `left_eye_haze`) | A working branch, cut from main, carrying `development/<piece of work>/` |
| `graduate/<name>` | A short branch from main carrying one finished module; deleted after its pull request is merged |
| `archive/<name>` (tag) | A finished working branch, kept so its history and `development/` stay reachable; the branch itself is deleted |
| `PETS_V1.0.0_Zenodo`, tag `v1.0.0` | The published code, as archived on Zenodo. Not changed |
| `snapshot/2026-12-16/<branch>` (tags) | Every branch tip on the day this way of working began |

## Where things stand (December 2026)

Most work since May 2026 is on one line of branches whose tip is `ephys_analysis`. It is moved to main module by module, one graduation pull request at a time:

1. this rule and its check;
2. foundations: environments, package setup, utilities, the preprocessing core;
3. geometry: Kerr (the default), the core conicoid maths (experimental) and the physical eye simulation. Ellipse fine-tuning and running conicoid on recorded blocks stay in progress;
4. the GUIs: Block Annotator, Event Explorer, Preprocessing GUI;
5. analysis and figures;
6. ephys and batch processing.

Then the old stacked pull requests are closed, the old branches are tagged `archive/<name>` and deleted, and each piece still in progress (conicoid substantiation, the left-eye retrain, ephys analysis) gets its own working branch from main. This section is updated as that happens.
