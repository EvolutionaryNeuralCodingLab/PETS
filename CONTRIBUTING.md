# Contributing to PETS

PETS is developed in the Evolutionary Neural Coding Lab. Lab members are welcome to add to it: open a working branch, and ask for your finished work to come into main by a pull request. Nimrod reviews and merges.

## 1. Get PETS

```bash
git clone https://github.com/EvolutionaryNeuralCodingLab/PETS.git
cd PETS
```

Set up the environment as in `README.md` and `SETUP_INSTRUCTIONS.md`. Check that the tests pass before you change anything:

```bash
python -m pytest tests
```

## 2. Open a working branch

Start from the latest main, and name the branch after what you are making:

```bash
git switch main && git pull
git switch -c <what-you-are-making>
```

- Code that is meant to last goes where it will live: `src/eye_tracking_system_tools/<module>/`, with tests in `tests/`.
- Everything else (notebooks, trials, notes, figures you are trying out) goes in `development/<what-you-are-making>/`, with a short `README.md` saying what it is. That folder stays on your branch and never reaches main.
- Commit often, and push your branch so it is backed up: `git push -u origin <what-you-are-making>`.
- Data never goes in git. Results live with the data, in each block's folder.

To pick up what has changed on main since you started: `git merge origin/main`.

## 3. Bring finished work to main

When something works and has tests, ask Nimrod for a graduation pull request, or make it yourself:

```bash
python scripts/graduate.py <name> --from <what-you-are-making> src/eye_tracking_system_tools/<module> tests/test_<module>.py
```

This makes a branch `graduate/<name>` from main with only those paths. Remove anything that still points into `development/`, run the check and the tests, then push and open a pull request into main:

```bash
python scripts/check_main_has_no_development.py
python -m pytest tests
git commit -m "Graduate <name>"
git push -u origin graduate/<name>
```

The pull request runs the same check on GitHub. `docs/branches.md` explains the whole way of working.

## Questions

Ask Nimrod, or open an issue on GitHub.
