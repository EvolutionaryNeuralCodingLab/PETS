# development/

Work in progress, and the record of how finished work was built. This folder lives **only on working branches**; main never has it, and nothing on main points into it (see the plan in the lab's Data analysis channel, and `docs/branches.md` once it exists).

One folder per piece of work. Each has a `README.md`: what it is, its branch, its status, and what has graduated from it to `src/`.

| Folder | Piece of work | Status |
|---|---|---|
| `conicoid/` | Conicoid (Swirski) as the main gaze route, with Kerr as the check | **In progress** |
| `left_eye_haze/` | Left eye on hazy videos: DLC retrain and reprocessing | **In progress** |
| `saccade_count_check/` | Why the saccade detector counts so many events | **In progress** |
| `ephys_analysis/` | Ephys analysis: talk figures, server batch scripts, arena brightness | Record |
| `paper_revisions/` | Analyses for the published paper's revisions | Record |
| `notebooks/` | The notebook front ends used before the GUIs | Record |
| `build_records/` | Plans, prompts, scratch work and old pipelines from building PETS | Record |

**In progress**: work continues here, on its working branch. **Record**: kept so it can be gone back to; nothing new is added.

When a piece is finished and tested, its code goes into `src/` (a new subfolder or an existing module), by a short `graduate/<module>` branch cut from main. Its folder here stays as the record of how it was built.

`LAYOUT_BEFORE_2026-12-16.md` maps where every file was before this folder was arranged this way.

Large files stay out of git (see `.gitignore`): `conicoid/Lizard_MRI/`, the Blender `.blend` files and `conicoid/eye_simulation/cache/`.
