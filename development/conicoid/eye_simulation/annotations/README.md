# Pogona eye landmark annotation

Open `pogona_eye_annotations.blend` in Blender. Scene units are millimetres.

## What to adjust (per eye)

Movable objects (select and grab / scale):

| Object | Meaning |
|--------|---------|
| `{side}_lens_centre` | Centre of the lens (pivot c; also defines the optical axis) |
| `{side}_fovea_pit` | Foveal pit on the retina (optical axis = fovea → lens) |
| `{side}_eye_centre` | Pivot (a): centre of the eye |
| `{side}_pupil_disc` | Flat pupil: move to set the plane/centre, scale in XY for radius |

Read-only (locked):

| Object | Meaning |
|--------|---------|
| `{side}_sclera_sphere` | Wire sphere fitted to the outer sclera (pivot b centre is its origin) |
| `{side}_sclera_sphere_centre` | Pivot (b) |
| `{side}_optical_axis` | Line from fovea to lens (visual aid; recomputed by the reader) |
| `{side}_mesh` | Decimated MRI surface |

## How to return the annotation

1. Move the empties / disc until they sit where you want them.
2. File → Save (overwrite this .blend, or Save As next to it).
3. Tell the agent the path. It will run `read_annotations.py` to write
   `eye_geometry_left.json` and `eye_geometry_right.json`.

The optical axis used by the simulation is the line from `fovea_pit` to
`lens_centre`. The pupil disc should stay roughly perpendicular to that axis.
