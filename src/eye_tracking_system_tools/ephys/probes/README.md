# Probe files

Kilosort `.prb` files (one channel group). **Index k in a probe file is CH(k+1)**, the (k+1)-th
column of the binary made by `ephys.oe_binary` (CH1..CH32 in Open Ephys order). The adapter wiring
(connector -> Intan channel) is already inside the geometry: the depth order of the sites is not
the channel order.

| File | Probe | Geometry | Used for |
|---|---|---|---|
| `Flex_Linear_new.prb` | flexible linear, 32 sites | one column (x = 0), 25 um apart, y 0-775 um | PV_210 |
| `Flex_16X2_Nitzan.prb` | flexible 16x2 | two staggered columns, x 9-205 um, y 55-670 um | PV_106, PV_208, PV_126 (the old KilosortForloop.py) |

Source: `frm illustratorPC/kilosortLoop/` on the lab drive (copied 2026-12-06, identical by md5).
Use `ephys.probes.probe_path("Flex_Linear_new.prb")` to get the installed path.
