"""
GUI for saccade-aligned LFP average plots.

Launch:
    python pipelines/saccade_lfp_average/saccade_lfp_gui.py
    python pipelines/saccade_lfp_average/saccade_lfp_gui.py \\
        --experiment-path /Volumes/Data/Nimrod/experiments --animal PV_210 --blocks 013 [--run]

By default saccades come from the preprocessing GUI's table
(``analysis/saccades/saccade_events.csv``); velocity / legacy detection remain available.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import queue
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import matplotlib

matplotlib.use("TkAgg")

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from saccade_lfp_core import (  # noqa: E402
    SACCADE_TABLE_RELPATH,
    TRACE_GROUPS,
    EyeKey,
    PipelineResult,
    PlotConfig,
    build_figure,
    discover_block_numbers,
    export_display_figures,
    group_counts,
    normalize_block_numbers,
    parse_electrodes,
    recompute_averages,
    resolve_export_paths,
    run_pipeline,
)

SOURCES = {
    "Preprocessing table": "table",
    "Velocity detection": "velocity",
    "Legacy detection": "legacy",
}
PREVIEW_DPI = 90
IS_MAC = sys.platform == "darwin"


class GuiLoadLog:
    def __init__(self, text: tk.Text, root: tk.Misc) -> None:
        self._text = text
        self._root = root
        self._queue: queue.Queue[tuple[str, str]] = queue.Queue()

    def poll(self) -> None:
        while True:
            try:
                level, msg = self._queue.get_nowait()
            except queue.Empty:
                break
            self._text.insert(tk.END, (f"{level}: " if level != "INFO" else "") + f"{msg}\n")
            self._text.see(tk.END)
        self._root.after(100, self.poll)

    def info(self, msg: str) -> None:
        self._queue.put(("INFO", msg))

    def warn(self, msg: str) -> None:
        self._queue.put(("WARN", msg))


def _scrollable(parent: tk.Misc, *, horizontal: bool = False) -> tuple[tk.Canvas, ttk.Frame]:
    """A canvas with scrollbars and an inner frame; mouse wheel scrolls it while hovered."""
    canvas = tk.Canvas(parent, highlightthickness=0)
    inner = ttk.Frame(canvas)
    window = canvas.create_window((0, 0), window=inner, anchor=tk.NW)
    inner.bind("<Configure>", lambda _e: canvas.configure(scrollregion=canvas.bbox("all")))
    vbar = ttk.Scrollbar(parent, orient=tk.VERTICAL, command=canvas.yview)
    canvas.configure(yscrollcommand=vbar.set)
    if horizontal:
        hbar = ttk.Scrollbar(parent, orient=tk.HORIZONTAL, command=canvas.xview)
        canvas.configure(xscrollcommand=hbar.set)
        hbar.pack(side=tk.BOTTOM, fill=tk.X)
    else:
        canvas.bind("<Configure>", lambda e: canvas.itemconfigure(window, width=e.width))
    vbar.pack(side=tk.RIGHT, fill=tk.Y)
    canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

    def wheel(event) -> None:
        step = -event.delta if IS_MAC else int(-event.delta / 120)
        canvas.yview_scroll(step, "units")

    canvas.bind("<Enter>", lambda _e: canvas.bind_all("<MouseWheel>", wheel))
    canvas.bind("<Leave>", lambda _e: canvas.unbind_all("<MouseWheel>"))
    return canvas, inner


class SaccadeLfpApp(tk.Tk):
    def __init__(self, args: argparse.Namespace | None = None) -> None:
        super().__init__()
        self.title("Saccade-aligned LFP")
        self.geometry("1500x950")
        self.minsize(1100, 700)

        self._experiment_path = tk.StringVar(value=str(getattr(args, "experiment_path", "") or ""))
        self._animal = tk.StringVar(value=getattr(args, "animal", "") or "")
        self._source = tk.StringVar(value="Preprocessing table")
        self._query = tk.StringVar()
        self._channels = tk.StringVar(value=getattr(args, "channels", None) or "all")
        self._half_window = tk.DoubleVar(value=500.0)
        self._lfp_rate = tk.DoubleVar(value=1000.0)
        self._use_baseline = tk.BooleanVar(value=True)
        self._base_from = tk.DoubleVar(value=-300.0)
        self._base_to = tk.DoubleVar(value=-100.0)
        self._noise_k = tk.DoubleVar(value=0.0)
        self._min_conj = tk.DoubleVar(value=1.0)

        # detection (velocity / legacy only)
        self._saccade_threshold = tk.DoubleVar(value=2.0)
        self._min_saccade_frames = tk.IntVar(value=1)
        self._eye_data_source = tk.StringVar(value="auto")
        self._legacy_speed_threshold = tk.DoubleVar(value=2.0)
        self._legacy_magnitude_calib = tk.DoubleVar(value=1.0)
        self._sync_diff_ms = tk.DoubleVar(value=680.0)

        # figure
        self._n_cols = tk.IntVar(value=0)
        self._share_y = tk.BooleanVar(value=False)
        self._panel_w = tk.DoubleVar(value=2.4)
        self._panel_h = tk.DoubleVar(value=1.8)
        self._label_fs = tk.DoubleVar(value=9.0)
        self._tick_fs = tk.DoubleVar(value=8.0)
        self._sem_alpha = tk.DoubleVar(value=0.15)
        self._dpi = tk.IntVar(value=300)
        self._batch_size = tk.IntVar(value=200)
        self._plot_label = tk.StringVar()
        self._style_open = tk.BooleanVar(value=False)

        default_on = {"Concurrent", "Conjugate", "Disconjugate", "L", "R"}
        self._show: dict[EyeKey, tk.BooleanVar] = {
            k: tk.BooleanVar(value=k in default_on) for k, _, _ in TRACE_GROUPS
        }
        self._trace_checks: dict[EyeKey, ttk.Checkbutton] = {}

        self._block_vars: dict[str, tk.BooleanVar] = {}
        self._preselect = {f"{int(b):03d}" for b in (getattr(args, "blocks", None) or [])}
        self._result: PipelineResult | None = None
        self._current_fig: Figure | None = None
        self._busy = False
        self._canvas: FigureCanvasTkAgg | None = None
        self._toolbar: NavigationToolbar2Tk | None = None

        self._build_ui()
        self._on_source_change()
        if self._experiment_path.get():
            self._refresh_animals()
        if getattr(args, "run", False):
            self.after(300, self._run)

    # ------------------------------------------------------------------ layout
    def _build_ui(self) -> None:
        paned = ttk.Panedwindow(self, orient=tk.HORIZONTAL)
        paned.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)

        left_outer = ttk.Frame(paned, width=430)
        paned.add(left_outer, weight=0)
        _, left = _scrollable(left_outer)

        right = ttk.Frame(paned)
        paned.add(right, weight=1)

        # --- Data
        data = ttk.LabelFrame(left, text="1  Data", padding=6)
        data.pack(fill=tk.X, pady=4, padx=(0, 6))
        data.columnconfigure(1, weight=1)
        ttk.Label(data, text="Experiment folder").grid(row=0, column=0, sticky=tk.W)
        exp_entry = ttk.Entry(data, textvariable=self._experiment_path)
        exp_entry.grid(row=0, column=1, sticky=tk.EW, padx=4)
        exp_entry.bind("<Return>", lambda _e: self._refresh_animals())
        ttk.Button(data, text="Browse", width=7, command=self._browse_experiment).grid(row=0, column=2)
        ttk.Label(data, text="Animal").grid(row=1, column=0, sticky=tk.W, pady=(4, 0))
        self._animal_box = ttk.Combobox(data, textvariable=self._animal, width=14)
        self._animal_box.grid(row=1, column=1, sticky=tk.W, padx=4, pady=(4, 0))
        self._animal_box.bind("<<ComboboxSelected>>", lambda _e: self._scan_blocks())
        self._animal_box.bind("<Return>", lambda _e: self._scan_blocks())

        blocks = ttk.Frame(data)
        blocks.grid(row=2, column=0, columnspan=3, sticky=tk.NSEW, pady=(6, 0))
        btns = ttk.Frame(blocks)
        btns.pack(fill=tk.X)
        ttk.Label(btns, text="Blocks").pack(side=tk.LEFT)
        ttk.Button(btns, text="All with table", command=self._select_with_table).pack(side=tk.RIGHT)
        ttk.Button(btns, text="Clear", command=self._clear_blocks).pack(side=tk.RIGHT, padx=4)
        box = ttk.Frame(blocks, height=150)
        box.pack(fill=tk.X)
        box.pack_propagate(False)
        _, self._blocks_inner = _scrollable(box)

        # --- Saccades
        sac = ttk.LabelFrame(left, text="2  Saccades", padding=6)
        sac.pack(fill=tk.X, pady=4, padx=(0, 6))
        row = ttk.Frame(sac)
        row.pack(fill=tk.X)
        ttk.Label(row, text="Source").pack(side=tk.LEFT)
        src = ttk.Combobox(row, textvariable=self._source, values=list(SOURCES), state="readonly", width=20)
        src.pack(side=tk.LEFT, padx=4)
        src.bind("<<ComboboxSelected>>", lambda _e: self._on_source_change())

        self._table_opts = ttk.Frame(sac)
        self._spin(self._table_opts, "Min |Δφ| to call (dis)conjugate (°)", self._min_conj, 0, 30, 0.5)
        ttk.Label(
            self._table_opts,
            text="Conjugate: both eyes rotate the same way horizontally (same sign of Δφ; "
            "+φ is nasal for L, temporal for R). Pairs below the minimum stay in Concurrent only.",
            font=("", 9), foreground="#555", wraplength=380, justify=tk.LEFT,
        ).pack(anchor=tk.W, pady=(2, 0))

        self._detect_opts = ttk.Frame(sac)
        row = ttk.Frame(self._detect_opts)
        row.pack(fill=tk.X, pady=2)
        ttk.Label(row, text="Eye CSV", width=26).pack(side=tk.LEFT)
        ttk.Combobox(row, textvariable=self._eye_data_source, values=("auto", "eye_data_csv", "le_re_df"),
                     state="readonly", width=12).pack(side=tk.LEFT)
        self._velocity_rows = [
            self._spin(self._detect_opts, "Velocity threshold k×std", self._saccade_threshold, 0.1, 20, 0.1),
            self._spin(self._detect_opts, "Min saccade frames", self._min_saccade_frames, 1, 100, 1),
        ]
        self._legacy_rows = [
            self._spin(self._detect_opts, "Legacy speed threshold", self._legacy_speed_threshold, 0.1, 50, 0.1),
            self._spin(self._detect_opts, "Legacy magnitude calib", self._legacy_magnitude_calib, 0.01, 10, 0.01),
        ]
        self._spin(self._detect_opts, "Binocular pairing window (ms)", self._sync_diff_ms, 10, 5000, 10)

        ttk.Label(sac, text="Filter (pandas query, optional)").pack(anchor=tk.W, pady=(6, 0))
        ttk.Entry(sac, textvariable=self._query).pack(fill=tk.X)
        self._query_help = ttk.Label(sac, font=("", 9), foreground="#555", wraplength=380, justify=tk.LEFT)
        self._query_help.pack(anchor=tk.W, pady=(2, 0))

        # --- LFP
        lfp = ttk.LabelFrame(left, text="3  LFP", padding=6)
        lfp.pack(fill=tk.X, pady=4, padx=(0, 6))
        row = ttk.Frame(lfp)
        row.pack(fill=tk.X, pady=2)
        ttk.Label(row, text="Channels", width=26).pack(side=tk.LEFT)
        ttk.Entry(row, textvariable=self._channels, width=14).pack(side=tk.LEFT)
        ttk.Label(row, text="all, 1-8, 3,5", foreground="#555").pack(side=tk.LEFT, padx=4)
        self._spin(lfp, "± window (ms)", self._half_window, 50, 5000, 50)
        self._spin(lfp, "LFP rate (Hz, 0 = raw)", self._lfp_rate, 0, 20000, 250)
        ttk.Separator(lfp).pack(fill=tk.X, pady=4)
        row = ttk.Frame(lfp)
        row.pack(fill=tk.X, pady=2)
        ttk.Checkbutton(row, text="Baseline (ms)", variable=self._use_baseline, width=24).pack(side=tk.LEFT)
        ttk.Spinbox(row, textvariable=self._base_from, from_=-5000, to=5000, increment=50, width=6).pack(side=tk.LEFT)
        ttk.Label(row, text="to").pack(side=tk.LEFT, padx=3)
        ttk.Spinbox(row, textvariable=self._base_to, from_=-5000, to=5000, increment=50, width=6).pack(side=tk.LEFT)
        self._spin(lfp, "Noise filter k (0 = off)", self._noise_k, 0, 50, 0.5)
        row = ttk.Frame(lfp)
        row.pack(fill=tk.X, pady=(2, 0))
        self._apply_btn = ttk.Button(row, text="Apply baseline / noise", command=self._reaverage)
        self._apply_btn.pack(side=tk.LEFT)
        ttk.Label(row, text="no re-reading", foreground="#555").pack(side=tk.LEFT, padx=6)

        # --- Run
        run_row = ttk.Frame(left)
        run_row.pack(fill=tk.X, pady=6, padx=(0, 6))
        self._run_btn = ttk.Button(run_row, text="Run", command=self._run)
        self._run_btn.pack(side=tk.LEFT)
        self._progress = ttk.Progressbar(run_row, mode="determinate", length=200)
        self._progress.pack(side=tk.LEFT, padx=8, fill=tk.X, expand=True)

        # --- Traces
        tr = ttk.LabelFrame(left, text="4  Traces (redraw instantly)", padding=6)
        tr.pack(fill=tk.X, pady=4, padx=(0, 6))
        for key, label, desc in TRACE_GROUPS:
            cb = ttk.Checkbutton(tr, text=label, variable=self._show[key], command=self._redraw)
            cb.pack(anchor=tk.W)
            self._trace_checks[key] = cb
            ttk.Label(tr, text=desc, font=("", 9), foreground="#777").pack(anchor=tk.W, padx=(22, 0))

        # --- Figure & export
        fig = ttk.LabelFrame(left, text="5  Figure and export", padding=6)
        fig.pack(fill=tk.X, pady=4, padx=(0, 6))
        self._spin(fig, "Columns (0 = auto)", self._n_cols, 0, 16, 1, redraw=True)
        ttk.Checkbutton(fig, text="Same y axis on all panels", variable=self._share_y,
                        command=self._redraw).pack(anchor=tk.W, pady=2)
        ttk.Checkbutton(fig, text="More style options", variable=self._style_open,
                        command=self._toggle_style).pack(anchor=tk.W, pady=2)
        self._style = ttk.Frame(fig)
        for label, var, lo, hi, inc in (
            ("Panel width (in)", self._panel_w, 0.5, 20, 0.1),
            ("Panel height (in)", self._panel_h, 0.5, 20, 0.1),
            ("Axis label font", self._label_fs, 4, 24, 0.5),
            ("Tick font", self._tick_fs, 4, 24, 0.5),
            ("SEM alpha", self._sem_alpha, 0.0, 1.0, 0.05),
            ("Export DPI", self._dpi, 72, 600, 1),
            ("get_data batch size", self._batch_size, 1, 2000, 10),
        ):
            self._spin(self._style, label, var, lo, hi, inc, redraw=True)
        self._style_anchor = ttk.Frame(fig)
        self._style_anchor.pack(fill=tk.X)
        row = ttk.Frame(fig)
        row.pack(fill=tk.X, pady=(4, 2))
        ttk.Label(row, text="Plot label", width=12).pack(side=tk.LEFT)
        ttk.Entry(row, textvariable=self._plot_label).pack(side=tk.LEFT, fill=tk.X, expand=True)
        self._export_btn = ttk.Button(fig, text="Export PDF + events CSV", command=self._export)
        self._export_btn.pack(anchor=tk.W, pady=(4, 0))
        self._export_info = ttk.Label(fig, text="", font=("", 9), foreground="#555", wraplength=380,
                                      justify=tk.LEFT)
        self._export_info.pack(anchor=tk.W)

        # --- Log
        log_frame = ttk.LabelFrame(left, text="Log", padding=4)
        log_frame.pack(fill=tk.BOTH, pady=4, padx=(0, 6))
        self._log = tk.Text(log_frame, height=12, wrap=tk.WORD, font=("Menlo" if IS_MAC else "Consolas", 10))
        self._log.pack(fill=tk.BOTH, expand=True)
        self._gui_log = GuiLoadLog(self._log, self)
        self._gui_log.poll()

        # --- Plot area (scrolls; figure keeps its own size)
        self._toolbar_frame = ttk.Frame(right)
        self._toolbar_frame.pack(side=tk.BOTTOM, fill=tk.X)
        plot_outer = ttk.Frame(right)
        plot_outer.pack(fill=tk.BOTH, expand=True)
        self._plot_scroll, self._plot_inner = _scrollable(plot_outer, horizontal=True)
        self._placeholder = ttk.Label(
            self._plot_inner, text="Choose blocks, then Run.", foreground="#666", padding=40
        )
        self._placeholder.pack()

    def _spin(self, parent, label, var, from_, to, inc, *, redraw: bool = False) -> ttk.Frame:
        row = ttk.Frame(parent)
        row.pack(fill=tk.X, pady=2)
        ttk.Label(row, text=label, width=26).pack(side=tk.LEFT)
        sp = ttk.Spinbox(row, textvariable=var, from_=from_, to=to, increment=inc, width=8)
        sp.pack(side=tk.LEFT)
        if redraw:
            sp.configure(command=self._redraw)
            sp.bind("<Return>", lambda _e: self._redraw())
        return row

    def _toggle_style(self) -> None:
        if self._style_open.get():
            self._style.pack(fill=tk.X, after=self._style_anchor)
        else:
            self._style.pack_forget()

    def _on_source_change(self) -> None:
        mode = SOURCES[self._source.get()]
        self._table_opts.pack_forget()
        self._detect_opts.pack_forget()
        if mode == "table":
            self._table_opts.pack(fill=tk.X, pady=(4, 0))
            cols = ("eye, peak_velocity, magnitude (°), delta_phi, delta_theta, length, "
                    "conjugacy, behavior, accel, head_movement")
        else:
            self._detect_opts.pack(fill=tk.X, pady=(4, 0))
            for r in self._velocity_rows:
                r.pack_forget() if mode == "legacy" else r.pack(fill=tk.X, pady=2)
            for r in self._legacy_rows:
                r.pack(fill=tk.X, pady=2) if mode == "legacy" else r.pack_forget()
            cols = "eye, peak_velocity, accel, behavior, sync_status, magnitude, angle"
        self._query_help.configure(text=f"Columns: {cols}.  e.g. magnitude > 3 and behavior == 'quiet'")
        for key in ("Conjugate", "Disconjugate"):
            self._trace_checks[key].configure(state=tk.NORMAL if mode == "table" else tk.DISABLED)

    # ------------------------------------------------------------------ data
    def _browse_experiment(self) -> None:
        path = filedialog.askdirectory(title="Experiment folder (parent of animal folders)")
        if path:
            self._experiment_path.set(path)
            self._refresh_animals()

    def _refresh_animals(self) -> None:
        exp = Path(self._experiment_path.get().strip())
        if not exp.is_dir():
            return
        animals = sorted(p.name for p in exp.iterdir() if p.is_dir() and not p.name.startswith((".", "_")))
        self._animal_box.configure(values=animals)
        if self._animal.get() in animals:
            self._scan_blocks()

    def _block_dirs(self) -> dict[str, Path]:
        root = Path(self._experiment_path.get().strip()) / self._animal.get().strip()
        out: dict[str, Path] = {}
        for b in discover_block_numbers(root.parent, root.name):
            for date in root.iterdir():
                p = date / f"block_{b}"
                if p.is_dir():
                    out[b] = p
        return out

    def _scan_blocks(self) -> None:
        for w in self._blocks_inner.winfo_children():
            w.destroy()
        self._block_vars.clear()
        self._has_table: dict[str, bool] = {}
        dirs = self._block_dirs()
        if not dirs:
            self._gui_log.warn("No blocks found.")
            return
        for b, path in sorted(dirs.items()):
            table = path / SACCADE_TABLE_RELPATH
            sync = path / "analysis" / "final_sync_df.csv"
            if table.is_file():
                note = "table"
                if sync.is_file() and sync.stat().st_mtime > table.stat().st_mtime:
                    note = "table older than sync"
            else:
                note = "no saccade table"
            self._has_table[b] = table.is_file()
            var = tk.BooleanVar(value=b in self._preselect)
            self._block_vars[b] = var
            row = ttk.Frame(self._blocks_inner)
            row.pack(fill=tk.X)
            ttk.Checkbutton(row, text=f"block_{b}  {path.parent.name}", variable=var).pack(side=tk.LEFT)
            color = {"table": "#2a7", "table older than sync": "#c70"}.get(note, "#999")
            ttk.Label(row, text=note, foreground=color).pack(side=tk.LEFT, padx=6)
        self._preselect = set()

    def _selected_blocks(self) -> list[int]:
        return normalize_block_numbers([b for b, v in self._block_vars.items() if v.get()])

    def _select_with_table(self) -> None:
        for b, v in self._block_vars.items():
            v.set(self._has_table.get(b, False))

    def _clear_blocks(self) -> None:
        for v in self._block_vars.values():
            v.set(False)

    # ------------------------------------------------------------------ config
    def _visible(self) -> frozenset[EyeKey]:
        return frozenset(k for k, v in self._show.items() if v.get())

    def _baseline(self) -> tuple[float, float] | None:
        if not self._use_baseline.get():
            return None
        a, b = float(self._base_from.get()), float(self._base_to.get())
        if a >= b:
            raise ValueError("Baseline start must be before its end.")
        return (a, b)

    def _build_config(self) -> PlotConfig:
        exp = Path(self._experiment_path.get().strip())
        if not exp.is_dir():
            raise ValueError("Enter or browse to a valid experiment folder.")
        animal = self._animal.get().strip()
        if not animal:
            raise ValueError("Choose an animal.")
        blocks = self._selected_blocks()
        if not blocks:
            raise ValueError("Select at least one block.")
        ch_text = self._channels.get().strip()
        electrodes = [] if ch_text.lower() == "all" else parse_electrodes(ch_text)
        return PlotConfig(
            experiment_path=exp,
            animal=animal,
            blocks=blocks,
            electrodes=electrodes,
            query=self._query.get().strip() or None,
            half_window_ms=float(self._half_window.get()),
            saccade_threshold=float(self._saccade_threshold.get()),
            min_saccade_frames=int(self._min_saccade_frames.get()),
            batch_size=int(self._batch_size.get()),
            dpi=int(self._dpi.get()),
            figsize=(float(self._panel_w.get()), float(self._panel_h.get())),
            n_cols=int(self._n_cols.get()),
            share_y=bool(self._share_y.get()),
            label_fontsize=float(self._label_fs.get()),
            tick_fontsize=float(self._tick_fs.get()),
            sem_alpha=float(self._sem_alpha.get()),
            ep_noise_std_k=float(self._noise_k.get()),
            lfp_rate_hz=float(self._lfp_rate.get()),
            baseline_ms=self._baseline(),
            min_conj_deg=float(self._min_conj.get()),
            visible_eyes=self._visible(),
            plot_label=self._plot_label.get().strip() or None,
            analysis_folder=exp / "_saccade_lfp_analysis" / animal,
            detection_mode=SOURCES[self._source.get()],
            eye_data_source=self._eye_data_source.get().strip() or "auto",
            legacy_speed_threshold=float(self._legacy_speed_threshold.get()),
            legacy_magnitude_calib=float(self._legacy_magnitude_calib.get()),
            legacy_sync_diff_ms=float(self._sync_diff_ms.get()),
        )

    def _sync_style(self) -> None:
        c = self._result.config
        c.dpi = int(self._dpi.get())
        c.figsize = (float(self._panel_w.get()), float(self._panel_h.get()))
        c.n_cols = int(self._n_cols.get())
        c.share_y = bool(self._share_y.get())
        c.label_fontsize = float(self._label_fs.get())
        c.tick_fontsize = float(self._tick_fs.get())
        c.sem_alpha = float(self._sem_alpha.get())
        c.visible_eyes = self._visible()
        c.plot_label = self._plot_label.get().strip() or None

    # ------------------------------------------------------------------ plotting
    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        state = tk.DISABLED if busy else tk.NORMAL
        for b in (self._run_btn, self._export_btn, self._apply_btn):
            b.configure(state=state)

    def _show_figure(self, fig: Figure) -> None:
        if self._toolbar is not None:
            self._toolbar.destroy()
        for w in self._plot_inner.winfo_children():
            w.destroy()
        self._current_fig = fig
        self._canvas = FigureCanvasTkAgg(fig, master=self._plot_inner)
        widget = self._canvas.get_tk_widget()
        w_px, h_px = (int(x) for x in fig.get_size_inches() * fig.dpi)
        widget.configure(width=w_px, height=h_px)
        widget.pack(anchor=tk.NW)
        self._canvas.draw()
        self._toolbar = NavigationToolbar2Tk(self._canvas, self._toolbar_frame, pack_toolbar=False)
        self._toolbar.update()
        self._toolbar.pack(side=tk.LEFT, fill=tk.X)
        self._plot_scroll.yview_moveto(0)

    def _redraw(self) -> None:
        if self._result is None or self._busy:
            return
        try:
            self._sync_style()
            if not self._result.config.visible_eyes:
                return
            fig, _, _ = build_figure(self._result, dpi=PREVIEW_DPI)
            self._show_figure(fig)
        except Exception as exc:
            messagebox.showerror("Plot error", str(exc))

    def _reaverage(self) -> None:
        if self._result is None or self._busy:
            return
        try:
            self._result.config.ep_noise_std_k = float(self._noise_k.get())
            self._result.config.baseline_ms = self._baseline()
            recompute_averages(self._result, self._gui_log)
        except (ValueError, tk.TclError) as exc:
            messagebox.showwarning("Apply", str(exc))
            return
        self._redraw()
        self._gui_log.info("Re-averaged cached trials.")

    def _update_trace_counts(self) -> None:
        counts = group_counts(self._result.events_filtered)
        for key, label, _ in TRACE_GROUPS:
            self._trace_checks[key].configure(text=f"{label}  (n={counts.get(key, 0)})")

    def _run(self) -> None:
        if self._busy:
            return
        try:
            config = self._build_config()
        except (ValueError, tk.TclError) as exc:
            messagebox.showerror("Error", str(exc))
            return

        log = self._gui_log
        app = self

        class ProgressLog:
            def info(self, msg: str) -> None:
                log.info(msg)
                if msg.startswith("LFP channel ") and "/" in msg:
                    done, total = msg.split("(")[1].split(",")[0].split("/")
                    app.after(0, lambda: app._progress.configure(maximum=int(total), value=int(done)))

            def warn(self, msg: str) -> None:
                log.warn(msg)

        def work() -> None:
            captured = io.StringIO()
            err: str | None = None
            result: PipelineResult | None = None
            try:
                with contextlib.redirect_stdout(captured), contextlib.redirect_stderr(captured):
                    result = run_pipeline(config, ProgressLog())
            except Exception as exc:
                err = str(exc)

            def finish() -> None:
                self._set_busy(False)
                if err is not None:
                    self._gui_log.warn(err)
                    messagebox.showerror("Error", err)
                    return
                self._result = result
                self._update_trace_counts()
                self._redraw()
                self._gui_log.info("Done.")

            self.after(0, finish)

        self._log.delete("1.0", tk.END)
        self._progress.configure(value=0)
        self._set_busy(True)
        threading.Thread(target=work, daemon=True).start()

    def _export(self) -> None:
        if self._busy or self._result is None:
            if self._result is None:
                messagebox.showinfo("Export", "Run first.")
            return
        try:
            self._sync_style()
            c = self._result.config
            paths = resolve_export_paths(
                c.analysis_folder, c.animal, self._result.block_labels, plot_label=c.plot_label
            )
            fig, handles, labels = build_figure(self._result)
            export_display_figures(fig, paths.main_path, paths.legend_path, handles, labels)
            events_path = paths.main_path.with_name(paths.main_path.stem + "_events.csv")
            self._result.events_filtered.to_csv(events_path, index=False)
        except Exception as exc:
            messagebox.showerror("Export error", str(exc))
            return
        if paths.collision_warning:
            self._gui_log.warn(paths.collision_warning)
        self._export_info.configure(text=f"Saved {paths.main_path.name} (+ legend, events) in {paths.output_dir}")
        self._gui_log.info(f"Exported {paths.main_path}")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Saccade-aligned LFP GUI")
    ap.add_argument("--experiment-path", default=None)
    ap.add_argument("--animal", default=None)
    ap.add_argument("--blocks", nargs="*", default=None)
    ap.add_argument("--channels", default=None, help="e.g. all, 1-8")
    ap.add_argument("--run", action="store_true", help="Run immediately with the given blocks.")
    return ap.parse_args()


def main() -> None:
    app = SaccadeLfpApp(parse_args())
    app.mainloop()


if __name__ == "__main__":
    main()
