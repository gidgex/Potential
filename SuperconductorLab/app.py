"""
app.py  --  Superconductor Crystal Lab  (GUI)
=============================================

A desktop tool that visualises, for ANY 1-D crystal you build:

  * the ball-and-stick lattice along a wire,
  * the electromagnetic potential V(x) formed by SUPERPOSING every ion's well,
  * its Fourier decomposition (the superposed reciprocal-space waves),
  * the electron band structure / density of states (Bloch waves),
  * a coherent electron wave packet flowing through the wire, and
  * a McMillan/BCS estimate of whether the material SUPERCONDUCTS,

with live controls so you can tune the potential -- element by element,
crystal by crystal, with electron flow / doping -- until the waves lock into a
single coherent superconducting state.

Pure-Python stack: tkinter + matplotlib + numpy (see physics.py).
"""

from __future__ import annotations
import math
import tkinter as tk
from tkinter import ttk, messagebox

import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

import physics
from physics import ELEMENTS, PRESETS, CrystalModel

# ---------------------------------------------------------------------------
# Theme
# ---------------------------------------------------------------------------
BG     = "#0e1117"   # window background
PANEL  = "#161b22"   # control panel / cards
FG     = "#e6edf3"   # main text
MUTE   = "#8b949e"   # secondary text
ACCENT = "#58a6ff"   # blue
GOOD   = "#3fb950"   # green  (superconductor)
WARN   = "#d29922"   # amber  (normal metal)
BAD    = "#f85149"   # red    (insulator)
GRID   = "#30363d"


def mpl_style(fig):
    fig.patch.set_facecolor(BG)


def style_ax(ax, title=None):
    ax.set_facecolor(PANEL)
    for s in ax.spines.values():
        s.set_color(GRID)
    ax.tick_params(colors=MUTE, labelsize=8)
    ax.xaxis.label.set_color(MUTE)
    ax.yaxis.label.set_color(MUTE)
    ax.grid(True, color=GRID, lw=0.5, alpha=0.6)
    if title:
        ax.set_title(title, color=FG, fontsize=10, pad=6)


# ---------------------------------------------------------------------------
# Scrollable frame helper (for the long control column)
# ---------------------------------------------------------------------------
class ScrollFrame(ttk.Frame):
    def __init__(self, parent, width=330, **kw):
        super().__init__(parent, **kw)
        self.canvas = tk.Canvas(self, bg=PANEL, highlightthickness=0,
                                width=width)
        vsb = ttk.Scrollbar(self, orient="vertical",
                            command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=vsb.set)
        vsb.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)
        self.inner = tk.Frame(self.canvas, bg=PANEL)
        self._win = self.canvas.create_window((0, 0), window=self.inner,
                                              anchor="nw")
        self.inner.bind("<Configure>", self._on_cfg)
        self.canvas.bind("<Configure>", self._on_canvas)
        self.canvas.bind_all("<MouseWheel>", self._on_wheel)

    def _on_cfg(self, _):
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def _on_canvas(self, e):
        self.canvas.itemconfig(self._win, width=e.width)

    def _on_wheel(self, e):
        self.canvas.yview_scroll(int(-e.delta / 120), "units")


# ---------------------------------------------------------------------------
# Main application
# ---------------------------------------------------------------------------
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Superconductor Crystal Lab  -  Quantum Field Superposition")
        self.geometry("1320x860")
        self.minsize(1100, 720)
        self.configure(bg=BG)

        self.model = CrystalModel()
        self.fluid = physics.FluidField()
        self.results = None
        self._recompute_job = None
        self._anim_job = None
        self._anim_t = 0.0
        self._animating = False
        self._fluid_job = None
        self._fluid_run = None            # None | "evolve" | "relax"
        self._prev_energy = None

        self._init_ttk_style()
        self._build_layout()
        self._load_preset("YBCO chain (Y-Ba-Cu-O)")  # opening example
        self.after(200, self.recompute)
        self.after(260, self.draw_fluid)

    # ------------------------------------------------------------------ #
    #  ttk styling                                                        #
    # ------------------------------------------------------------------ #
    def _init_ttk_style(self):
        s = ttk.Style(self)
        try:
            s.theme_use("clam")
        except tk.TclError:
            pass
        s.configure(".", background=PANEL, foreground=FG, fieldbackground=PANEL)
        s.configure("TFrame", background=PANEL)
        s.configure("TLabel", background=PANEL, foreground=FG)
        s.configure("Muted.TLabel", background=PANEL, foreground=MUTE,
                    font=("Segoe UI", 8))
        s.configure("Head.TLabel", background=PANEL, foreground=ACCENT,
                    font=("Segoe UI", 10, "bold"))
        s.configure("TButton", background="#21262d", foreground=FG,
                    borderwidth=0, focuscolor=PANEL, padding=6)
        s.map("TButton", background=[("active", "#30363d")])
        s.configure("Accent.TButton", background=ACCENT, foreground="#00131f",
                    font=("Segoe UI", 9, "bold"))
        s.map("Accent.TButton", background=[("active", "#79b8ff")])
        s.configure("TNotebook", background=BG, borderwidth=0)
        s.configure("TNotebook.Tab", background=PANEL, foreground=MUTE,
                    padding=(14, 7), font=("Segoe UI", 9))
        s.map("TNotebook.Tab",
              background=[("selected", BG)],
              foreground=[("selected", ACCENT)])
        s.configure("TCombobox", fieldbackground="#0d1117", background="#21262d",
                    foreground=FG, arrowcolor=FG)
        s.configure("Horizontal.TScale", background=PANEL)
        s.configure("TCheckbutton", background=PANEL, foreground=FG)
        s.map("TCheckbutton", background=[("active", PANEL)])

    # ------------------------------------------------------------------ #
    #  Layout                                                             #
    # ------------------------------------------------------------------ #
    def _build_layout(self):
        # header / verdict bar
        self.header = tk.Frame(self, bg=BG, height=64)
        self.header.pack(side="top", fill="x")
        self.verdict_lbl = tk.Label(self.header, text="", bg=BG, fg=FG,
                                    font=("Segoe UI", 17, "bold"), anchor="w")
        self.verdict_lbl.pack(side="left", padx=16, pady=8)
        self.sub_lbl = tk.Label(self.header, text="", bg=BG, fg=MUTE,
                                font=("Segoe UI", 10), anchor="w")
        self.sub_lbl.pack(side="left", padx=4)

        body = tk.Frame(self, bg=BG)
        body.pack(side="top", fill="both", expand=True)

        # left controls
        left = ScrollFrame(body, width=340)
        left.pack(side="left", fill="y")
        self._build_controls(left.inner)

        # right notebook of figures
        self.nb = ttk.Notebook(body)
        self.nb.pack(side="right", fill="both", expand=True, padx=(0, 6),
                     pady=6)
        self._build_tabs()

    # ------------------------------------------------------------------ #
    #  Controls                                                           #
    # ------------------------------------------------------------------ #
    def _section(self, parent, text):
        ttk.Label(parent, text=text, style="Head.TLabel").pack(
            anchor="w", padx=12, pady=(12, 2))
        sep = tk.Frame(parent, bg=GRID, height=1)
        sep.pack(fill="x", padx=12, pady=(0, 6))

    def _slider(self, parent, label, lo, hi, init, fmt="{:.2f}", res=None):
        row = tk.Frame(parent, bg=PANEL)
        row.pack(fill="x", padx=12, pady=2)
        top = tk.Frame(row, bg=PANEL)
        top.pack(fill="x")
        name = ttk.Label(top, text=label)
        name.pack(side="left")
        val = ttk.Label(top, text=fmt.format(init), style="Muted.TLabel")
        val.pack(side="right")
        var = tk.DoubleVar(value=init)

        def _cmd(v):
            val.configure(text=fmt.format(float(v)))
            self.schedule_recompute()

        sc = ttk.Scale(row, from_=lo, to=hi, variable=var,
                       orient="horizontal", command=_cmd)
        sc.pack(fill="x")
        return var

    def _fluid_slider(self, parent, label, lo, hi, init, fmt="{:.2f}"):
        """Like _slider but reconfigures the fluid (debounced) on change."""
        row = tk.Frame(parent, bg=PANEL)
        row.pack(fill="x", padx=12, pady=2)
        top = tk.Frame(row, bg=PANEL)
        top.pack(fill="x")
        ttk.Label(top, text=label).pack(side="left")
        val = ttk.Label(top, text=fmt.format(init), style="Muted.TLabel")
        val.pack(side="right")
        var = tk.DoubleVar(value=init)

        def _cmd(v):
            val.configure(text=fmt.format(float(v)))
            self._schedule_fluid_reset()

        ttk.Scale(row, from_=lo, to=hi, variable=var, orient="horizontal",
                  command=_cmd).pack(fill="x")
        return var

    def _build_controls(self, p):
        # --- presets ---------------------------------------------------
        self._section(p, "1 - Choose / build a crystal")
        ttk.Label(p, text="Preset crystal", style="Muted.TLabel").pack(
            anchor="w", padx=12)
        self.preset_var = tk.StringVar()
        cb = ttk.Combobox(p, textvariable=self.preset_var, state="readonly",
                          values=list(PRESETS.keys()))
        cb.pack(fill="x", padx=12, pady=(0, 6))
        cb.bind("<<ComboboxSelected>>",
                lambda e: self._load_preset(self.preset_var.get()))

        # --- unit cell editor -----------------------------------------
        ttk.Label(p, text="Unit cell (element @ position)",
                  style="Muted.TLabel").pack(anchor="w", padx=12)
        self.cell_list = tk.Listbox(p, height=5, bg="#0d1117", fg=FG,
                                    selectbackground=ACCENT, borderwidth=0,
                                    highlightthickness=1,
                                    highlightbackground=GRID,
                                    font=("Consolas", 9))
        self.cell_list.pack(fill="x", padx=12, pady=(0, 4))

        addrow = tk.Frame(p, bg=PANEL)
        addrow.pack(fill="x", padx=12)
        el_values = [f"{s}  (Z={ELEMENTS[s]['Z']})"
                     for s in sorted(ELEMENTS, key=lambda k: ELEMENTS[k]['Z'])]
        self.el_var = tk.StringVar(value="Cu  (Z=29)")
        ttk.Combobox(addrow, textvariable=self.el_var, values=el_values,
                     state="readonly", width=12).pack(side="left")
        ttk.Label(addrow, text="pos", style="Muted.TLabel").pack(
            side="left", padx=(6, 2))
        self.pos_var = tk.DoubleVar(value=0.5)
        tk.Spinbox(addrow, from_=0.0, to=0.99, increment=0.05,
                   textvariable=self.pos_var, width=5, bg="#0d1117", fg=FG,
                   buttonbackground="#21262d", insertbackground=FG,
                   highlightthickness=0).pack(side="left")
        btns = tk.Frame(p, bg=PANEL)
        btns.pack(fill="x", padx=12, pady=4)
        ttk.Button(btns, text="+ Add atom", command=self._add_atom).pack(
            side="left", expand=True, fill="x", padx=(0, 3))
        ttk.Button(btns, text="- Remove", command=self._remove_atom).pack(
            side="left", expand=True, fill="x", padx=(3, 0))

        # --- geometry & potential -------------------------------------
        self._section(p, "2 - Potential parameters")
        self.a_var = self._slider(p, "Lattice constant a (A)", 2.0, 8.0,
                                  self.model.a, "{:.2f}")
        self.depth_var = self._slider(p, "Potential depth x", 0.2, 2.5,
                                      1.0, "{:.2f}")
        self.width_var = self._slider(p, "Well width x", 0.5, 2.0, 1.0,
                                      "{:.2f}")
        self.npw_var = self._slider(p, "Plane waves (accuracy)", 5, 15, 9,
                                    "{:.0f}")

        # --- electrons -------------------------------------------------
        self._section(p, "3 - Electrons & flow")
        self.doping_var = self._slider(p, "Doping (electrons / cell)",
                                       -2.5, 2.5, 0.0, "{:+.2f}")
        self.current_var = self._slider(p, "Electron flow / current",
                                        0.0, 1.0, 0.35, "{:.2f}")

        # --- superconductivity ----------------------------------------
        self._section(p, "4 - Pairing controls")
        self.lam_auto = tk.BooleanVar(value=True)
        ttk.Checkbutton(p, text="lambda from elements (auto)",
                        variable=self.lam_auto,
                        command=self.schedule_recompute).pack(
            anchor="w", padx=12)
        self.lam_var = self._slider(p, "Electron-phonon lambda", 0.0, 2.0,
                                    0.8, "{:.2f}")
        self.debye_auto = tk.BooleanVar(value=True)
        ttk.Checkbutton(p, text="Debye temp from elements (auto)",
                        variable=self.debye_auto,
                        command=self.schedule_recompute).pack(
            anchor="w", padx=12)
        self.debye_var = self._slider(p, "Debye temperature (K)", 50, 1500,
                                      300, "{:.0f}")
        self.mu_var = self._slider(p, "Coulomb mu*", 0.0, 0.20, 0.10,
                                   "{:.3f}")

        # --- actions ---------------------------------------------------
        self._section(p, "5 - Actions")
        ttk.Button(p, text="Recompute", style="Accent.TButton",
                   command=self.recompute).pack(fill="x", padx=12, pady=2)
        self.anim_btn = ttk.Button(p, text="> Animate electron flow",
                                   command=self.toggle_anim)
        self.anim_btn.pack(fill="x", padx=12, pady=2)
        ttk.Button(p, text="Save report (.txt)",
                   command=self.save_report).pack(fill="x", padx=12, pady=2)
        ttk.Label(p, text="Tip: tune the potential so a DOS peak (van Hove\n"
                          "singularity) lands on the Fermi level -> Tc rises.",
                  style="Muted.TLabel", justify="left").pack(
            anchor="w", padx=12, pady=8)

        # --- fluid / field mode (the page-2/3 idea) -------------------
        self._section(p, "6 - Fluid & fields  (matter as a fluid)")
        ttk.Label(p, text="Container / geometry", style="Muted.TLabel").pack(
            anchor="w", padx=12)
        self.fluid_mode = tk.StringVar(value=physics.FluidField.MODES[0])
        fcb = ttk.Combobox(p, textvariable=self.fluid_mode, state="readonly",
                           values=list(physics.FluidField.MODES))
        fcb.pack(fill="x", padx=12, pady=(0, 6))
        fcb.bind("<<ComboboxSelected>>", lambda e: self.reset_fluid())
        self.g_var = self._fluid_slider(p, "Self-interaction g", -40, 20,
                                        self.fluid.g, "{:.0f}")
        self.nwave_var = self._fluid_slider(p, "Superposed waves", 1, 14,
                                            self.fluid.n_waves, "{:.0f}")
        self.well_var = self._fluid_slider(p, "External well depth", 0, 20,
                                           self.fluid.well_strength, "{:.0f}")
        frow = tk.Frame(p, bg=PANEL)
        frow.pack(fill="x", padx=12, pady=(4, 2))
        ttk.Button(frow, text="Reset fluid", command=self.reset_fluid).pack(
            side="left", expand=True, fill="x", padx=(0, 3))
        self.fluid_btn = ttk.Button(frow, text="> Evolve (real time)",
                                    command=lambda: self._start_fluid("evolve"))
        self.fluid_btn.pack(side="left", expand=True, fill="x", padx=(3, 0))
        self.relax_btn = ttk.Button(
            p, text="Find ground state (relax)", style="Accent.TButton",
            command=lambda: self._start_fluid("relax"))
        self.relax_btn.pack(fill="x", padx=12, pady=2)
        ttk.Label(p, text="Attractive g (negative) makes the fluid dig the\n"
                          "well that traps it. 'Relax' settles it into the\n"
                          "true stationary self-bound soliton (ground state).",
                  style="Muted.TLabel", justify="left").pack(
            anchor="w", padx=12, pady=(2, 12))

    # ------------------------------------------------------------------ #
    #  Tabs / figures                                                     #
    # ------------------------------------------------------------------ #
    def _make_tab(self, title):
        frame = ttk.Frame(self.nb)
        self.nb.add(frame, text=title)
        fig = Figure(figsize=(8, 6), dpi=100)
        mpl_style(fig)
        canvas = FigureCanvasTkAgg(fig, frame)
        canvas.get_tk_widget().pack(fill="both", expand=True)
        return fig, canvas

    def _build_tabs(self):
        self.fig_cry, self.cv_cry = self._make_tab("Crystal & Potential")
        self.fig_fou, self.cv_fou = self._make_tab("Fourier superposition")
        self.fig_bnd, self.cv_bnd = self._make_tab("Bands & DOS")
        self.fig_wav, self.cv_wav = self._make_tab("Coherent wave")
        self.fig_sc,  self.cv_sc  = self._make_tab("Superconductor")
        self.fig_flu, self.cv_flu = self._make_tab("Fluid & Fields")

    # ------------------------------------------------------------------ #
    #  Preset / cell editing                                              #
    # ------------------------------------------------------------------ #
    def _refresh_cell_list(self):
        self.cell_list.delete(0, "end")
        for sym, frac in self.model.cell:
            name = ELEMENTS[sym]
            self.cell_list.insert(
                "end", f"{sym:2s} @ {frac:4.2f}   val={name['val']}  "
                       f"d={name['depth']:.1f}eV")

    def _load_preset(self, name):
        if name not in PRESETS:
            return
        pre = PRESETS[name]
        self.model.cell = [tuple(x) for x in pre["cell"]]
        self.model.a = pre["a"]
        self.model.doping = pre.get("doping", 0.0)
        self.preset_var.set(name)
        # push values into widgets
        self.a_var.set(self.model.a)
        self.doping_var.set(self.model.doping)
        self.depth_var.set(1.0)
        self.width_var.set(1.0)
        self.lam_auto.set(True)
        self.debye_auto.set(True)
        self._refresh_cell_list()
        self.schedule_recompute()

    def _add_atom(self):
        sym = self.el_var.get().split()[0]
        pos = float(self.pos_var.get()) % 1.0
        self.model.cell.append((sym, round(pos, 3)))
        self.model.cell.sort(key=lambda t: t[1])
        self._refresh_cell_list()
        self.recompute()

    def _remove_atom(self):
        sel = self.cell_list.curselection()
        if not sel:
            if self.model.cell:
                self.model.cell.pop()
        else:
            idx = sel[0]
            if 0 <= idx < len(self.model.cell):
                self.model.cell.pop(idx)
        if not self.model.cell:               # never leave it empty
            self.model.cell = [("Cu", 0.0)]
        self._refresh_cell_list()
        self.recompute()

    # ------------------------------------------------------------------ #
    #  Pull widget values into the model                                  #
    # ------------------------------------------------------------------ #
    def _sync_model(self):
        m = self.model
        m.a = float(self.a_var.get())
        m.depth_scale = float(self.depth_var.get())
        m.width_scale = float(self.width_var.get())
        m.n_pw = int(round(float(self.npw_var.get())))
        m.doping = float(self.doping_var.get())
        m.current = float(self.current_var.get())
        m.mu_star = float(self.mu_var.get())
        m.lambda_user = None if self.lam_auto.get() else float(self.lam_var.get())
        m.debye_user = None if self.debye_auto.get() else float(self.debye_var.get())

    # ------------------------------------------------------------------ #
    #  Recompute (debounced)                                              #
    # ------------------------------------------------------------------ #
    def schedule_recompute(self, *_):
        if self._recompute_job is not None:
            self.after_cancel(self._recompute_job)
        self._recompute_job = self.after(220, self.recompute)

    def recompute(self):
        self._recompute_job = None
        self._sync_model()
        try:
            self.results = self.model.compute_all()
        except Exception as exc:           # keep the UI alive on bad input
            messagebox.showerror("Computation error", str(exc))
            return
        self._update_header()
        self.draw_crystal()
        self.draw_fourier()
        self.draw_bands()
        self.draw_wave()
        self.draw_sc()

    # ------------------------------------------------------------------ #
    #  Header verdict                                                     #
    # ------------------------------------------------------------------ #
    def _update_header(self):
        sc = self.results["sc"]
        v = sc["verdict"]
        if v.startswith("SUPER"):
            color, icon = GOOD, "*"
        elif v.startswith("Insulator"):
            color, icon = BAD, "x"
        else:
            color, icon = WARN, "~"
        self.verdict_lbl.configure(text=f"{icon}  {v}", fg=color)
        f = self.results["fermi"]
        self.sub_lbl.configure(
            text=f"   Tc = {sc['Tc']:.2f} K     2Δ = {2*sc['gap_meV']:.1f} meV"
                 f"     E_F = {f['E_F']:.2f} eV     N(E_F) = {f['dos_EF']:.3f}"
                 f"     λ_eff = {sc['lam_eff']:.2f}")

    # ------------------------------------------------------------------ #
    #  Drawing : crystal + potential                                      #
    # ------------------------------------------------------------------ #
    def draw_crystal(self):
        m = self.model
        fig = self.fig_cry
        fig.clear()
        gs = fig.add_gridspec(3, 1, height_ratios=[1.0, 1.6, 1.2], hspace=0.35,
                              left=0.08, right=0.93, top=0.93, bottom=0.08)
        ax_ball = fig.add_subplot(gs[0])
        ax_pot = fig.add_subplot(gs[1])
        ax_field = fig.add_subplot(gs[2])

        ncell = m.n_cells_draw
        L = ncell * m.a
        x = np.linspace(0, L, 1400)
        V = m.potential_on_grid(x)

        # ---- ball & stick -------------------------------------------
        style_ax(ax_ball, f"Crystal lattice along the wire  (L = {L:.1f} A, "
                          f"{ncell} cells)")
        ax_ball.set_ylim(-1, 1)
        ax_ball.set_xlim(0, L)
        ax_ball.set_yticks([])
        # bonds: connect consecutive atoms
        atoms = []
        for c in range(ncell):
            for sym, frac in m.cell:
                atoms.append((sym, (c + frac) * m.a))
        atoms.sort(key=lambda t: t[1])
        xs = [p for _, p in atoms]
        ax_ball.plot(xs, [0] * len(xs), "-", color=MUTE, lw=1.2, zorder=1)
        for sym, px in atoms:
            e = ELEMENTS[sym]
            ax_ball.scatter([px], [0], s=120 * e["radius"], color=e["color"],
                            edgecolors="white", linewidths=0.7, zorder=3)
        # legend of elements present
        seen = []
        for sym, _ in m.cell:
            if sym not in seen:
                seen.append(sym)
        handles = [ax_ball.scatter([], [], s=90, color=ELEMENTS[s]["color"],
                                   edgecolors="white", label=s) for s in seen]
        ax_ball.legend(handles=handles, loc="upper right", ncol=len(seen),
                       fontsize=8, facecolor=PANEL, edgecolor=GRID,
                       labelcolor=FG)

        # ---- superposed potential -----------------------------------
        style_ax(ax_pot, "Superposed potential  V(x) = Σ (atomic wells)")
        ax_pot.set_xlim(0, L)
        ax_pot.set_ylabel("V  (eV)")
        # faint individual wells in the central cell to show the superposition
        cx = np.linspace(0, L, 1400)
        for c in range(ncell):
            for sym, frac in m.cell:
                ax_pot.plot(cx, m.atomic_well(cx, sym, (c + frac) * m.a),
                            color=ELEMENTS[sym]["color"], lw=0.7, alpha=0.30)
        ax_pot.plot(x, V, color=ACCENT, lw=2.0,
                    label="total V(x) (single functional potential)")
        for sym, px in atoms:
            ax_pot.axvline(px, color=GRID, lw=0.4, alpha=0.5)
        ax_pot.legend(loc="lower right", fontsize=8, facecolor=PANEL,
                      edgecolor=GRID, labelcolor=FG)

        # ---- electric field -----------------------------------------
        style_ax(ax_field, "Electric field of the lattice  E(x) = -dV/dx")
        E = -np.gradient(V, x)
        ax_field.set_xlim(0, L)
        ax_field.set_xlabel("position x along wire  (A)")
        ax_field.set_ylabel("E  (eV/A)")
        ax_field.axhline(0, color=GRID, lw=0.6)
        ax_field.fill_between(x, E, 0, color=WARN, alpha=0.25)
        ax_field.plot(x, E, color=WARN, lw=1.2)

        self.cv_cry.draw_idle()

    # ------------------------------------------------------------------ #
    #  Drawing : Fourier superposition                                    #
    # ------------------------------------------------------------------ #
    def draw_fourier(self):
        m = self.model
        fig = self.fig_fou
        fig.clear()
        gs = fig.add_gridspec(2, 1, height_ratios=[1, 1], hspace=0.32,
                              left=0.09, right=0.95, top=0.92, bottom=0.10)
        ax_bar = fig.add_subplot(gs[0])
        ax_rec = fig.add_subplot(gs[1])

        mm, G, Vg = m.fourier_components()
        mag = np.abs(Vg)
        keep = np.abs(mm) <= 8
        style_ax(ax_bar, "Fourier components |V_G| of the potential "
                         "(reciprocal-lattice waves)")
        ax_bar.bar(G[keep], mag[keep], width=0.18 * 2 * np.pi / m.a,
                   color=ACCENT, edgecolor="white", linewidth=0.4)
        ax_bar.set_xlabel("reciprocal vector  G = 2πm/a   (1/A)")
        ax_bar.set_ylabel("|V_G|  (eV)")

        # reconstruction: add components one harmonic at a time
        style_ax(ax_rec, "Building V(x) by superposing waves  "
                         "(more harmonics → sharper wells)")
        x = np.linspace(0, m.a, 600)
        Vfull = m.potential_on_grid(x)
        order = np.argsort(-mag)
        for nterms, col, alpha in [(1, "#6e7681", 0.8),
                                   (3, "#a371f7", 0.85),
                                   (7, "#f0883e", 0.9)]:
            rec = np.zeros_like(x, dtype=complex)
            cnt = 0
            for idx in order:
                rec += Vg[idx] * np.exp(1j * G[idx] * x)
                cnt += 1
                if cnt >= nterms * 2:        # +/- pairs
                    break
            ax_rec.plot(x, rec.real, color=col, lw=1.3,
                        label=f"{nterms} harmonic(s)", alpha=alpha)
        ax_rec.plot(x, Vfull, color=ACCENT, lw=2.2, label="exact V(x)")
        ax_rec.set_xlabel("position x in unit cell  (A)")
        ax_rec.set_ylabel("V  (eV)")
        ax_rec.legend(loc="lower center", ncol=4, fontsize=8, facecolor=PANEL,
                      edgecolor=GRID, labelcolor=FG)

        self.cv_fou.draw_idle()

    # ------------------------------------------------------------------ #
    #  Drawing : bands + DOS                                              #
    # ------------------------------------------------------------------ #
    def draw_bands(self):
        r = self.results
        bands = r["bands"]
        fermi = r["fermi"]
        sc = r["sc"]
        fig = self.fig_bnd
        fig.clear()
        gs = fig.add_gridspec(1, 2, width_ratios=[2.2, 1], wspace=0.05,
                              left=0.08, right=0.96, top=0.92, bottom=0.10)
        ax_b = fig.add_subplot(gs[0])
        ax_d = fig.add_subplot(gs[1], sharey=ax_b)

        k = bands["k"]
        E = bands["E"]
        a = self.model.a
        E_F = fermi["E_F"]
        emin = E.min() - 0.5
        emax = max(E_F + 6.0, E.min() + 12.0)

        style_ax(ax_b, "Electron band structure  E(k)  (Bloch waves)")
        nb = E.shape[1]
        for b in range(nb):
            below = E[:, b].mean() < E_F
            ax_b.plot(k * a / np.pi, E[:, b],
                      color=ACCENT if below else "#7d8590", lw=1.4)
        ax_b.axhline(E_F, color=GOOD, lw=1.6, ls="--", label="Fermi level E_F")
        ax_b.set_ylim(emin, emax)
        ax_b.set_xlabel("crystal momentum  k a / π")
        ax_b.set_ylabel("energy  (eV)")
        ax_b.legend(loc="upper right", fontsize=8, facecolor=PANEL,
                    edgecolor=GRID, labelcolor=FG)

        # DOS
        style_ax(ax_d, "Density of states")
        eg = r["egrid"]
        dos = r["dos"]
        ax_d.plot(dos, eg, color="#f0883e", lw=1.4)
        ax_d.fill_betweenx(eg, 0, dos, color="#f0883e", alpha=0.25)
        ax_d.axhline(E_F, color=GOOD, lw=1.6, ls="--")
        ax_d.scatter([fermi["dos_EF"]], [E_F], color=GOOD, zorder=5, s=30)
        ax_d.set_xlabel("N(E)")
        ax_d.set_xlim(left=0)
        ax_d.tick_params(labelleft=False)

        # shade a band gap if insulating
        if not fermi["is_metal"] and fermi["gap"] > 0.02:
            lo = E_F - fermi["gap"] / 2
            hi = E_F + fermi["gap"] / 2
            for ax in (ax_b, ax_d):
                ax.axhspan(lo, hi, color=BAD, alpha=0.12)
            ax_b.text(0, E_F, f"  gap {fermi['gap']:.2f} eV", color=BAD,
                      fontsize=8, va="center")

        self.cv_bnd.draw_idle()

    # ------------------------------------------------------------------ #
    #  Drawing : coherent wave packet                                     #
    # ------------------------------------------------------------------ #
    def _wave_state(self):
        """Pick the band & k near the Fermi level for the wave packet."""
        bands = self.results["bands"]
        E = bands["E"]
        E_F = self.results["fermi"]["E_F"]
        # band whose mean energy is closest to E_F
        b = int(np.argmin(np.abs(E.mean(axis=0) - E_F)))
        # k where this band crosses E_F (closest)
        ik = int(np.argmin(np.abs(E[:, b] - E_F)))
        return b, ik

    def draw_wave(self):
        m = self.model
        r = self.results
        bands = r["bands"]
        fig = self.fig_wav
        fig.clear()
        gs = fig.add_gridspec(2, 1, height_ratios=[1.2, 1], hspace=0.33,
                              left=0.08, right=0.95, top=0.92, bottom=0.10)
        ax_sup = fig.add_subplot(gs[0])
        ax_pk = fig.add_subplot(gs[1])

        b, ik = self._wave_state()
        ncell = m.n_cells_draw
        L = ncell * m.a
        x = np.linspace(0, L, 1600)

        # ---- superposition of plane waves -> single Bloch wave -------
        style_ax(ax_sup, "Superposing electron waves → one coherent Bloch "
                         "wavefunction |ψ(x)|²")
        k0 = bands["k"][ik]
        Gm = bands["Gm"]
        c = bands["vecs"][ik][:, b]
        # a few dominant component cosines (the 'all waves')
        idx_sorted = np.argsort(-np.abs(c))
        for j in idx_sorted[:4]:
            comp = (c[j] * np.exp(1j * (k0 + Gm[j]) * x)).real
            ax_sup.plot(x, comp, color=MUTE, lw=0.6, alpha=0.45)
        psi = m.bloch_wave(bands, ik, b, x)
        dens = np.abs(psi) ** 2
        dens = dens / dens.max() * 1.0
        ax_sup.plot(x, dens, color=ACCENT, lw=2.0, label="|ψ|² (coherent sum)")
        # underlay the potential (scaled) for context
        V = m.potential_on_grid(x)
        Vn = (V - V.min()) / (V.max() - V.min() + 1e-9)
        ax_sup.plot(x, Vn * 0.4, color="#f0883e", lw=0.8, alpha=0.6,
                    label="lattice potential")
        ax_sup.set_xlim(0, L)
        ax_sup.set_xlabel("position x  (A)")
        ax_sup.legend(loc="upper right", fontsize=8, facecolor=PANEL,
                      edgecolor=GRID, labelcolor=FG)

        # ---- moving wave packet (electron flow) ----------------------
        style_ax(ax_pk, "Electron wave packet flowing through the wire "
                        "(press 'Animate electron flow')")
        ax_pk.set_xlim(0, L)
        ax_pk.set_ylim(-1.2, 1.2)
        ax_pk.set_xlabel("position x  (A)")
        ax_pk.axhline(0, color=GRID, lw=0.5)
        self._packet_axis = ax_pk
        self._packet_x = x
        self._packet_k0 = k0 if abs(k0) > 1e-3 else np.pi / (2 * m.a)
        vg = m.group_velocity(bands, b)[ik]
        self._packet_vg = vg if abs(vg) > 1e-6 else 1.0
        (self._packet_line,) = ax_pk.plot([], [], color=GOOD, lw=1.6)
        (self._packet_env,) = ax_pk.plot([], [], color=GOOD, lw=0.8, ls="--",
                                         alpha=0.6)
        self._draw_packet(0.0)

        self.cv_wav.draw_idle()

    def _draw_packet(self, t):
        x = self._packet_x
        L = x[-1]
        sigma = max(L / 12.0, 2.0)
        speed = 0.6 + 6.0 * self.model.current
        x0 = (L * 0.15 + self._packet_vg * speed * t * 0.06) % L
        env = np.exp(-((x - x0) ** 2) / (2 * sigma ** 2))
        # also wrap a copy for continuity
        env += np.exp(-((x - x0 + L) ** 2) / (2 * sigma ** 2))
        env += np.exp(-((x - x0 - L) ** 2) / (2 * sigma ** 2))
        carrier = np.cos(self._packet_k0 * x - speed * t * 0.4)
        self._packet_line.set_data(x, env * carrier)
        self._packet_env.set_data(x, env)

    # ------------------------------------------------------------------ #
    #  Drawing : superconductor panel                                     #
    # ------------------------------------------------------------------ #
    def draw_sc(self):
        r = self.results
        sc = r["sc"]
        fermi = r["fermi"]
        fig = self.fig_sc
        fig.clear()
        gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.1],
                              width_ratios=[1.2, 1], wspace=0.28, hspace=0.40,
                              left=0.08, right=0.95, top=0.90, bottom=0.10)
        ax_txt = fig.add_subplot(gs[0, :])
        ax_gap = fig.add_subplot(gs[1, 0])
        ax_cond = fig.add_subplot(gs[1, 1])

        # ---- verdict text card --------------------------------------
        ax_txt.axis("off")
        v = sc["verdict"]
        col = GOOD if v.startswith("SUPER") else (BAD if v.startswith("Insul")
                                                  else WARN)
        ax_txt.text(0.0, 0.86, v, color=col, fontsize=20, fontweight="bold",
                    transform=ax_txt.transAxes)
        ax_txt.text(0.0, 0.60,
                    f"Tc = {sc['Tc']:.2f} K        "
                    f"gap 2Δ = {2*sc['gap_meV']:.2f} meV",
                    color=FG, fontsize=13, transform=ax_txt.transAxes)
        ax_txt.text(0.0, 0.40,
                    f"λ_base = {sc['lam_base']:.2f}   "
                    f"enhancement N(E_F)/⟨N⟩ = {sc['enhancement']:.2f}   "
                    f"→  λ_eff = {sc['lam_eff']:.2f}",
                    color=MUTE, fontsize=10, transform=ax_txt.transAxes)
        ax_txt.text(0.0, 0.24,
                    f"θ_D = {sc['theta_D']:.0f} K     μ* = {sc['mu_star']:.3f}"
                    f"     N(E_F) = {fermi['dos_EF']:.3f} /eV/cell",
                    color=MUTE, fontsize=10, transform=ax_txt.transAxes)
        ax_txt.text(0.0, 0.02, sc["reason"], color=FG, fontsize=9.5,
                    style="italic", wrap=True, transform=ax_txt.transAxes)

        # ---- BCS gap in the DOS -------------------------------------
        style_ax(ax_gap, "Superconducting gap at the Fermi level")
        E_F = fermi["E_F"]
        delta = sc["gap_meV"] / 1000.0            # eV
        # zoom the energy window to the gap scale so it is always visible
        span = max(4.0 * delta, 0.003)            # eV (min +/- 3 meV)
        xi = np.linspace(-span, span, 1000)       # eV around E_F
        Ns = np.zeros_like(xi)
        if delta > 1e-6:
            mask = np.abs(xi) > delta
            Ns[mask] = np.abs(xi[mask]) / np.sqrt(xi[mask] ** 2 - delta ** 2)
            Ns = np.clip(Ns, 0, 6)
        else:
            Ns[:] = 1.0
        gcol = GOOD if delta > 1e-6 else WARN
        ax_gap.plot(xi * 1000, Ns, color=gcol, lw=1.8)
        ax_gap.fill_between(xi * 1000, Ns, color=gcol, alpha=0.18)
        ax_gap.axvline(0, color=MUTE, lw=0.8, ls=":")
        if delta > 1e-6:
            ax_gap.axvspan(-delta * 1000, delta * 1000, color=BG, alpha=0.95)
            ax_gap.annotate("", xy=(delta * 1000, 4.6),
                            xytext=(-delta * 1000, 4.6),
                            arrowprops=dict(arrowstyle="<->", color=GOOD, lw=1.2))
            ax_gap.text(0, 4.9, f"2Δ = {2*delta*1000:.2f} meV", color=GOOD,
                        ha="center", fontsize=9)
        else:
            ax_gap.text(0, 1.15, "no gap (normal state)", color=WARN,
                        ha="center", fontsize=9)
        ax_gap.set_xlabel("E - E_F  (meV)")
        ax_gap.set_ylabel("N_s(E) / N(E_F)")
        ax_gap.set_ylim(0, 6)

        # ---- normal vs coherent condensate --------------------------
        style_ax(ax_cond, "Normal e⁻  vs  coherent condensate")
        ax_cond.set_xlim(0, 10)
        ax_cond.set_ylim(0, 10)
        ax_cond.set_xticks([])
        ax_cond.set_yticks([])
        rng = np.random.default_rng(1)
        # normal state: random phases (top half)
        for _ in range(26):
            xx, yy = rng.uniform(0.5, 9.5), rng.uniform(5.4, 9.5)
            ang = rng.uniform(0, 2 * np.pi)
            ax_cond.arrow(xx, yy, 0.5 * math.cos(ang), 0.5 * math.sin(ang),
                          head_width=0.22, color=WARN, alpha=0.8)
        ax_cond.text(5, 9.6, "normal: random phases", color=WARN, fontsize=8,
                     ha="center")
        # condensate: aligned (bottom half) if SC
        aligned = v.startswith("SUPER")
        for i in range(26):
            xx = 0.5 + (i % 9) * 1.05
            yy = 1.2 + (i // 9) * 1.3
            ang = 0.4 if aligned else rng.uniform(0, 2 * np.pi)
            c = GOOD if aligned else WARN
            ax_cond.arrow(xx, yy, 0.55 * math.cos(ang), 0.55 * math.sin(ang),
                          head_width=0.22, color=c, alpha=0.9)
        ax_cond.text(5, 4.6,
                     "condensate: one phase" if aligned else "no condensate",
                     color=GOOD if aligned else MUTE, fontsize=8, ha="center")

        self.cv_sc.draw_idle()

    # ------------------------------------------------------------------ #
    #  Animation                                                          #
    # ------------------------------------------------------------------ #
    def toggle_anim(self):
        self._animating = not self._animating
        if self._animating:
            self.anim_btn.configure(text="|| Stop animation")
            self.nb.select(3)               # jump to coherent-wave tab
            self._anim_loop()
        else:
            self.anim_btn.configure(text="> Animate electron flow")
            if self._anim_job is not None:
                self.after_cancel(self._anim_job)
                self._anim_job = None

    def _anim_loop(self):
        if not self._animating:
            return
        self._anim_t += 1.0
        try:
            self._draw_packet(self._anim_t)
            self.cv_wav.draw_idle()
        except Exception:
            pass
        self._anim_job = self.after(40, self._anim_loop)

    # ------------------------------------------------------------------ #
    #  Fluid & fields  (matter as a fluid)                                #
    # ------------------------------------------------------------------ #
    def _sync_fluid(self):
        fl = self.fluid
        fl.mode = self.fluid_mode.get()
        fl.g = float(self.g_var.get())
        fl.n_waves = int(round(float(self.nwave_var.get())))
        fl.well_strength = float(self.well_var.get())

    def _schedule_fluid_reset(self):
        self._sync_fluid()                        # g / well take effect live
        if self._fluid_run is None:               # full reset only when idle
            if self._fluid_job is not None:
                self.after_cancel(self._fluid_job)
            self._fluid_job = self.after(200, self.reset_fluid)

    def reset_fluid(self):
        self._fluid_job = None
        self._sync_fluid()
        self.fluid.reset()
        self.draw_fluid()

    def _set_fluid_buttons(self):
        run = self._fluid_run
        self.fluid_btn.configure(
            text="|| Pause" if run == "evolve" else "> Evolve (real time)")
        self.relax_btn.configure(
            text="|| Stop relaxing" if run == "relax"
            else "Find ground state (relax)")

    def _start_fluid(self, kind):
        if self._fluid_run == kind:               # same button -> toggle off
            self._stop_fluid()
            return
        if self._fluid_job is not None:           # switching modes
            self.after_cancel(self._fluid_job)
            self._fluid_job = None
        self._fluid_run = kind
        self._prev_energy = None
        self._sync_fluid()
        self.nb.select(5)                         # jump to the Fluid tab
        self._set_fluid_buttons()
        self._fluid_loop()

    def _stop_fluid(self):
        self._fluid_run = None
        if self._fluid_job is not None:
            self.after_cancel(self._fluid_job)
            self._fluid_job = None
        self._set_fluid_buttons()

    def _fluid_loop(self):
        if self._fluid_run is None:
            return
        try:
            if self._fluid_run == "evolve":
                self.fluid.step(frames=1)
            else:                                 # imaginary-time relaxation
                self.fluid.relax(steps=3)
                E = self.fluid.energy()
                if (self._prev_energy is not None and
                        abs(E - self._prev_energy) <
                        1e-7 * max(abs(E), 1e-6)):
                    self.draw_fluid()
                    self._stop_fluid()            # converged to ground state
                    return
                self._prev_energy = E
            self.draw_fluid()
        except Exception:
            pass
        delay = 35 if self._fluid_run == "evolve" else 20
        self._fluid_job = self.after(delay, self._fluid_loop)

    def draw_fluid(self):
        fl = self.fluid
        fig = self.fig_flu
        fig.clear()
        gs = fig.add_gridspec(2, 1, height_ratios=[1.5, 1.0], hspace=0.42,
                              left=0.09, right=0.93, top=0.92, bottom=0.19)
        ax_fl = fig.add_subplot(gs[0])
        ax_geo = fig.add_subplot(gs[1])

        x = fl.x
        dens = fl.density()
        Veff = fl.effective_potential()
        Vext = fl.external_potential()

        # ---- the fluid + the container it feels ----------------------
        style_ax(ax_fl, "Matter as a fluid:  |ψ(x)|²   (waves interfere into "
                        "particle-like lumps)")
        ax_fl.set_xlim(x[0], x[-1])
        ax_fl.fill_between(x, dens, color=ACCENT, alpha=0.30)
        ax_fl.plot(x, dens, color=ACCENT, lw=1.8, label="fluid density |ψ|²")
        ax_fl.set_ylabel("|ψ|²", color=ACCENT)
        ax_fl.set_ylim(0, max(dens.max() * 1.25, 1e-3))
        # particle-like interaction points
        xs, ds = fl.particle_points()
        if len(xs):
            ax_fl.scatter(xs, ds, color="#ffd33d", edgecolors="black",
                          zorder=5, s=45, label="interaction points")
        # the container (effective potential) on a twin axis
        ax_v = ax_fl.twinx()
        ax_v.plot(x, Veff, color="#f0883e", lw=1.4, alpha=0.9)
        ax_v.set_ylabel("V_eff = V_ext + g|ψ|²  (the container)",
                        color="#f0883e", fontsize=8)
        ax_v.tick_params(colors="#f0883e", labelsize=8)
        for s in ax_v.spines.values():
            s.set_color(GRID)
        ax_fl.legend(loc="upper right", fontsize=8, facecolor=PANEL,
                     edgecolor=GRID, labelcolor=FG)
        ax_fl.set_xlabel("position x  (natural units)")

        # ---- geometry-as-container picture ---------------------------
        style_ax(ax_geo, "Geometry = container:  the well the fluid sits in")
        ax_geo.set_xlim(x[0], x[-1])
        # draw the well as a downward dip (like the gravity-well sketch)
        well = Veff - Veff.max()
        ax_geo.plot(x, well, color="#f0883e", lw=2.0)
        ax_geo.fill_between(x, well, well.min() * 1.05, color="#f0883e",
                            alpha=0.10)
        # place the "mass" at the deepest point(s)
        if len(xs):
            wy = np.interp(xs, x, well)
            ax_geo.scatter(xs, wy, color=GOOD, edgecolors="white", zorder=5,
                           s=70)
        ax_geo.set_ylabel("− potential (depth)")
        ax_geo.tick_params(labelleft=False)

        # mode caption
        mode = fl.mode
        if mode.startswith("Self"):
            cap = ("Matter tells geometry how to curve  ⟲  geometry tells "
                   "matter how to move:\nthe attractive fluid digs its own well "
                   "and becomes self-trapped — its own container.")
        elif mode.startswith("External"):
            cap = ("Fixed geometry (a soft-Coulomb well = the proton's field) "
                   "tells the electron-\nfluid how to move — the hydrogen-atom "
                   "analogy from the notes.")
        else:
            cap = ("Free fluid, no container: the wave just disperses "
                   "(unless g < 0 lets it\nself-focus into solitons).")
        E = fl.energy()
        status = ("✓ ground state (relaxed):  " if fl.relaxed
                  else f"t = {fl.t:5.2f}    ")
        scol = GOOD if fl.relaxed else MUTE
        fig.text(0.09, 0.015,
                 f"{status}E = {E:6.3f}    mode: {mode}\n{cap}",
                 color=scol, fontsize=8.5, va="bottom")

        self.cv_flu.draw_idle()

    # ------------------------------------------------------------------ #
    #  Report                                                             #
    # ------------------------------------------------------------------ #
    def save_report(self):
        from tkinter import filedialog
        if not self.results:
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".txt",
            filetypes=[("Text", "*.txt")],
            initialfile="crystal_report.txt")
        if not path:
            return
        m = self.model
        r = self.results
        f, sc = r["fermi"], r["sc"]
        lines = [
            "Superconductor Crystal Lab - report",
            "=" * 44,
            f"Unit cell      : {m.cell}",
            f"Lattice const  : a = {m.a:.3f} A",
            f"Depth x width  : {m.depth_scale:.2f}  x  {m.width_scale:.2f}",
            f"Electrons/cell : {m.electrons_per_cell():.2f} "
            f"(valence {m.valence_per_cell()} + doping {m.doping:+.2f})",
            "",
            f"Fermi energy   : {f['E_F']:.3f} eV",
            f"Band gap @ E_F : {f['gap']:.3f} eV "
            f"({'metal' if f['is_metal'] else 'insulator'})",
            f"N(E_F)         : {f['dos_EF']:.3f} states/eV/cell",
            "",
            f"lambda_base    : {sc['lam_base']:.3f}",
            f"DOS enhancement: {sc['enhancement']:.3f}",
            f"lambda_eff     : {sc['lam_eff']:.3f}",
            f"Debye temp     : {sc['theta_D']:.0f} K",
            f"mu*            : {sc['mu_star']:.3f}",
            "",
            f"VERDICT        : {sc['verdict']}",
            f"Tc             : {sc['Tc']:.3f} K",
            f"Gap 2*Delta    : {2*sc['gap_meV']:.3f} meV",
            "",
            sc["reason"],
        ]
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines))
        messagebox.showinfo("Saved", f"Report written to:\n{path}")


def main():
    app = App()
    app.mainloop()


if __name__ == "__main__":
    main()
