"""
physics.py  --  Quantum Field Superposition / Superconductor Crystal Lab
========================================================================

Physics engine for a 1-D crystal "wire" of length L.

The model implements, from scratch (numpy only):

  1. A periodic crystal potential built by SUPERPOSING the atomic wells of
     every ion in the unit cell  ->  V(x) = -sum_j U_j * exp(-(x-tau_j)^2/2 w_j^2)
     summed over periodic images.  This is the "superposition of waves that
     creates a single functional potential" from the notes.

  2. FOURIER ANALYSIS of that potential:  V(x) = sum_G V_G e^{iGx},
     with G = 2*pi*m/a the reciprocal-lattice vectors.

  3. A plane-wave (Bloch) solver for the single-electron Schrodinger equation
     in the periodic potential:
         H(k)_{m,m'} = (hbar^2/2m)(k+G_m)^2 delta_{m,m'} + V_{G_m - G_m'}
     giving the band structure E_n(k) and Bloch wavefunctions psi_{n,k}(x).

  4. Density of states, Fermi level from electron filling / doping, and a
     metal-vs-insulator test (is there a band gap at E_F?).

  5. A McMillan / BCS superconductivity estimate whose effective coupling
     depends on the density of states at the Fermi level -- so changing the
     potential genuinely changes whether the material superconducts.

Everything is in physical units:  length in Angstrom (A), energy in eV.
"""

from __future__ import annotations
import math
import numpy as np

# ----------------------------------------------------------------------------
# Physical constants (length: Angstrom, energy: eV)
# ----------------------------------------------------------------------------
HBAR2_2M = 3.80998208      # hbar^2 / (2 m_e)   in  eV * A^2
KB       = 8.617333262e-5  # Boltzmann constant in  eV / K
BCS_GAP_RATIO = 1.764      # 2*Delta(0) = 3.528 kB Tc  ->  Delta = 1.764 kB Tc


# ----------------------------------------------------------------------------
# Element database
# ----------------------------------------------------------------------------
# For each element we store properties that drive the simulation:
#   Z         : atomic number
#   valence   : conduction electrons contributed to the band filling
#   radius    : atomic radius (A) -> sets the well width and the drawn ball size
#   depth     : default depth of the attractive ion-core potential well (eV)
#   color     : drawing colour
#   lam       : characteristic electron-phonon coupling lambda (dimensionless)
#   debye     : Debye temperature theta_D (K)  -> phonon energy scale
#   mass      : atomic mass (amu)
#
# The lambda / Debye numbers for the classic elemental superconductors are
# taken near accepted experimental values so the Tc estimates land in the
# right ballpark (Nb ~ 9 K, Pb ~ 7 K, Al ~ 1 K, Cu = not superconducting...).

ELEMENTS = {
    # symbol      Z   val  radius depth  color       lam    debye  mass
    "H":  dict(Z=1,  val=1, radius=0.53, depth=4.5, color="#d0d0d0", lam=0.0,  debye=110,  mass=1.008),
    "Li": dict(Z=3,  val=1, radius=1.52, depth=2.6, color="#cc80ff", lam=0.40, debye=344,  mass=6.94),
    "B":  dict(Z=5,  val=3, radius=0.85, depth=6.5, color="#ffb5b5", lam=0.87, debye=1250, mass=10.81),
    "C":  dict(Z=6,  val=4, radius=0.70, depth=7.5, color="#404040", lam=0.30, debye=2230, mass=12.01),
    "O":  dict(Z=8,  val=2, radius=0.60, depth=9.5, color="#ff2020", lam=0.20, debye=900,  mass=16.00),
    "Mg": dict(Z=12, val=2, radius=1.50, depth=3.2, color="#8aff00", lam=0.35, debye=400,  mass=24.31),
    "Al": dict(Z=13, val=3, radius=1.18, depth=3.6, color="#bfa6a6", lam=0.43, debye=428,  mass=26.98),
    "Si": dict(Z=14, val=4, radius=1.11, depth=5.5, color="#f0c8a0", lam=0.0,  debye=645,  mass=28.09),
    "Ca": dict(Z=20, val=2, radius=1.97, depth=3.0, color="#3dff00", lam=0.30, debye=230,  mass=40.08),
    "Fe": dict(Z=26, val=2, radius=1.26, depth=5.0, color="#e06633", lam=0.40, debye=470,  mass=55.85),
    "Cu": dict(Z=29, val=1, radius=1.28, depth=5.0, color="#c88033", lam=0.16, debye=343,  mass=63.55),
    "Zn": dict(Z=30, val=2, radius=1.34, depth=4.0, color="#7d80b0", lam=0.40, debye=327,  mass=65.38),
    "Sr": dict(Z=38, val=2, radius=2.15, depth=2.8, color="#00ff00", lam=0.30, debye=147,  mass=87.62),
    "Y":  dict(Z=39, val=3, radius=1.80, depth=3.7, color="#94ffff", lam=0.40, debye=280,  mass=88.91),
    "Nb": dict(Z=41, val=5, radius=1.46, depth=4.8, color="#73c2c9", lam=0.82, debye=275,  mass=92.91),
    "Mo": dict(Z=42, val=6, radius=1.39, depth=4.9, color="#54b5b5", lam=0.41, debye=450,  mass=95.95),
    "Sn": dict(Z=50, val=4, radius=1.45, depth=4.2, color="#668080", lam=0.72, debye=200,  mass=118.71),
    "Ba": dict(Z=56, val=2, radius=2.22, depth=2.6, color="#00c900", lam=0.30, debye=110,  mass=137.33),
    "La": dict(Z=57, val=3, radius=1.87, depth=3.4, color="#70d4ff", lam=0.55, debye=140,  mass=138.91),
    "Pb": dict(Z=82, val=4, radius=1.54, depth=4.6, color="#575961", lam=1.55, debye=96,   mass=207.2),
    "Hg": dict(Z=80, val=2, radius=1.51, depth=4.4, color="#b8b8d0", lam=1.60, debye=72,   mass=200.59),
}

# A few ready-made crystals (unit-cell recipes).  Each entry is a list of
# (element, fractional_position_in_cell) plus a default lattice constant (A).
PRESETS = {
    "Copper (Cu) - normal metal": dict(
        a=3.61, cell=[("Cu", 0.0)]),
    "Niobium (Nb) - classic superconductor": dict(
        a=3.30, cell=[("Nb", 0.0)]),
    "Lead (Pb) - strong-coupling SC": dict(
        a=4.95, cell=[("Pb", 0.0)], doping=0.6),
    "Aluminium (Al) - weak-coupling SC": dict(
        a=4.05, cell=[("Al", 0.0)]),
    "MgB2 - magnesium diboride": dict(
        a=3.09, cell=[("Mg", 0.0), ("B", 0.33), ("B", 0.66)]),
    "YBCO chain (Y-Ba-Cu-O)": dict(
        a=3.82, cell=[("Cu", 0.0), ("O", 0.25), ("Y", 0.5), ("Ba", 0.75)],
        doping=-0.5),
    "Cu-O chain (cuprate)": dict(
        a=3.80, cell=[("Cu", 0.0), ("O", 0.5)]),
    "Silicon (Si) - semiconductor": dict(
        a=5.43, cell=[("Si", 0.0), ("Si", 0.5)]),
}


# ----------------------------------------------------------------------------
# CrystalModel
# ----------------------------------------------------------------------------
class CrystalModel:
    """A 1-D periodic crystal and everything derived from it."""

    def __init__(self):
        # --- geometry / unit cell ----------------------------------------
        self.a = 3.82                      # lattice constant (A)
        self.cell = [("Cu", 0.0), ("O", 0.5)]   # [(symbol, frac_pos), ...]

        # --- potential controls ------------------------------------------
        self.depth_scale = 1.0             # global multiplier on well depths
        self.width_scale = 1.0             # global multiplier on well widths

        # --- solver controls ---------------------------------------------
        self.n_pw = 9                      # plane waves = 2*n_pw+1
        self.n_k  = 161                    # k-points across the Brillouin zone
        self.n_cells_draw = 8              # unit cells shown along the wire

        # --- electronic filling ------------------------------------------
        self.doping = 0.0                  # extra electrons per cell (+/-)
        self.current = 0.0                 # electron-flow drift (0..1), visual

        # --- superconductivity controls ----------------------------------
        self.mu_star = 0.10                # Coulomb pseudopotential
        self.lambda_user = None            # if set, overrides element lambda
        self.debye_user = None             # if set, overrides element Debye T

        # cached results
        self._cache = {}

    # ------------------------------------------------------------------ #
    #  Unit-cell helpers                                                  #
    # ------------------------------------------------------------------ #
    def valence_per_cell(self) -> float:
        """Total conduction electrons per unit cell (before doping)."""
        return sum(ELEMENTS[s]["val"] for s, _ in self.cell)

    def electrons_per_cell(self) -> float:
        return self.valence_per_cell() + self.doping

    def avg_debye(self) -> float:
        if self.debye_user is not None:
            return self.debye_user
        vals = [ELEMENTS[s]["debye"] for s, _ in self.cell]
        return float(np.mean(vals)) if vals else 300.0

    def avg_lambda(self) -> float:
        if self.lambda_user is not None:
            return self.lambda_user
        vals = [ELEMENTS[s]["lam"] for s, _ in self.cell]
        return float(np.mean(vals)) if vals else 0.0

    # ------------------------------------------------------------------ #
    #  Real-space potential  V(x)                                         #
    # ------------------------------------------------------------------ #
    def atomic_well(self, x, sym, center):
        """One ion-core attractive Gaussian well (eV), negative = attractive."""
        e = ELEMENTS[sym]
        U = e["depth"] * self.depth_scale
        w = (0.18 * e["radius"] + 0.25) * self.width_scale   # well width (A)
        return -U * np.exp(-(x - center) ** 2 / (2.0 * w * w))

    def potential_on_grid(self, x, margin=2):
        """Superpose every atomic well onto grid x.

        Periodic images are tiled across exactly the span of ``x`` (plus a
        margin so Gaussian tails wrap correctly), so this works whether x
        covers one unit cell or the whole multi-cell wire.
        """
        V = np.zeros_like(x, dtype=float)
        xmin, xmax = float(np.min(x)), float(np.max(x))
        nlo = int(math.floor(xmin / self.a)) - margin
        nhi = int(math.ceil(xmax / self.a)) + margin
        for sym, frac in self.cell:
            c0 = frac * self.a
            for n in range(nlo, nhi + 1):
                V += self.atomic_well(x, sym, c0 + n * self.a)
        return V

    def unit_cell_potential(self, n_grid=512):
        """Sample V(x) over one unit cell [0, a)."""
        x = np.linspace(0.0, self.a, n_grid, endpoint=False)
        V = self.potential_on_grid(x)
        return x, V

    # ------------------------------------------------------------------ #
    #  Fourier components  V_G                                            #
    # ------------------------------------------------------------------ #
    def fourier_components(self, n_grid=512):
        """
        Return (m_index, G, V_G) for the periodic potential.
        Convention:  V(x) = sum_m V_G[m] exp(i G_m x),  G_m = 2*pi*m/a.
        """
        x, V = self.unit_cell_potential(n_grid)
        Vk = np.fft.fft(V) / n_grid          # V_G[m] = (1/N) sum_n V_n e^{-i2pi mn/N}
        m = np.fft.fftfreq(n_grid, d=1.0 / n_grid).astype(int)
        order = np.argsort(m)
        m = m[order]
        Vk = Vk[order]
        G = 2.0 * np.pi * m / self.a
        return m, G, Vk

    def _Vg_lookup(self, n_grid=512):
        """Full (length-N) array of V_G indexed by m mod N, for the solver."""
        x, V = self.unit_cell_potential(n_grid)
        Vk = np.fft.fft(V) / n_grid
        return Vk          # Vk[m % N] gives the m-th Fourier component

    # ------------------------------------------------------------------ #
    #  Plane-wave band-structure solver                                   #
    # ------------------------------------------------------------------ #
    def solve_bands(self):
        """
        Diagonalise H(k) on a plane-wave basis for every k in the 1st BZ.

        Returns dict with:
            k      : (Nk,) crystal momenta in [-pi/a, pi/a]
            E      : (Nk, Nb) band energies (eV), sorted ascending per k
            vecs   : (Nk, Nb, Nb) eigenvectors (Fourier coeffs c_m)
            m_pw   : (Nb,) plane-wave integer indices used in the basis
        """
        a = self.a
        M = self.n_pw
        m_pw = np.arange(-M, M + 1)               # plane-wave indices
        Gm = 2.0 * np.pi * m_pw / a
        nb = len(m_pw)

        n_grid = 512
        Vk = self._Vg_lookup(n_grid)              # length n_grid, complex

        # Potential matrix V_{m_i - m_j} is k-independent -> build once.
        Vmat = np.empty((nb, nb), dtype=complex)
        for i in range(nb):
            for j in range(nb):
                Vmat[i, j] = Vk[(m_pw[i] - m_pw[j]) % n_grid]

        ks = np.linspace(-np.pi / a, np.pi / a, self.n_k)
        E = np.empty((self.n_k, nb))
        vecs = np.empty((self.n_k, nb, nb), dtype=complex)

        for ik, k in enumerate(ks):
            kin = HBAR2_2M * (k + Gm) ** 2        # diagonal kinetic energy
            H = Vmat.copy()
            H[np.diag_indices(nb)] += kin
            H = 0.5 * (H + H.conj().T)            # enforce Hermiticity
            w, v = np.linalg.eigh(H)
            E[ik] = w
            vecs[ik] = v

        return dict(k=ks, E=E, vecs=vecs, m_pw=m_pw, Gm=Gm)

    # ------------------------------------------------------------------ #
    #  Density of states + Fermi level                                    #
    # ------------------------------------------------------------------ #
    def density_of_states(self, bands, n_e=700, broaden=0.06, window=None):
        """Gaussian-broadened DOS per spin per unit cell (states/eV).

        Integrates to the number of bands.  ``window`` = (emin, emax); if
        omitted, a sensible range around the occupied bands is used.
        """
        E = bands["E"]
        if window is None:
            emin = E.min() - 1.0
            emax = E.min() + 30.0
        else:
            emin, emax = window
        egrid = np.linspace(emin, emax, n_e)
        dos = np.zeros_like(egrid)
        nk = E.shape[0]
        inv = 1.0 / (broaden * math.sqrt(2 * math.pi))
        # only sum levels that can touch the window (speed)
        sel = E[(E > emin - 6 * broaden) & (E < emax + 6 * broaden)]
        for e0 in sel:
            dos += inv * np.exp(-(egrid - e0) ** 2 / (2 * broaden ** 2))
        dos /= nk                                  # average over k-points
        return egrid, dos

    def fermi_level(self, bands):
        """
        Fill the bands with ``electrons_per_cell`` electrons (2 per (k,band)
        state for spin) using the correct 1-D band-filling criterion:

          * integer number of filled bands  -> possible band insulator
            (gap = conduction-band min - valence-band max, unless bands
            overlap, in which case it is a (semi)metal),
          * fractional filling              -> the top band is partly filled
            and the material is metallic.

        Returns E_F, is_metal and the band gap at the Fermi level.
        """
        E = bands["E"]
        nk, nb = E.shape
        ne = self.electrons_per_cell()
        nu = ne / 2.0                              # filled-band count (bands)
        n_full = int(math.floor(nu + 1e-9))
        frac = nu - n_full

        if frac < 1e-4 and n_full >= 1:
            # integer filling: check for a gap between band n_full-1 and n_full
            vb = n_full - 1
            cb = min(n_full, nb - 1)
            VBM = E[:, vb].max()
            CBM = E[:, cb].min() if cb > vb else VBM
            gap = CBM - VBM
            if gap > 0.02:                         # genuine band gap -> insulator
                return dict(E_F=0.5 * (VBM + CBM), is_metal=False, gap=gap)
            # bands overlap -> semimetal; Fermi level where they cross
            E_F = 0.5 * (VBM + CBM)
            return dict(E_F=E_F, is_metal=True, gap=0.0)

        # fractional filling: partially filled band index = n_full (0-based)
        band = min(n_full, nb - 1)
        col = np.sort(E[:, band])
        q = frac if frac > 0 else 0.5
        pos = q * (len(col) - 1)
        lo = int(math.floor(pos))
        hi = min(lo + 1, len(col) - 1)
        E_F = col[lo] + (pos - lo) * (col[hi] - col[lo])
        return dict(E_F=E_F, is_metal=True, gap=0.0)

    # ------------------------------------------------------------------ #
    #  Bloch wavefunctions / coherent wave packet                         #
    # ------------------------------------------------------------------ #
    def bloch_wave(self, bands, ik, band_index, x):
        """psi_{n,k}(x) = sum_m c_m exp(i (k+G_m) x) for a chosen state."""
        k = bands["k"][ik]
        Gm = bands["Gm"]
        c = bands["vecs"][ik][:, band_index]
        psi = np.zeros_like(x, dtype=complex)
        for cm, g in zip(c, Gm):
            psi += cm * np.exp(1j * (k + g) * x)
        # normalise on the displayed window
        norm = np.sqrt(np.trapz(np.abs(psi) ** 2, x)) if hasattr(np, "trapz") else \
               np.sqrt(np.trapezoid(np.abs(psi) ** 2, x))
        if norm > 0:
            psi = psi / norm
        return psi

    def group_velocity(self, bands, band_index):
        """v_g(k) = (1/hbar) dE/dk along a band (units A * eV / hbar)."""
        E = bands["E"][:, band_index]
        k = bands["k"]
        return np.gradient(E, k)

    # ------------------------------------------------------------------ #
    #  Superconductivity:  McMillan / BCS                                 #
    # ------------------------------------------------------------------ #
    def superconductivity(self, fermi, N_EF, enhancement):
        """
        Estimate Tc and the gap Delta from the average electron-phonon
        coupling, the Debye temperature, and the density of states at the
        Fermi level -- so the potential you build genuinely matters.

        Uses the McMillan formula
            Tc = (theta_D / 1.45) * exp[ -1.04 (1+lam_eff) /
                                          (lam_eff - mu*(1 + 0.62 lam_eff)) ]
        with an effective coupling
            lam_eff = lam_base * enhancement
        where ``enhancement`` = N(E_F) / <N> is the Fermi-level DOS relative
        to its local average.  Tuning the potential so a van Hove peak lands
        on E_F (enhancement > 1) is exactly how one boosts Tc.
        """
        theta_D = self.avg_debye()
        lam_base = self.avg_lambda()
        mu = self.mu_star

        lam_eff = lam_base * enhancement

        result = dict(theta_D=theta_D, lam_base=lam_base, lam_eff=lam_eff,
                      N_EF=N_EF, enhancement=enhancement, mu_star=mu)

        # No carriers at the Fermi level -> insulator -> cannot superconduct.
        if not fermi["is_metal"]:
            result.update(Tc=0.0, gap_meV=0.0, verdict="Insulator / semiconductor",
                          reason="The Fermi level sits in a band gap of "
                                 f"{fermi['gap']:.2f} eV: there are no free "
                                 "carriers to pair into a condensate.")
            return result

        denom = lam_eff - mu * (1.0 + 0.62 * lam_eff)
        if denom <= 0.0:
            result.update(Tc=0.0, gap_meV=0.0, verdict="Normal metal",
                          reason="Electron-phonon coupling is too weak to beat "
                                 "Coulomb repulsion (lam_eff <= mu*). Conducts, "
                                 "but no pairing.")
            return result

        Tc = (theta_D / 1.45) * math.exp(-1.04 * (1.0 + lam_eff) / denom)
        gap_eV = BCS_GAP_RATIO * KB * Tc          # Delta = 1.764 kB Tc
        gap_meV = gap_eV * 1000.0

        if Tc < 0.3:
            verdict = "Normal metal (Tc ~ 0)"
            reason = ("A pairing gap exists in principle but Tc is negligibly "
                      "low -- effectively a normal metal.")
        else:
            verdict = "SUPERCONDUCTOR"
            reason = (f"Cooper pairs condense below Tc = {Tc:.2f} K into ONE "
                      f"coherent macroscopic wavefunction, opening a gap "
                      f"2Δ = {2*gap_meV:.1f} meV at the Fermi level.")
        result.update(Tc=Tc, gap_meV=gap_meV, verdict=verdict, reason=reason)
        return result

    # ------------------------------------------------------------------ #
    #  One-shot "compute everything"                                      #
    # ------------------------------------------------------------------ #
    def compute_all(self):
        bands = self.solve_bands()
        fermi = self.fermi_level(bands)
        E_F = fermi["E_F"]

        # DOS on a window that comfortably brackets the occupied region & E_F.
        Emin = bands["E"].min()
        window = (Emin - 1.0, max(E_F + 8.0, Emin + 12.0))
        egrid, dos = self.density_of_states(bands, window=window)

        # DOS at the Fermi level, and its local average (van Hove enhancement).
        N_EF = float(np.interp(E_F, egrid, dos))
        occ = (egrid >= Emin) & (egrid <= E_F + 2.0) & (dos > 1e-3)
        N_avg = float(np.mean(dos[occ])) if np.any(occ) else max(N_EF, 1e-3)
        enhancement = float(np.clip(N_EF / max(N_avg, 1e-3), 0.3, 4.0))

        fermi["dos_EF"] = N_EF
        fermi["dos_avg"] = N_avg
        sc = self.superconductivity(fermi, N_EF, enhancement)
        return dict(bands=bands, egrid=egrid, dos=dos, fermi=fermi, sc=sc)


# numpy renamed trapz -> trapezoid in 2.0; provide a stable helper.
def _trapz(y, x):
    if hasattr(np, "trapezoid"):
        return np.trapezoid(y, x)
    return np.trapz(y, x)


# ============================================================================
#  FluidField  --  "matter / energy as a fluid, geometry as a container"
# ============================================================================
class FluidField:
    """
    A 1-D quantum fluid evolved with the (nonlinear) Schrodinger / Gross-
    Pitaevskii equation, in natural units (hbar = m = 1):

        i d_t psi = -1/2 d_xx psi + ( V_ext(x) + g |psi|^2 ) psi

    It illustrates the page-2/3 notes directly:

      * "fluids wave like wavefunctions and interfere to make interaction
        points that seem like particles"  -> superpose several waves and watch
        |psi|^2 bunch into particle-like lumps;

      * "a mass makes a well which moves/holds the mass, as if the fluid is its
        own container"  -> with attractive self-interaction (g < 0) the fluid
        digs the potential well g|psi|^2 that then binds it: a self-trapped
        soliton, its own container;

      * "or a hydrogen atom and the electric field, same idea"  -> an external
        soft-Coulomb well is the fixed geometry (the proton's field) that tells
        the electron-fluid how to move.

    Integrated with the split-step (Strang) Fourier method, which conserves the
    norm exactly and is unconditionally stable.
    """

    MODES = (
        "Self-bound (fluid is its own container)",
        "External field (atom / hydrogen)",
        "Free fluid (no container)",
    )

    def __init__(self, N=512, L=40.0):
        self.N = N
        self.L = L
        self.dx = L / N
        self.x = (np.arange(N) - N // 2) * self.dx
        self.k = 2.0 * np.pi * np.fft.fftfreq(N, d=self.dx)
        self.dt = 0.0015
        self.substeps = 6                 # solver steps per animation frame

        self.mode = self.MODES[0]
        self.g = -16.0                    # self-interaction (neg = attractive)
        self.well_strength = 6.0          # external-well depth
        self.n_waves = 6                  # superposed initial waves
        self.norm = 1.0                   # conserved integral of |psi|^2

        self.t = 0.0
        self.relaxed = False              # True once imaginary-time converged
        self.psi = None
        self.reset()

    # ------------------------------------------------------------------ #
    def external_potential(self):
        if self.mode == self.MODES[1]:            # soft-Coulomb "atom" well
            a = 1.0
            return -self.well_strength / np.sqrt(self.x ** 2 + a ** 2)
        return np.zeros_like(self.x)              # free / self-bound: no V_ext

    def _normalise(self):
        n = np.sqrt(_trapz(np.abs(self.psi) ** 2, self.x))
        if n > 0:
            self.psi *= math.sqrt(self.norm) / n

    def reset(self):
        """Initial state: several superposed waves inside a broad envelope."""
        self.t = 0.0
        self.relaxed = False
        x = self.x
        envelope = np.exp(-(x ** 2) / (2.0 * (self.L / 6.0) ** 2))
        rng = np.random.default_rng(7)
        psi = np.zeros_like(x, dtype=complex)
        for j in range(max(1, self.n_waves)):
            kj = (j - self.n_waves / 2.0) * (2.0 * np.pi / self.L) * 3.0
            phase = rng.uniform(0, 2 * np.pi)
            psi += np.exp(1j * (kj * x + phase))
        self.psi = psi * envelope
        self._normalise()

    # ------------------------------------------------------------------ #
    def effective_potential(self):
        """The full 'container' the fluid feels:  V_ext + g|psi|^2."""
        return self.external_potential() + self.g * np.abs(self.psi) ** 2

    def step(self, frames=1):
        """Advance the fluid by ``frames * substeps`` split-step iterations."""
        dt = self.dt
        kin = np.exp(-0.5j * (self.k ** 2) * dt * 0.5)   # half kinetic kick
        Vext = self.external_potential()
        for _ in range(frames * self.substeps):
            # half kinetic (k-space)
            self.psi = np.fft.ifft(kin * np.fft.fft(self.psi))
            # full potential (x-space), nonlinear term uses current density
            V = Vext + self.g * np.abs(self.psi) ** 2
            self.psi = self.psi * np.exp(-1j * V * dt)
            # half kinetic (k-space)
            self.psi = np.fft.ifft(kin * np.fft.fft(self.psi))
            self.t += dt
        self._normalise()

    def energy(self):
        """Total energy <H> = kinetic + external + ½ interaction (for the
        nonlinear term).  Used to detect imaginary-time convergence and to
        report the binding energy of the ground state."""
        psi = self.psi
        psik = np.fft.fft(psi)
        # kinetic: 0.5 * integral |dψ/dx|^2 dx   (Parseval with numpy fft)
        kin = 0.5 * self.dx / self.N * np.sum((self.k ** 2) * np.abs(psik) ** 2)
        dens = np.abs(psi) ** 2
        Vext = self.external_potential()
        pot = self.dx * np.sum(Vext * dens)
        inter = 0.5 * self.g * self.dx * np.sum(dens ** 2)
        return float((kin + pot + inter).real)

    def relax(self, steps=1):
        """Imaginary-time propagation (t -> -i tau) with renormalisation,
        which projects the fluid onto its self-consistent GROUND STATE:
        for attractive g this is the clean stationary self-bound soliton --
        the fluid's own container, fully relaxed."""
        dtau = 0.004
        kin = np.exp(-0.5 * (self.k ** 2) * dtau * 0.5)   # real, damps high-k
        Vext = self.external_potential()
        for _ in range(steps):
            self.psi = np.fft.ifft(kin * np.fft.fft(self.psi))
            V = Vext + self.g * np.abs(self.psi) ** 2
            self.psi = self.psi * np.exp(-V * dtau)
            self.psi = np.fft.ifft(kin * np.fft.fft(self.psi))
            self._normalise()
        self.relaxed = True

    # ------------------------------------------------------------------ #
    def density(self):
        return np.abs(self.psi) ** 2

    def particle_points(self, rel_height=0.35):
        """Local maxima of |psi|^2 = the 'interaction points that seem like
        particles'.  Returns (x_positions, densities)."""
        d = self.density()
        if d.max() <= 0:
            return np.array([]), np.array([])
        thr = rel_height * d.max()
        idx = []
        for i in range(1, len(d) - 1):
            if d[i] > thr and d[i] >= d[i - 1] and d[i] > d[i + 1]:
                idx.append(i)
        idx = np.array(idx, dtype=int)
        return self.x[idx], d[idx]
