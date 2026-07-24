# Superconductor Crystal Lab — Quantum Field Superposition

A Windows desktop app that visualises the **fields and potentials of any
crystal**, shows how the **superposition of waves** builds a single functional
potential and electron wavefunction, and lets you **tune the potential** —
element by element, crystal by crystal, with electron flow / doping — until the
waves lock into a single coherent **superconducting** state.

Built from the handwritten "Quantum Field Superposition" notes: simulate a
ball-and-stick crystal lattice, its electromagnetic potentials, electrons
flowing through a wire of length L, and the superposed waves of every particle
involved (via Fourier analysis), then ask *how do we superpose all the waves
into one coherent wave packet that superconducts?*

---

## Run it

**The executable** (no Python needed):

```
dist\SuperconductorCrystalLab.exe
```

Double-click it. First launch takes a few seconds (it unpacks itself).

**From source:**

```
python main.py
```

Requires `numpy` + `matplotlib` (tkinter ships with Python on Windows).

**Rebuild the .exe:**

```
build_exe.bat
```

---

## What each tab shows

| Tab | Physics |
|-----|---------|
| **Crystal & Potential** | The ball-and-stick lattice along the wire; the periodic potential `V(x)` built by **superposing every ion's well**; the lattice electric field `E(x) = -dV/dx`. |
| **Fourier superposition** | The reciprocal-lattice components `V_G` of the potential, and how adding harmonics (superposing waves) rebuilds `V(x)`. |
| **Bands & DOS** | The electron **band structure** `E(k)` (Bloch waves) from a plane-wave Schrödinger solver, the **density of states**, the Fermi level, and any band gap. |
| **Coherent wave** | How plane waves superpose into one **coherent Bloch wavefunction** `|ψ|²`, plus an animated **electron wave packet flowing** through the wire. |
| **Superconductor** | The verdict — Insulator / Normal metal / **Superconductor** — with `Tc`, the BCS gap `2Δ`, and the contrast between random normal-state phases and the single-phase condensate. |
| **Fluid & Fields** | The page-2/3 idea made computational: matter as a **quantum fluid** that interferes into particle-like lumps and **carves its own container** (the self-bound mass-well / hydrogen analogy). See below. |

## The controls (left panel)

1. **Choose / build a crystal** — pick a preset (Cu, Nb, Pb, Al, MgB₂, YBCO,
   cuprate, Si …) or build your own unit cell by adding **any element at any
   fractional position**. This is the "combination of crystals".
2. **Potential parameters** — lattice constant `a`, global well depth, well
   width, and solver accuracy (number of plane waves).
3. **Electrons & flow** — doping (electrons per cell, shifts the Fermi level)
   and electron-flow / current (drives the wave-packet animation).
4. **Pairing controls** — electron–phonon coupling `λ`, Debye temperature
   `θ_D`, and the Coulomb pseudopotential `μ*` (auto from the elements, or set
   by hand).

## How "design a superconductor" works

The key feedback loop, straight from the notes:

```
change the potential  →  changes the band structure / DOS at the Fermi level
                      →  changes the effective pairing  λ_eff = λ · N(E_F)/⟨N⟩
                      →  changes Tc  (McMillan formula)
```

So the recipe to *engineer* superconductivity in the model is:

1. Make the material **metallic** — the Fermi level must sit inside a band, not
   a gap (use doping to push it off a gap if needed).
2. Tune the potential so a **van Hove singularity** (a peak in the density of
   states) lands right on the Fermi level → `enhancement N(E_F)/⟨N⟩ > 1` →
   bigger `λ_eff`.
3. Use elements with strong electron–phonon coupling and a suitable Debye
   temperature (Pb, Nb, B…).

When the coupling beats the Coulomb repulsion, the electron waves condense into
**one coherent macroscopic wavefunction** and a gap `2Δ` opens at the Fermi
level — that is the superconducting state.

## Fluid & Fields — "is matter a fluid, and geometry a container?"

The **Fluid & Fields** tab evolves a 1-D quantum fluid with the (nonlinear)
Schrödinger / Gross–Pitaevskii equation using a norm-conserving split-step
Fourier solver:

```
i ∂ψ/∂t = -½ ∂²ψ/∂x²  +  ( V_ext(x) + g|ψ|² ) ψ
```

Pick a **container / geometry** mode and press **Evolve**:

* **Self-bound (fluid is its own container)** — with attractive
  self-interaction (`g < 0`) the fluid digs the well `g|ψ|²` that then traps it.
  *Matter tells geometry how to curve; geometry tells matter how to move* — a
  self-trapped soliton, its own container (the page-2 gravity-well sketch).
* **External field (atom / hydrogen)** — a fixed soft-Coulomb well plays the
  role of the proton's electric field; the electron-fluid moves in that fixed
  geometry (the page-3 hydrogen analogy).
* **Free fluid** — no container; the wave just disperses (unless `g < 0` lets it
  self-focus into solitons).

The local maxima of `|ψ|²` are marked as **interaction points** — the
"fluid waves that interfere to make points that seem like particles" from the
notes. Slide `g`, the number of superposed initial waves, and the external-well
depth to explore.

**Find ground state (relax)** runs an *imaginary-time* propagation
(`t → −iτ`) with renormalisation, which projects the fluid onto its true
self-consistent **ground state**: for attractive `g` the breathing cloud
settles into one clean, stationary self-bound **soliton** — a single particle
sitting at the bottom of the well it dug, its own container. The energy `E`
shown in the caption decreases monotonically and the panel flags
`✓ ground state` once it converges.

## The physics, honestly

This is a transparent **1-D educational model**, not a quantitative materials
predictor:

* Single-electron band structure: exact plane-wave (Fourier) solution of the
  Schrödinger equation in the superposed periodic potential.
* Superconductivity: the **McMillan/BCS** weak-to-intermediate coupling
  formula, with `Tc = (θ_D/1.45)·exp[-1.04(1+λ)/(λ-μ*(1+0.62λ))]` and the BCS
  ratio `2Δ = 3.53 k_B Tc`, gated by metallicity and modulated by the
  Fermi-level DOS.

Because it is 1-D, some real metals (e.g. an even-valence monatomic chain)
come out as Peierls **insulators** until you dope them — which is itself a real
piece of physics you can explore with the doping slider. Tc values land in the
right ballpark and the right ordering (Cu doesn't superconduct, Nb/Pb/MgB₂ do),
but should be read as *model* numbers.

## Files

```
physics.py        the engine: elements, potentials, Fourier, band solver, BCS
app.py            the tkinter + matplotlib GUI
main.py           entry point
build_exe.bat     PyInstaller build script
dist/SuperconductorCrystalLab.exe   the built application
```
