# QuasiAtomicLayerProcess — Current Behaviour

This note documents how the `quasiAtomicLayerProcess` example and the
`QuasiAtomicLayerProcess` model (`include/viennaps/models/psQuasiAtomicLayerProcess.hpp`) currently behave: how
flux is normalized, how the two particles are used, the role and pitfalls of the
concentration term, and the numerical guard protecting it.

## Two particles, one shared source

The model traces two diffuse particle types:

- `QuasiAtomicLayerProcessNeutral` → writes the flux field `neutralFlux` (NH3)
- `QuasiAtomicLayerProcessEtchant` → writes the flux field `etchantFlux` (HF)

Each accumulates surviving ray weight per surface element on collision; reflection uses
coverage-coupled sticking `S_eff = beta * (1 - phi)`, where `phi` is the salt coverage, with
`S_eff = 0` on mask material and diffuse re-emission. The two classes are **identical in behaviour**
and differ only in their flux label and the per-particle `sticking` / `meanFreePath` values passed
at construction. (The GPU path already reflects this: both particle slots share a single callable.)
They are currently kept as two separate classes for readability; consolidating them into one
parameterized class is a possible future cleanup, not a correctness issue.

## Flux normalization (source area)

Raw ray tallies are turned into a flux density by the ray tracer, not by the surface model. For the
default `SOURCE` normalization (ViennaRay `rayTraceTriangle.hpp`):

```
normFactor = sourceArea / numTotalRays            // numTotalRays = numSourcePoints * raysPerPoint
flux[idx]  = (sum of ray weights on element) * normFactor / primArea[idx]
```

- `sourceArea` is the source-plane extent from the domain bounding box — a **length** in 2D, an
  **area** in 3D.
- `normFactor = sourceArea / numTotalRays` removes dependence on ray count and domain size.
- Dividing by the element area `primArea[idx]` removes dependence on mesh resolution.

The result is a **dimensionless geometric flux density normalized to a unit incoming source**
(≈ 1 on open field, → 0 deep in features). Both particles use the *same* normalization factor
(same source), so the normalization carries **no** physical asymmetry between HF and NH3.

**This normalization is correct as-is and is intentionally not the place for physics.** The HF/NH3
asymmetry enters afterward, in the surface model, via the concentrations.

## Concentration: role and effects

In `updateCoverages`, the geometric flux is scaled to an absolute interface concentration:

```cpp
concentrationHF  = HF_Flux  * HFConc_;    // absolute number density (~1e4 /um^3) from partial pressure
concentrationNH3 = NH3_Flux * NH3Conc_;
```

Concentration then sets the chemistry through series reaction resistances:

```
surfaceRate     = 6/(concHF*k) + 2/(concNH3*k)
interfaceRateHF = 6*thickness^2/(critHeight*concHF*D)     // diffusion term, grows with thickness^2
totalRate       = surfaceRate + interfaceRateHF + interfaceRateNH3
thickness      += weightDensity*packing / totalRate * dt  // salt-layer growth
directEtchRate  = weightDensity*(1-coverage)*concHF*rate  // direct etch, HF only
```

Effects:
- **Sets the absolute timescale of salt growth** — higher concentration → lower resistance →
  faster growth → coverage saturates sooner (the self-limiting ALD mechanism).
- **Self-limiting via diffusion** — the interface term `thickness^2/concentration` chokes growth
  as the salt thickens.
- **Drives direct etch** linearly, HF only, on uncovered surface.

## Concentration: the numerical problem (and the guard)

Concentration appears in **denominators**. Where the geometric flux vanishes — deep/shadowed points
in high-aspect-ratio features — or where flux smoothing produces tiny negative values, the
denominators go to zero/negative, producing `inf` (polluting `surfaceData` output) or, worse, a
near-zero `totalRate` that makes the `thickness` update **blow up or go negative**.

The physical limit there is well-defined: as `concentration → 0+`, growth → 0 and direct etch → 0.
The model reproduces that limit safely by flooring the concentration at machine epsilon when it is
formed:

```cpp
constexpr NumericType eps = std::numeric_limits<NumericType>::epsilon();
concentrationHF  = std::max(HF_Flux  * HFConc_, eps);
concentrationNH3 = std::max(NH3_Flux * NH3Conc_, eps);
```

This is a **purely numerical** safeguard: it activates only at `concentration <= 0`, leaving every
genuinely positive value bit-for-bit unchanged. It keeps the resistance denominators finite, kills
both the `inf` pollution and the negative/zero-crossing blow-up, and changes no physics or scales.

## Summary of current decisions

- **Normalization:** unchanged — correct unit-source geometric normalization, shared by both
  particles; physics lives downstream.
- **Concentration:** guarded with a machine-epsilon floor at formation; physics and scales untouched.
- **Two particle classes:** identical in behaviour, left as-is for now; consolidation is an optional
  future cleanup.

---

# Presentation Outline

A suggested slide deck to explain this topic end-to-end. The order builds from *why* (the process
and the multiscale problem), through the *framework* and its two pillars (level-set geometry and
ray-traced transport), into the *surface chemistry* we actually model, and finishes with the
numerical robustness work and results. Each entry is one slide with its key talking points.

## Part I — Motivation & the Problem

**Slide 1 — Title.**
"Multiscale Simulation of Atomic Layer Etching in ViennaPS." Author, affiliation, date. One
hero image: a high-aspect-ratio (HAR) feature cross-section with an etch profile.

**Slide 2 — The Problem We Are Solving.**
Goal: predict the evolving shape of a semiconductor feature during atomic layer etching (ALE).
Why it's hard: the result depends on both reactor-scale gas transport *and* nm-scale feature
geometry, the surface chemistry is self-limiting (ALD/ALE), and deep/narrow features shadow the
incoming flux. Frame the question: "given a process recipe, what profile do we get?"

**Slide 3 — Process Background: AFS Salt-Driven Etch.**
The chemistry being modeled: HF + NH3 react with the Si-based surface to form an ammonium
fluorosilicate (AFS) salt layer ((NH4)2SiF6); growth is self-limiting; the salt is then removed.
Stoichiometry motivation for the `6:2` HF:NH3 coefficients. Distinguish salt-mediated etch from
direct etch.

**Slide 4 — Why "Multiscale"?**
Two coupled scales: (a) transport of reactant species to the surface (a visibility / shadowing
problem) and (b) local surface reactions. HAR features make the two inseparable — flux at the
bottom of a trench can be orders of magnitude lower than at the top. This sets up the need for ray
tracing + a surface model + a moving boundary.

## Part II — The Framework

**Slide 5 — ViennaPS Overview.**
What ViennaPS is: an open-source process-simulation library. Core idea: represent the surface as a
**level set**, compute species **flux by ray tracing**, convert flux to a **surface velocity** via
a process/surface model, and **advect** the surface. CPU and GPU back-ends. Position this example
(`quasiAtomicLayerProcess`) as one process model on top of that engine.

**Slide 6 — The Process Loop (the big picture).**
A single diagram of the per-pulse/per-cycle loop:
`geometry (level set) → disk/surface mesh → ray tracing (flux) → surface model (coverage, rates,
velocity) → advection → updated geometry`. Emphasize this loop repeats and is where "multiscale"
is stitched together. Forward-reference the next sections as zoom-ins on each box.

## Part III — Geometry: the Level-Set Method

**Slide 7 — The Level-Set Method.**
Represent the surface implicitly as the zero iso-contour of a signed-distance function φ. Why
implicit: handles topological changes (merging/pinch-off), no mesh tangling, normals/curvature come
for free from ∇φ. Narrow-band efficiency. Contrast briefly with explicit surface meshes.

**Slide 8 — Moving the Surface (Advection).**
The level-set advection equation φ_t + V|∇φ| = 0; V is the surface velocity from the model.
Numerical scheme used here (Lax–Friedrichs, 2nd order). Note the ALP specialization: each pulse
advects for one normalized time unit and the cycles-per-pulse factor scales the velocity.

## Part IV — Transport: Ray Tracing

**Slide 9 — Why Ray Tracing for Flux.**
Reactant arrival at a surface point is a line-of-sight / visibility problem with re-emission.
Monte Carlo ray tracing samples this: launch rays from a source plane, follow them through
reflections, and tally where they deposit. Why MC vs analytic: arbitrary geometry, shadowing,
re-emission all handled naturally.

**Slide 10 — Particles & Surface Interaction in the Tracer.**
Per ray: on collision, deposit weight onto the hit element; on reflection, survive with a sticking
probability and re-emit (diffuse). Here sticking is **coverage-coupled**: `S_eff = beta·(1 − phi)`
(salt coverage reduces sticking; mask = 0). Show the two species — neutral (NH3) and etchant (HF) —
as two parameter sets of the *same* behaviour.

**Slide 11 — Flux Normalization (Source Area).**
The estimator: `flux = Σ(ray weights) · sourceArea / (numTotalRays · elementArea)`. Walk through
each factor: `sourceArea/numTotalRays` = source each ray represents (removes ray-count & domain-size
dependence); `/elementArea` = per-unit-area density (removes mesh dependence). Key message: the
output is a **unit-source geometric flux** (≈1 open field, →0 deep), identical for both particles —
**geometry only, no physics yet.**

## Part V — Surface Interactions We Model

**Slide 12 — From Geometry to Chemistry.**
The hand-off: `concentration = geometricFlux × incomingConcentration`. This is where the physical
asymmetry between HF and NH3 (partial pressures) enters — *not* in the ray tracer. Clarify the clean
separation of concerns: ray tracer = geometry, surface model = chemistry.

**Slide 13 — Surface Interaction 1: Salt Formation.**
Series-resistance picture: a surface-reaction resistance plus a diffusion (interface) resistance,
both fed by HF and NH3 concentrations. `totalRate` = sum of resistances; salt thickness grows as
`weightDensity·packing/totalRate·dt`. This is the deposition half of the cycle.

**Slide 14 — Surface Interaction 2: Self-Limiting Coverage.**
The diffusion resistance ∝ thickness² → growth chokes as the salt thickens (the ALD self-limiting
mechanism). Coverage as a smooth `tanh` activation around a critical height. Show how coverage then
feeds back into sticking (Slide 10) — closing the loop.

**Slide 15 — Surface Interaction 3: Direct Etch & Surface Velocity.**
Direct etch on *uncovered* surface, HF only, ∝ (1 − coverage). Final surface displacement combines
the salt-thickness term and the direct-etch term (with material-dependent scaling for SiO2 vs
Si3N4). This displacement is the velocity V handed back to the level-set advection (Slide 8).

## Part VI — Numerical Robustness

**Slide 16 — The Concentration Singularity.**
Concentration sits in denominators of the resistance terms. In deep/shadowed points flux → 0 (and
flux smoothing can go slightly negative), so denominators → 0/negative → `inf` output pollution or
a near-zero `totalRate` that makes the thickness update blow up or go negative. Show a "before"
picture (inf at trench bottom).

**Slide 17 — The Guard (and what it does *not* change).**
Physical limit as concentration→0⁺ is zero growth and zero etch. Reproduce it by flooring the
concentration at machine epsilon at formation. Stress: activates only at concentration ≤ 0, leaves
all positive values bit-identical — **no physics or scales changed**, purely numerical.

## Part VII — Results & Closing

**Slide 18 — Results.**
Example structures from the driver (plane / trench / hole / stack), evolving profiles, and the
self-limiting signature. Optionally an after-guard picture showing finite values at the feature
bottom.

**Slide 19 — Limitations & Future Work.**
Calibration coupling (concentration scales both growth and direct etch — calibrate via D0/critical
height); purge step not yet implemented; the two identical particle classes could be consolidated;
GPU parity.

**Slide 20 — Summary & Takeaways.**
The three pillars (level set + ray tracing + surface model), the clean geometry/physics separation,
and the robustness fix. One-line message: "geometry from ray tracing, physics from the surface
model, stability from a tiny guard — no physics touched."

### Optional backup slides
- Derivation of the source-area normalization factor.
- Stoichiometry of the AFS salt and the 6:2 coefficients.
- The level-set narrow-band / re-distancing details.
- GPU callable structure (single shared callable for both particles).
