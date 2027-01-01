# NuQu — Project Context

Deep context for the NuQu project. Loaded on demand (not every conversation). For standing rules and commands, see `CLAUDE.md`.

## ⛔ RETIRED DATA — all pre-vertex-fix data is inadmissible (2026-08-18)

**Every result generated before the nucleon spin-isospin vertex fix (commit `9404fac`, 2026-08-18)
is RETIRED and must NOT feed any plot, table, or paper number.** A vertex bug doubled the real
channels and cancelled the imaginary τ_y / σ_y·τ_y channels to zero, corrupting *everything touching
H_AV or H_WT* — all classical energies/frames/binding, all λ/T-count/runtime, all cutoff studies.
The static-only sector was clean, but no dynamical-coupling result survives. **When making plots
with Codex or me: use ONLY data regenerated on/after the Phase-R runs** (corrected H, manifest-
versioned). See `REMEDIATION_PLAN.md` (paper-first, reframed 2026-08-19) and
`data/00_RETIRED_PRE_VERTEX_FIX.md`. If a data file predates 2026-08-18, treat it as inadmissible.

## The reference paper
- Watson, Bringewatt, Shaw, Childs, Gorshkov, Davoudi, *"Quantum Algorithms for Simulating Nuclear Effective Field Theories"* — arXiv:2312.05344 (2023/2025). Local PDF at `claude/Watson2025.pdf`.
- Watson et al. estimate fault-tolerant resources for several nuclear EFTs (pionless, one-pion-exchange / static-pion, dynamical-pion) using **Trotterization** for `e^{iHt}`. Pionless is cheapest; **dynamical pion is by far the most expensive**, and that is the regime this project targets.
- Specific results from Watson reused here:
  - **Lemma 5** → field-cutoff and qubit-count formulas (Eqs. 75–78) for the bosonic pion encoding: `pi_max`, `Pi_max`, `n_b = ceil(log2(...))`. Implemented in `src_PI/hamiltonians/core/EFTParameters.py::calculate_dynamic_cutoffs`.
  - **Lemma 23** → Trotter step T-cost: `g(L,n_b) * (1.15 log10(2 g/δ) + 9.2)` with `g = (45 n_b² + 114 n_b + 76) L³`. Implemented in `src_PI/trotter_theory/trotter_theory.py`.
  - **Lemma 78** → WT–WT commutator bound (used for nested-commutator Trotter error estimates).
- Physical inputs (Table I/IV of Watson) are encoded in `EFTParameters.get_physical_parameters` — `M_N=938`, `m_pi=135`, `f_pi=93`, `g_A=1.26`, `a_L=2.2 fm`, contact terms `C=-51.94`, `C_I=1.73` MeV.

## What this project does differently
- Replaces Trotterization with **Qubitization** (block-encoded walk operator + QPE) using `pyLIQTR`. Initial finding: Qubitization gives **lower T-counts** than Trotterization at the same accuracy — that's the headline result so far and the motivation for the publication push.
- The Hamiltonian is **split-oracle**: position-basis terms (`H_pos`: free pion mass + gradient + axial-vector + Weinberg–Tomozawa + static nucleon hopping/contacts) and momentum-basis terms (`H_mom`: pion conjugate-momentum kinetic) are encoded as separate walks. They run sequentially on the same hardware, so the peak logical-qubit count is `max(pos_walk_qubits, mom_walk_qubits)` (T/Clifford gate counts, by contrast, are summed across the two walks). Each walk step also requires a QFT/IQFT pair to swap bases — counted in `calculate_qft_cost`.
- Qubits per site: `4 + 3*n_b` (4 nucleon modes from spin × isospin, plus 3 pion species × `n_b` bits each). Total qubits: `L^dim * (4 + 3 n_b)`.

## Key code map
- `run_nucleon_sweep.py` — top-level sweep over nucleon number `A` (dense 1–10, sparse 20–100) at fixed `L` (default 2; "crank to 10 for paper-grade HPC"). Calls `evaluate_resources` and dumps JSON via `save_sweep_data`.
- `plot_sweep_data.py` — loaders + plotters: single-L T-counts/Λ/runtime, qubitization-vs-Trotter total cost vs A, total cost vs L for chosen A. All plots saved under `data/<date>/`.
- `src_PI/hamiltonians/`
  - `ConstructEFT.py` — assembles `H_pos` and `H_mom` (Jordan–Wigner on the static fermion sector).
  - `core/pion_basis/{amplitude,fock,fock_native}.py` — the dynamical-pion terms (`H_pion_free`, `H_axial_vector` (H_AV), `H_WT_Logic` (Weinberg–Tomozawa)), now split by pion basis. (Was the single `core/DynamicalPion.py`, removed in the basis refactor; `amplitude.py` = the Watson binary-field path, `fock.py`/`fock_native.py` = the occupation-number path.)
  - `core/StaticTerms.py` — nucleon hopping + on-site + contact (`HC`, `HCI2`).
  - `core/Operators.py` — `Pi_Squared`, `Gradient_Squared`, `Momentum_Squared`, `Nucleon_Transition_JW`.
  - `core/EFTParameters.py` — physical constants, dynamic cutoffs, `T_cross` time scale.
  - `Lattice1D/` — older 1D-only implementations; treat as legacy reference.
- `src_PI/estimation/`
  - `EstimateResources.py` — orchestrator: build → normalize → pyLIQTR analysis → QFT overhead → package metrics.
  - `NormalizeHamiltonians.py` — strips identity terms (tracked as classical shift), divides by `Δ = safety * Λ` (default `safety_factor=2.5`) so eigenvalues fit in [0, 0.5] for QPE.
  - `estimators.py` — `run_qubitization_analysis`: builds two `PauliLCU` block encodings, two `QubitizedWalkOperator`s, calls `pyLIQTR.utils.resource_analysis.estimate_resources` on each, and sums.
  - `instances.py` — `MyCustomHamiltonian` adapter from OpenFermion `QubitOperator` to pyLIQTR `ProblemInstance`.
- `src_PI/trotter_theory/` — Watson Trotter-cost formulas for the comparison curves in the plots.
- `src_PI/utils/`
  - `LatticeGeometry.py` — flat-index ↔ coordinates, OBC neighbors, qubit index mapping (`site_to_nucleon_qubit`, `site_to_pion_qubit`).
  - `utils.py` — Pauli matrices, chiral coefficients, `P/Q` and `P'/Q'` encoding params (Watson Eq 29/32–33).
  - `DataIO.py` — JSON dump to `data/<YYYY-MM-DD>/sweep_L{L}_{dim}D_<HHMMSS>.json`.

## Conventions
- Boundary conditions: **Open** (OBC). `get_neighbors` and the gradient terms enforce `coords[d] < L-1` for forward derivatives.
- Energy unit throughout: **MeV**. Length conversions via `hc = 197.327 MeV·fm`.
- Data files are date-stamped under `data/`; raw outputs are gitignored (only `data/.gitkeep` is tracked).

## Bosonic cutoff parameters: π_max, Π_max, δπ, n_b
The Watson bosonic encoding has **two physically meaningful parameters and two derived ones**, despite four numbers appearing in the code (`pi_max`, `Pi_max`, `delta_pi`, `n_b`). Knowing which are independent and which are derived matters when choosing or auditing cutoffs.

### Structural relations (Watson §II.C.2.a, Eqs. 28–33)
- Eq. 28: `n_b = log₂(2·π_max/δπ + 1)` → grid relation: `δπ = 2·π_max/(2^{n_b} − 1)`
- Eq. 32: `Π_max = π / (a_L³ · δπ)` → FFT/Nyquist relation: `Π_max ∝ 1/δπ`
- Combined (Eq. 78): `n_b = log₂(2·a_L³·π_max·Π_max/π + 1)`

So once you pick `π_max` and `Π_max`, both `δπ` and `n_b` are determined. **The two free parameters are (π_max, Π_max)**, not (π_max, δπ, n_b).

### What Lemma 5 actually fixes
Lemma 5 gives **two independent lower bounds** (one per parameter), derived from Watson Appendix D's Chebyshev-style energy-bound argument:
- Eq. 75: `π_max ≥ π_max_bound` (controls field-amplitude aliasing for states with `⟨H⟩ ≤ E_bound`)
- Eq. 76: `Π_max ≥ Π_max_bound` (controls conjugate-field aliasing)

`δπ` does not get a separate error bound in App. D — once `(π_max, Π_max)` are chosen, the FFT is exact and `δπ` is determined.

### The integer-ceiling slack and how to use it
Watson p. 26 explicitly notes: "since `n_b` is the number of qubits, it must be an integer. In practice we do not exactly substitute the bounds for `π_max` and `Π_max` into Eq. (78). Rather, we choose the nearest cutoffs above these bounds to ensure `n_b` is an integer."

Current code (`EFTParameters.calculate_dynamic_cutoffs`) returns `pi_max = π_max_bound` and `Pi_max = Π_max_bound` exactly, then `n_b = ceil(log₂(...))`. Because `n_b` is rounded up, the *effective* `Π_max` used downstream — computed from `δπ = 2·π_max/(2^{n_b}−1)` and `Π_max = π/(a_L³·δπ)` — is generally **larger than the Eq. 76 bound**. The slack is silently absorbed into `Π_max`.

### Why this matters for Λ
Λ has contributions roughly `Λ ≈ c_π · π_max² + c_Π · Π_max² + (small cross terms)`. Under the constraint `π_max · Π_max = const` (set by the chosen integer `n_b`), the Lagrangian optimum is `c_π · π_max² = c_Π · Π_max²` (the two contributions equal).

The Λ audit at L=2, dim=3, A=2 measured **c_Π · Π_max² = 73.25%** of Λ and `c_π · π_max² = 26.69%`. The current implicit allocation (slack absorbed into `Π_max`) makes Π² *larger*, going the **wrong direction**. The optimum at this parameter point is `π_max → 1.29·π_max_bound`, `Π_max → 0.78·Π_max_effective` (still above the Eq. 76 bound), giving roughly **~12% Λ reduction** for free.

(The 73/27 ratio drifts with (A, L) since `π_max²`'s T2/T3 pieces grow like `A`; the optimum shifts but the *principle* — re-allocate slack to equalize contributions — is constant.)

### Bottom line for code authors
- `(π_max, Π_max)` are the meaningful dials. `δπ` and `n_b` are derived.
- Macridin/Klco-Savage's NS prescription replaces Lemma 5's energy-bound `(π_max_bound, Π_max_bound)` with NS-optimal bounds tied to a boson-number cutoff. See `claude/research/bosonic-encodings/01_two_readings_oscillator_basis.md` for the three-reading taxonomy (B = NS-optimal cutoff in field-amplitude register, A = occupation-number register, C = basis-adapted compression on top of B via displaced HO or variational basis à la Li 2023). **Reading B is now implemented** as `calculate_ns_cutoffs` (selected via `config.cutoff_method='ns'`); see Live state.
- The slack-reallocation Λ reduction is independent of those three readings and available *now* — it's a tweak inside `calculate_dynamic_cutoffs`, not a new derivation.

## Known issues / TODOs the user has flagged
- `utils.py` has a TODO block about generalizing strides/PBC, but the dimension-agnostic helpers in `LatticeGeometry.py` already cover most of it; the `_1D` helpers in `utils.py` are legacy duplicates.

## Resolved
- *Logical-qubit count not saving properly* (fixed): two bugs — `EstimateResources.py` was reading the pyLIQTR key as `'Logicalqubits'` while pyLIQTR returns `'LogicalQubits'`; and the `combined // 2` halving was wrong. `estimators.run_qubitization_analysis` now returns `LogicalQubits = max(pos, mom)`; `evaluate_resources` exposes `Logical_Qubits`. **Update (basis refactor):** the per-walk diagnostics are no longer the hardcoded `Pos_/Mom_Walk_Logical_Qubits` fields — they're now a generic **`Per_Sub_Walk`** list of `{name, T, Clifford, LogicalQubits, alpha}` dicts (name = `'H_pos'`/`'H_mom'` for the amplitude basis, `'fock'` for the native path), so any number of sub-walks is handled. Verified by `tests/test_logical_qubits.py` (reads `Per_Sub_Walk`; L=2, dim=2, A=1: pos=245, mom=241, reported=245).

## Live state
- Venv: Python 3.10.11, `pip install -r requirements.txt` clean. `pypdf` installed in the venv for Claude's use (read `claude/Watson2025.pdf` via `from pypdf import PdfReader` — 120 pages).
- `tests/` directory exists with `test_logical_qubits.py`. Run from project root: `python -m tests.test_logical_qubits`.
- `claude/research/VC Encoding/` exists with 9 PDFs and a synthesis `00_literature_review.md` (Verstraete–Cirac and successors). Headline conclusions: VC primarily helps the static-nucleon hopping operator (currently O(L) JW string under the existing implementation); 3D VC adds ≈3× qubits but gives O(1) Pauli weight for nearest-neighbor terms. A useful next deliverable would be a JW-vs-VC comparison run through the existing pyLIQTR pipeline.
- `claude/research/lambda audit/` exists with `00_lambda_analysis.md`. Headline: the LCU Λ values (10⁹–10¹³ MeV) are NOT a bug — they're driven >99.9% by the bosonic free-pion sector (`m_π² π²` and `Π²`), where Λ ~ N_sites × pi_max². The fermion sector is ~ppm of total. Switching units doesn't help (Λ/ΔE is dimensionless). **`E_bound` is *not* a meaningful dial** (the contact and chiral-coupling pieces of `pi_max²` dwarf any reasonable `E_bound` choice — < 1% impact). The only cheap Λ-reduction lever is loosening `epsilon_cut` (currently 0.1; Λ ∝ 1/eps). Bigger structural win would be a Galerkin / oscillator pion encoding (replaces Λ ~ cutoff² with Λ ~ ω · N_basis). Quantum-chemistry's small Λ comes from absence of bosonic fields and from low-rank factorizations (DF/THC) that don't transplant directly to digital binary boson encodings.
- **Energy convention in the EFT (clarified on follow-up):** the EFT Hamiltonian is non-relativistic and rest-mass-stripped, so `⟨H⟩ = 0` corresponds to A free nucleons at zero momentum with no pion excitations. Ground-state eigenvalues are therefore `≈ −BE` for bound nuclei (modulo EFT-truncation and lattice-spacing error). The `E_bound` parameter in Lemma 5 is an upper bound on `⟨ψ|H|ψ⟩` for states the cutoff must represent, *not* a value of any eigenvalue — these are different energies that share the word "bound."
- **Path B / Reading B (NS-optimal amplitude cutoff) implemented.** New `cutoff_method` axis on `Config` ('energy_bound' default = Watson Lemma 5; 'ns' = Nyquist-Shannon). `EFTParameters.calculate_ns_cutoffs` sets `pi_max=√(π·2^n_b/(2·a_L^d·ω_0))`, `Pi_max=√(π·2^n_b·ω_0/(2·a_L^d))` (Macridin Eq. 87, field-theory units; ω_0=m_0=m_π), with `N_b=2^n_q` from the shared `estimate_boson_cutoff` (renamed from `calculate_fock_cutoff`) and `n_b=⌈log₂(2N_b)⌉=n_q+1`. Same amplitude register + operators + split-oracle/QFT as energy_bound — only the windows change. `get_Pp_Qp` now takes `dim` (default 3) and uses `a_L**dim`; the matching ratio `Pi_max/pi_max=ω_0` falls out of the existing conjugate grid automatically (realized `Pi_max` = NS `Pi_max`·(2^n_b−1)/2^n_b, one grid cell). Verified by `tests/test_ns_cutoffs.py`. **A/B at L=2,d=3,A=1:** energy_bound (n_b=19, 502 logical qubits, Λ=3.96e9) vs NS (n_b=6, 189 logical qubits, Λ=6.47e5) — ~2.7× qubits, **~6100× Λ** (the projected "~10×" was the naive (20/6)²; at low A nothing floors the bosonic collapse, so the realized cut is far larger — expect it to shrink at high A as the contact floor (∝A) and the heuristic's A-growth of N_b kick in). Plotting (`plot_sweep_data.py`) now keys color/label on a basis+cutoff "series" so amplitude/energy_bound vs amplitude/ns vs fock are distinguishable.
- **Lambda audit v2 (2026-06-10):** `claude/research/lambda audit/01_lambda_audit_v2_basis_encoder.md` + reproducible `checks_v2.py`. Compares the three live paths at L=2,d=3 (A∈{1,2,10}). Headline: NS-amplitude and Fock/sparse each cut **Λ by ~6,600–7,200×** vs energy_bound (A=2: 8.35e9 → 1.25e6 NS / 1.16e6 Fock), and since `N_walk = √2π·Λ/ΔE`, that's the same factor off the QPE step count → QPE-total-T drops ~9.7e16 → ~1.1–1.5e13. **Per-walk-step T is comparable across all three (~2–5e6 T)** — the entire win is in Λ/N_walk, not a cheaper walk (Fock/sparse is even slightly pricier per step). Where Λ lives *flips*: free-pion bosonic collapses, so the chiral sector becomes visible — NS: H_AV 4–11%; Fock/sparse: mixed H_AV+H_WT 34–37% (was 0.06% in v1). Where Fock T/walk lives: ~58% boson-monomial SELECT (free-pion gradient²) + ~41% mixed-chiral Gilyén products + <1% fermion; atom = single-mode (â+â†) BCK, cost grows with n_b. **L⁶ wall gone:** at fixed n_b, Λ ~ #sites ~ L³ (Fock L=2→8 sweep: 64× sites → 89× Λ). Caveat: sparse T is an analytical upper bound (boson) / lower bound (fermion <1%); n_q is still the generous heuristic (Tong bound = open homework), inherited by both new paths so the comparison stays fair.
- **Tong boson-cutoff wired + PT2 C++ port (2026-07-08).** Two classical-pipeline additions:
  - `estimate_boson_cutoff` gains a `boson_cutoff_method` axis on `Config` ('heuristic' default = the log2(1+A) starter formula; 'tong' = rigorous Tong-2022 bound via `classical/trimci/tong_bound.py::cutoff_predictions`, returning the certified `max(n_b_eng, n_b_spec1)`). At L=2/3, d=3 the 'tong' cutoff is **n_q=5, A-independent** (vs heuristic growing to 11 at A=100) — the nb/N_f study confirms n_b=4–5 safe. Threaded through the sweep dispatcher and forwarded into the NS-amplitude register (n_b=n_q+1). Test: `tests/test_tong_cutoff.py`. The amplitude 'energy_bound' (Lemma 5) path ignores it. Full Theorem-6 prefactor still open homework (CLAUDE.md).
  - EN-PT2 pass-1 (the `connections` sweep + diagonal H_aa) ported to C++ (`MixedProvider.pt2_accumulate` in `backend_fork/`, via `backend.cpp_pt2_external`), auto-detected by `epstein_nesbet_pt2(use_cpp=None)` with the pure-Python path kept as fallback + reference. **17× (229 terms) → 47× (1265) → 57× (4897, L=3 d=3)** on pass-1, bit-identical dE_PT2 (≤1e-13) — unblocks PT2 at L≥4 / larger cores. Test: `classical/trimci/backend_fork/test_pt2_cpp.py`.
- **Extensivity-trap mitigation, Phase A + B (2026-07-09).** Classical (TrimCI) side, groundwork for the headline dets-vs-L exponent. (A) Size-intensive accuracy is now first-class: `extrapolation.report_energies(sites=...)` emits the per-site mirror of every headline number, and `run_cpp.l_scaling_sweep(gate=...)` switches the convergence gate between size-extensive-normalized relative (`|dE|/|E|`) and size-intensive per-site (`|dE|/sites` MeV/site) — both drops always recorded. (B) `run_cpp.converged_reference(L)` builds a per-L reference `E_inf(L)±σ` (independent core ladder → EN-PT2 → SHCI/PT2 + power-law extrapolation) and decides, per accuracy target eps, whether E_inf is pinned tightly enough to define a fixed-eps N* (a "point": validated vs exact, or σ/site and extrapolator-agreement both < fractions of eps) or only a "bound". Validated: L=2 d=1 pins as a point vs Lanczos ((extrap−exact)/site=−0.0007 MeV/site); L=2 d=3 from small cores correctly reports BOUND (extrapolators disagree 1.36 MeV/site). CLI `--mode reference`. Tests [35][36]; details in `classical/trimci/TODO.md` (2026-07-09).
- **Extensivity-trap Phase C (2026-07-09) — the dets-vs-L exponent.** `run_cpp.dets_vs_L_at_fixed_accuracy` measures N*(L; eps) = determinants to reach a fixed per-site accuracy eps of the per-L reference, then contrasts an exponential-in-volume vs polynomial-in-volume fit (γ = the paper's central number). Honest by construction: `_extract_nstar` brackets N* on a stability criterion (guards a bursty fluke pass), reference σ is propagated into N*, and a point counts only if the reference is pinned AND N* is bracketed — else it's a logged bound (▲/▼), never a silent drop. Adaptive wall-clock-bounded ladder; plot `plot_dets_vs_L` (log-lin + log-log panels); driver `misc/run_dets_vs_L.py`; test [37]. **Laptop L=2–4 dilute run (dim=3, cores→16k, 59.5 min): every (L,eps) is a LOWER BOUND — nothing pins** (E_var+PT2 still 3.4–4.7 MeV/site from E_inf at the top core; extrapolators disagree ~1–12 MeV/site) ⇒ the trustworthy exponent needs HPC (quantified). Salvageable size-intensive result: at fixed core=4000 the per-site PT2 correction grows −2.09→−6.50→−9.51 MeV/site for L=2→3→4 — the extensivity trap made visible. Fixed-filling companion + HPC push are next. See `classical/trimci/TODO.md` (2026-07-09 Phase C).
- **Extensivity-trap Phase D (2026-07-10) — honesty & robustness guards.** New `classical/trimci/robustness.py` (pure): `ladder_monotonicity` (flags a bursty energy rise as core grows), `pt2_memory_report` (tracks EN-PT2 external-space `n_ext`, fires a semistochastic-PT2 trigger past a budget — deterministic PT2 sums the full connected space exactly, which doesn't scale forever), `scatter_stats`; wired into `converged_reference` / `dets_vs_L` outputs, plus an auto-computed extensivity signal (dE_PT2/site vs L at a fixed core). New `run_cpp.seed_robustness` (CLI `--mode seed_robustness`) re-solves the same (L,core) across independent base seeds (no warm starts) to measure ensemble scatter. **KEY FINDING: the n_runs=4 ensemble is SEED-FRAGILE at laptop cores** — L=2 d=3 core=2000 spans 6.8 MeV/site (54 MeV) across seeds, while the single-seed ladders all look monotone — so Phase-C rungs carry ~7 MeV/site seed uncertainty on top of the extrapolation uncertainty (compounds the "needs HPC / more ensemble runs" verdict). The reference-is-extrapolated circularity + the L=2 d=1-vs-exact standing validation are documented in the module docstring. Test [38]. Stretch (flagged, not built): a DMRG/`block2` independent cross-check at one 3D point. See `classical/trimci/TODO.md` (2026-07-10 Phase D).
- **Classical-baseline rule-out campaign, lit-review phase done (2026-07-10).** New `claude/research/classical_baselines/` (gitignored) with a top-level `00_overview.md` synthesis + four sub-reviews (`afqmc_sign_problem/`, `tensor_networks/`, `coupled_cluster/`, `other_methods/`), ~49 PDFs total. Goal: establish "selected CI (TrimCI) is the least-bad classical option for this model." **Verdicts:** AFQMC/DQMC **ruled out** — sign-problematic *even at A=Z* (the σ⊗τ off-diagonal transition vertex breaks the det_↑·det_↓ factorization that makes Holstein/SSH sign-free; WT is imaginary-antisymmetric; mitigations trade the variance wall for uncontrolled bias). DMRG/MPS **ruled out** in 3D (χ~q^(L²); boson local dim 16·N_f³ compounds; wall between L=2 feasible and L=3–4 impossible), **niche** as an L=2³ cross-check. Coupled cluster **niche/weak-coupling only** (single-ref CC → non-real energies in the strong-attractive-contact limit; accurate only where sCI is trivially cheap). **NQS is the one live threat (HIGH)** — closest structural match (Mahajan–Robinson–Lee–Reichman 2024 e-ph NQS) but nobody has built nuclear-fermion ⊗ pion-Fock NQS, and it degrades in the strong-SSH regime H_AV sits in; must be tested (could flip the baseline). Demo campaign (proposals only, not yet built): **D-CC** (pyscf CCSD(T) via fermionized FCIDUMP, coupling-scale sweep), **D-AFQMC-sign** (⟨s⟩ vs β histogram), **D-DMRG** (block2 ladder L=2→4, P3=2³ doubles as the independent 3D cross-check from Phase D), **D-NQS** (NetKet, the baseline-flip test). See `00_overview.md` for the verdict table + full campaign.
- **Tier-1 rule-out demos built (2026-07-10).** New `classical/baselines/` module + tests, implementing the two cheapest campaign items (details: `claude/research/classical_baselines/01_tier1_results.md`). Uses **pyscf** (installed into `.venv` via `VIRTUAL_ENV=.venv uv pip install pyscf` — Claude-side tooling, deliberately kept out of `requirements.txt`). (1) **D-CC** (`cc_reduction.py`, `tests/test_cc_reduction.py`): CCSD/CCSD(T) on the CC-friendliest fermionic reduction (pion frozen out → a 2-body spin-independent 4-component Hubbard-like H; validated pyscf-FCI==OpenFermion to <1e-6, and excitation spectrum == the project's own static-nucleon sector). At physical contact `s=1` the RHF reference is internally unstable, RHF-CCSD fails to converge (d=3) and is non-variational (E_CCSD < E_FCI by 58 MeV at s=2), UHF-CCSD diverges; FCI (the selected-CI target) exact throughout → CC ruled out except at trivially-weak coupling. (2) **D-AFQMC-sign** (`sign_structure.py`, `tests/test_sign_structure.py`): exact term-resolved sign diagnostics on the full mixed H. **H_WT is exactly the source of a phase problem** — 16% of off-diagonal elements complex, EXACTLY 0% with H_WT off (test-asserted), robust 11–16% across sizes; **H_AV (Yukawa) drives the worldline Δ_sign** (>0, extensive in L: /site 0.0129→0.0148 for L=2→3), ⟨s⟩(β) decays exponentially. Honest wrinkle: A=4 (L=2 1D) is an accidentally sign-free filling (Δ_sign≈0, phase fraction still 13%) — mirrors the SU(4)-protected-point story. Both confirm the lit-review verdicts. Remaining campaign items (not built): D-DMRG (block2, doubles as 3D cross-check) and D-NQS (the baseline-flip test).
- **D-DMRG built + a load-bearing cross-check finding (2026-07-10).** `classical/baselines/dmrg_entanglement.py` (exact bond-dim lower bound) + `dmrg_block2.py` (actual DMRG via **block2**, installed `VIRTUAL_ENV=.venv uv pip install block2`), `tests/test_dmrg.py` (2/2). Details: `claude/research/classical_baselines/02_dmrg_results.md`. The block2 adapter is a custom mixed fermion-boson **complex** MPO (site→4 fermion + 3 pion modes; `U1Fermi` symmetry, `SAny|CPX`; unique scratch under `data/.block2_scratch/`), **validated vs Lanczos to 7.8e-12 (L=2 1D), 1.2e-3 (L=3 1D)**. DMRG wall confirmed: χ needed ~doubles per added dimension, wall-time 2.7→10.5→94 s for L=2 1D→2D→3D; exact entanglement χ*(1e-6)=43→252 for a 1D→2D cut, flat in 1D. **KEY FINDING — the L=2³ cross-check (out of exact Lanczos reach) exposed a real TrimCI ensemble problem:** block2 DMRG (E=2246.1, converged) vs TrimCI selected CI — with the DEFAULT small ensemble (n_runs≤6) TrimCI is **basin-trapped at 2402 MeV (~20 MeV/site high) and does NOT improve from 4k→30k dets**; raising to **n_runs≥16** escapes to 2268.5 (2.8 MeV/site from block2, seed-robust). So the cross-check both *validates* TrimCI at 3D AND says **use n_runs≥16 for the HPC runs** (ensemble breadth > raw det count here; compounds the Phase-D seed-fragility note). DMRG verdict stands: ruled out for production L≥3 (χ~e^{L²} wall), niche as the small-L cross-check — which just earned its keep. Remaining campaign item: D-NQS (the baseline-flip test).
- **D-NQS built — the baseline-flip test; it does NOT flip (2026-07-10).** `classical/baselines/nqs_netket.py` + `tests/test_nqs.py` (2/2). Details: `claude/research/classical_baselines/03_nqs_results.md`. Uses **NetKet 3.17** (`VIRTUAL_ENV=.venv uv pip install netket`). Our exact mixed H is wired into NetKet as a custom `DiscreteOperator` wrapping the project's `connections` oracle (same H as block2/TrimCI/Lanczos) — **validated: NetKet exact-diag == Lanczos to 3.4e-13**. Findings: (1) off-the-shelf NQS (RBM α=2/4/8, RBMModPhase, MLP; FullSum exact-expectation VMC + SR) **stalls ~11 MeV (2.8–5.5 MeV/site) above the ground state at L=2 1D** — more params don't help, α=16 unstable — while TrimCI matches Lanczos to 0.017 MeV there. (2) A controlled toggle shows the gap **persists with pion coupling off**, so it's NOT the σ⊗τ sign structure (unlike AFQMC/CC) — it's plain mixed-Fock representation/optimization difficulty. (3) At L=2 3D the instantiation is blocked by sampler engineering (`MetropolisLocal` breaks A-conservation → samples ~16 fermions not 2; `HamiltonianRule` needs a JAX-native oracle, hangs with our Python one). **Verdict: NQS doesn't beat selected CI today; a competitive instantiation (backflow/Jastrow + JAX-native oracle + constrained sampler) is the unbuilt engineering barrier the survey named.** THE CLASSICAL-BASELINE RULE-OUT CAMPAIGN IS COMPLETE — all four families (CC, QMC-sign, DMRG, NQS) ruled out with runnable evidence; selected CI (TrimCI) confirmed least-bad, provided it's run with n_runs≥16 (per the D-DMRG cross-check).
- **Frame-crossover campaign + LF-scan speedup (2026-08-03/04).** Classical (TrimCI) HPC, `independent` mode (fit frame once, grow frozen). (1) **Speedup (commit 7fcbf01):** `frame.optimize_displacement` (the LF frame fit) was a serial 17-scale × n_runs-ensemble scan capped at n_runs workers; flattened to one fork pool over all (scale, seed) tasks (single-run each, no nested fork), ensemble-best = per-scale min over seeds ⇒ **bit-identical** to serial (test `tests/test_lf_scan_parallel.py`), 2.28× at 4 cpus and scales with cpus; frame-fit campaigns bumped to `request_cpus=8`. Also fixed `submit_special.sh` dir-collision (LABEL+pid in campaign id). (2) **Deep L=3 → 128k (cluster 290368, 24/24 done, ~19–46 GB):** `gaussian+lf` (squeeze∘projector-LF) wins at **every** filling and the advantage **grows with filling** — dE_vs_bare = **−582 / −741 / −926 MeV** at fill 0.5/1.0/2.0 (A=14/27/54); the two frames are **synergistic** at high filling (combined > squeeze+LF separately, strongest at half-filling); mean boson occ drops 0.022→0.012. Half-filling (A=54), previously unresolved, is now pinned. (3) **L=4 smoke → 16k (cluster 290369, 4/4 done, ~14–20 GB):** the ordering **holds at L=4** (gaussian+lf best, gaussian ≫ lf), and L=4 is tractable (192G was overkill). (4) **N_f cutoff (nf_nb1 N_f=2 vs nf_nb2 N_f=4, L=3):** bare-basis N_f=2 badly truncated (+230–270 MeV); **framed-basis N_f=2 within ~60–130 MeV and lower at fixed core** — near-vacuum framed occupation makes a 1-bit boson register nearly sufficient (fixed-core read; converged-E∞ confirmation is follow-up). (5) **Isospectrality (cluster 290360, L=2 → 1M):** framed E sits below bare (faster convergence, expected); `gaussian+lf` tracks `gaussian` within a few–tens of MeV — **no red flag**, LF isospectral within convergence noise (a common E∞ reference would certify). Data + analysis under `data/classical/hpc/2026-08-04/` (gitignored). **Next: L=4 full grid** (`L4grid`: frames {bare,gaussian,lf,gaussian+lf} × fill {0.1,0.25,0.5,1.0} = A 6/16/32/64 × 2 seeds → 64k, 128G, 32 shards via `submit_special.sh`); L=4 half-filling (A=128) is a separate sized probe.
- **TrimCI workflow-fidelity fix — faithful Phase-1 co-evolution (2026-08-19).** Audited our 3-phase runner (`three_phase_growing_run`) against TrimCI's own recommended workflow (`TrimCI_skill.py`/`run_expansion.py` in the clone + the COO paper arXiv:2605.22977, SI Tables S1–S4). Two real deviations found in the OLD Phase 1: it (a) grew by **doubling** `phase1_cores=(2000,4000,8000)` and (b) **re-fit the frame from `H_bare` with a fresh ensemble at every rung** — the "fresh random seeds per rung → spiky convergence" oversight. The reference does the opposite: Phase 1 grows **slowly (γ=1.1/round)** as a **single warm-started deterministic trajectory** (num_runs lives ONLY in Phase 0), re-optimizing the frame each round on the just-grown, carried-forward wavefunction; Phase 2 freezes the frame and doubles (γ=2.0) — which our Phase 2 already did correctly. **Fix (`classical/trimci/frame_workflow.py` + `run_cpp.py`):** new frame-STATE primitives `apply_frame`/`initial_frame_state`/`refine_frame_state` carry the whole mixed frame (squeeze r, LF displacement, COO rotation R) across γ=1.1 rounds, warm-started via `ground_state_arrays(initial_core=…)`, refining each **core-dependent** piece once per round (accept-if-better). `frame_coevolves()` gates Phase 1: analytic squeeze / Bogoliubov / bare are core-INDEPENDENT no-ops → skip straight to Phase 2 (matches the paper's logic that slow growth exists only to let the frame track the core). **New investigation — numerical r\*:** `squeeze_opt='numerical'` re-optimizes the squeeze scale by fixed-core energy each round and logs ΔE vs the analytic closed-form r\* (`optimize_squeeze_energy`); early smoke (L=2 d=1) shows optimized r\* beats analytic by only ~1e-4 MeV once warm-started ⇒ the closed-form r\* is near-optimal (verification, as intended). **Comparison switches (per CLAUDE.md discipline):** `--phase1-mode {coevolve,doubling-fresh}` keeps the old doubling+fresh arm for a direct A/B; `--squeeze-opt {analytic,numerical}`. **L-scaled ceiling** `phase2_ceiling(L)=2^(22-L)` anchored on measured walls (L=2≈1M, L=3=512k, halving per L, floored 32k), `default_ladder(L,profile)` for hpc vs laptop-smoke sizes; wired into `run_frame_shard.py` (`--profile`, `--phase1/2-max-dets`). PT2 is Phase-2-only now (Phase 1 reports E_var so the many gentle rounds stay cheap). Tests: `test_frame_coevolution` [39] (gate, warm-start growth, isospectral carry, numerical-r\* logging, γ schedule, legacy arm) + existing [27]; all 40 green. NOTE: this is a WORKFLOW/methods fix — all pre-2026-08-18 data stays retired regardless (vertex bug); the corrected co-evolution runs are the ones to (re)generate on HPC.
- **Fixed-A n_b=3 classical sweep staged (2026-09-23, `remediation/vertex-fix`).** `hpc/detsvsL/submit_nb3_Asweep.sh`: bare TrimCI at 292477's per-L settings but explicit A = 2..10 × L = 2..5 × seeds {0,1,2} (105 shards; L=2 A=8 reused from 292477), for per-A versions of `docs/presentation/classical_baseline.png`. Existing A∈[2,10] data checked: the nested/DMRG shards carry no PT2, so they can't give E∞ ± σ. This campaign is the first run in the Wick convention, so shards are now tagged `contact_convention` and the loaders shift from the tag (`results/CONVENTIONS.md` §10); `aggregate_classical_energies.load(A=...)` loads one A at a time and raises if two A share an (n_b, L) key. Test: `tests/test_nb3_Asweep_submit.py`. **L=2 pass 293959 (2026-09-24):** 3.1–5.7 h/shard, 14–22 GB, but only ~1.5 of 16 cores busy (93 of 1014 allocated CPU-h). Only A=3, 4 (and reused A=8) give E∞ ± σ; A=2, 5, 6 collapse at 256k–1024k, which leaves fewer than 3 post-collapse rungs, so they are bound only. **Seed bug:** the warm-grow Phase-0 ensemble drew inits `seed..seed+31`, so shards 0/1/2 overlapped in 30 of 32 inits. Every 293959 ladder is bit-identical across seeds, and so is 292477 at L=3 (s0 = s1 at L=2). The seed-spread robustness check has been vacuous on this pipeline. Fix: `run_frame_shard --phase0-seed-stride` (default 1000, env `NUQU_PHASE0_SEED_STRIDE`; 1 = legacy) gives each shard a disjoint init block, and seed 0 is unchanged. The A-sweep L≥3 sizing is now 4 cpus and 128G, with seed-major JobPrio. **Search levers (2026-09-24), all OFF by default; OFF is bit-identical to the validated solve (checked against HEAD on seeds 0 and 1, including E_var, dE_PT2 and n_ext):**
- `--phase0-select-core` / `NUQU_PHASE0_SELECT_CORE` grows every Phase-0 init to that core and keeps the lowest there, not at 1k.
- `--phase0-init stratified` / `NUQU_PHASE0_INIT` makes Phase-0 inits cycle evenly through the nucleon-arrangement types (site-occupancy partitions).
- `--novel-ferm-frac` and `--novel-keep-frac` (`NUQU_NOVEL_*`) reserve pool and core slots for new nucleon configurations every round, i.e. more hopping.
- `--phase0-workers` sets the fork width.

Why: at L=2 A=5, single inits grown to 16k land in discrete arrangement basins (274.7 / ~285 / 291 / ~294 / 305 MeV/site). 2 of 8 reach 274.7, below 293959's 1M bound (276.1), and the 1k energy barely predicts which. Evaluation campaign: `hpc/detsvsL/submit_search_levers.sh` (6 arms × A{2,4,5,6,9} × 3 seeds, L=2 to 128k). Defaults get decided after it. Test: `tests/test_search_levers.py`. **Lever verdict (293961, 2026-09-25).** Counting (A, seed) runs within 0.5 MeV/site of the best L=2 bound over A{2,4,5,6,9} × 3 seeds: base 5/15, novel 5/15, strat 10/15, select 14/15, stratsel 13/15. At 128k the levers beat 293959's 1M bounds (A=4: 276.9 vs 286.1; A=5: 274.3 vs 276.1). E∞ now extrapolates at every A: A=4 276.5±0.1, A=6 260.7±0.5, A=9 ≈244±2.5.

The A-sweep turns ON select-core 16000 plus stratified starts; novel stays OFF. Code defaults stay OFF, so validated paths are unchanged. L=2 is relaunched for every A: 293959 and 292477's L=2 A=8 used the old search and are superseded.

**CPU fix verified (293962).** Manifests record the real allocation (4/8/16), and E_var is bit-identical across thread counts. Deep rungs scale weakly (4→16 threads: 1.27× at L=2, 1.32–1.43× at L=3), so L≥3 asks for 8 cpus. qis gives at least 4. Forked Phase-0 workers now call `mixed_ci.set_num_threads(1)` so deep-solve doesn't oversubscribe.

**LIVE: 293963 (2026-09-25, from 8dfc973, `CAMPAIGN=20260925-084543-nb3Asweep`, 108 shards).** L=2 finished 27/27 and L=3 seed 0 finished 9/9, so the deep + forked select stage works at L=3. Out-of-memory holds: L=4 at 144G (below 292477's own 146 GB peak; failed after 6–7 h) and L=5 at 128G (8 select workers × 16k L=5 cores; failed in ~40 min). Fixed in place by `condor_qedit` of the held and idle L≥4 jobs to 192G, with L=5 at 4 select workers (the same 32 inits and the same pick), then release. The L=4 s0 A=6–10 jobs were already running at 144G and may need a qedit + release. The submit script now carries a per-L `P0W` column (commit "A-sweep L>=4 memory 192G"). **Select-stage budget bug (2026-09-26):** at 192G the L=4 jobs finished at 512k (peak 171 GB). At L=5 the 4-worker select stage took 7–9.5 h. `growing_ladder` charged that whole stage to rung 0, so the 6 h per-rung budget stopped every L=5 shard at the 1k rung, saved as done. Fix: the budget skips `0-select` rungs; the levers-off path is unchanged. The 22 remaining L=5 jobs are held pending the push, and L=5 s0 A=2–6 need a resubmit. **2026-09-28:** L=5 s0 A=2–6 were resubmitted as 294184. All finished shards are good: they reach the ladder top, have monotone rungs, are wick-tagged, use stride 1000, and have the select stage recorded. That covers L=2 27/27, L=3 27/27, L=4 8/27 and L=5 7/27. A further 13 L>=4 jobs OOM'd at 192G on transient spikes, so every held and idle L>=4 job was qedited to 256G and released. Jobs restart from scratch (there is no resume), but the result is deterministic. The last rung is worth -4.4 MeV/site (L=4) and -1.9 MeV/site (L=5) in E_var, so a 256k or 64k partial is not a finished bound. Every rung ladder doubles (L=4: 10 rungs, L=5: 8).

**Analysis fix (2026-09-28):** the E_∞ fits and the collapse split now use core-energy rungs only (`extrapolation.core_energy_ladder`).
- **Why:** the rung above the PT2 cap stores the pool energy. It faked a collapse at the top, so every 293963 L>=3 ladder had come out bound-only.
- **A/B:** the accepted datasets are bit-identical; only 293963 and the uncited 290832 change.
- **Notes:** recorded in `results/README.md` §02, `basin_collapse_and_search_note.md` and `AUDIT_RESPONSE_2026-09-05.md` item 8.
- **Manifests:** `verify_accepted_manifests` fails the same 6 classical manifests before and after, all on script/figure hashes. Re-seal is open.

**σ convention = `nuqu-2026-10`, gated (DEFAULT since 2026-10-10, user decision after the A/B; `trimci-coo` was the default 2026-10-06..10 and stays selectable, bit-identical):** `extrapolation.DEFAULT_SIGMA_CONVENTION = GATED_CONVENTION`. Per-seed fits are still the literature ones:
- **Primary:** PT2-linear (TrimCI) with bootstrap σ (COO SM S5.2).
- **Cross-check:** the R²-scan power law, with its own bootstrap σ_cc.
- **Pooled σ:** max(bootstrap, half extrapolation distance, matched-depth seed spread, and the cross-check gap where the cross-check is RESOLVED — σ_cc within the extrapolation distance; at L≥3 σ_cc is 7–145 MeV/site so it is unresolved and neither votes nor enters σ). **Gate:** post-collapse rungs; ≤ every same-operator variational bound (own seeds + `external_bounds.json`); a resolved cross-check overlapping within σ + σ_cc; seed spread ≤ σ. Otherwise bound only. See the live-state bullet below.
- **Seed spread:** reported separately.
- **Legacy:** `nuqu-2026-09` is still selectable and reproduces the accepted JSON exactly.
- **Retired:** last-doubling ΔE as an uncertainty indicator.

**Fit window + tie-break (2026-10-09, literature convention only):**
- **The change:** E∞ is fit on the last 6 post-collapse core-energy rungs (`LITERATURE_FIT_WINDOW`). The ±1-rung window shift is reported beside σ, never added.
- **Tie-break:** equal-bound seeds (within 1e-6 MeV) prefer one that extrapolates, then the lowest seed number.
- **Why:** seeds with identical tops had got different windows from the largest-drop split (squeeze L=2 A=4/8: σ ~35 MeV/site from a power-law fallback).
- **A/B over all data:** legacy is bit-identical. Under the literature convention, 59/150 cells move. The squeeze cells move ≤0.5, and A=4/8 L=2 are fixed to 275.54 / 248.02 ± 0.00. Bare L=3 moves down 0.5–1.0 MeV/site with σ 0.4–1.5. 292477 L=3 goes 314.55±0.63 → 315.44±1.00.
- **Exact A=0 pion vacuum** (multimode Bogoliubov): 304.149 / 331.461 / 344.596 MeV/site at L=2/3/4.
  - Squeeze E∞ matches to 0.01.
  - Bare L=3 E∞ is 332.73, 1.3 too high, so the bare L≥3 extrapolations are biased high.

**Full A-sweep:** `misc/make_Asweep_figures.py` → `docs/presentation/classical_baseline_{multiA,perA}.png` + `_table.md`.
- **L=2:** E∞ ± ≤0.13 MeV/site, apart from A=9 at 0.45. The cross-check agrees to ≤0.15.
- **L=3:** E∞ ± 0.3–0.6, but the power-law cross-check sits 7–10 lower.
- **L=4:** E∞ ± 0.5–0.7; the power law resolves no limit.
- **L=5:** bound only.
- **CAMPAIGN COMPLETE (2026-10-08):** 108/108 shards are done and reach the top rung. The final shard was L5 A3 s2 (294238; the network failure was resubmitted). Everything is pulled to `data/classical/2026-09-25/bare_Asweep_nb3_293963/`.

**LIVE (launched 2026-10-08): cluster 294246** (`CAMPAIGN=20261008-184336-nb3AsweepSq`, 117 shards, from 2ee6e93; smoke 294243 passed). Script: `hpc/detsvsL/submit_nb3_Asweep_squeeze.sh`.
- **Arms:** squeeze frame A=0..10 × L=2..4 × 3 seeds (99), plus bare A=0/1 refs × L=2..4 × 3 (18). L=5 is opt-in via `LS`.
- **Phase-0 starts:** 16L capped at 64 (32/48/64) in the squeeze arm; the refs keep 32, matching 293963.
- **Start records:** shards now record each start's nucleon arrangement (`rungs[0].phase0_select_starts`, output only).
- **Smoke first:** `test` mode, L=4 A=10, 64 starts.
- **Remaining ideas:** calibration, larger A and infrastructure are written up in `docs/classical/classical_next_studies_2026-10-08.md` (local).
- **COMPLETE 2026-10-13 (117/117; pulled).** With 3/3 seeds the squeeze L=4 picture holds: 8 of 11 cells bound-only, A=2/6/10 at ±0.23–0.24/site (A=10 336.22 ± 0.23). Read of 2026-10-11 (kept for the reasoning): The squeeze L=4 A-sweep landed (A=0..10, 1–2 seeds): under `nuqu-2026-10` **8 of 11 cells are bound-only** (a 0.3/site step at 64k–128k leaves 2–3 PT2 rungs; PT2-linear needs 4), A=2/6/10 report ±0.24–0.28/site on the half-distance. L=4 ladders stop at 512k with PT2 to 256k (the 512k rung is a pool rung, bound only); squeeze L=4 limits need `sizing_for_L(4)` → 1024k/512k (the 512k pool cost 119–166 GB, so ~250–350 GB) and a re-run of the L=4 arm — not launched. Squeeze L=4 A=0 bound 345.034 vs exact 344.596 (+0.44, still falling 0.09/doubling). Binding tables (`docs/presentation/2026-10-11_asweep_squeeze/`): L=2 all A with σ 0.04–0.5 MeV, L=3 σ 6–29 MeV (A × σ(E(1)) at the L=3 half-distance), L=4 bounds only.
- **Seed-sharing close-out re-runs (LAUNCHED 2026-10-08 as 294250 baseline / 294251 gate / 294252 volscaling, `SEEDS="0 1 2" NB2=1`, 95 shards):** `hpc/detsvsL/submit_seedfix_rerun.sh`. **294251 and 294252 are DONE (2026-10-11):** volume scaling with the deep L=4 pair at 512k → median Δ34/site +0.00014 (L=4), −0.00151 (L=3), +0.00019 (L=2): CONDITIONAL (retained), identical reading to the legacy study. **294250 COMPLETE 2026-10-14 (15/15; L=4 262–333 GB, 14–19 h).** Under `nuqu-2026-10` (new CLAIMS_FROZEN rows 2026-10-15, `docs/classical/classical_calibration_results_2026-10-10.md` §6): n_b=3 **L=3 279.7 ± 9.7** (seed spread — the three independent seeds give 279.7/289.4/284.4), **L=4 313.5 ± 7.4** (half-distance; seeds agree to 2.3, but bare L=4 fails the A=0 calibration so treat as a directed bound), **L=5 bound only 352.7** (128k top, 1 PT2 rung after the collapse); n_b=2 L=3 281.9 ± 2.4, L=4 316.2 ± 7.8. All 30–44/site below the legacy seed-shared ladders. **The queue is empty as of 2026-10-15.**
  **First read 2026-10-10** (`docs/classical/classical_calibration_results_2026-10-10.md`, data in `data/classical/2026-10-10/`):
  seed audit 26 cells / 0 collapsed / all stride 1000 — the defect is closed. Gate table reproduces the
  legacy one digit for digit; volscaling verdict unchanged (CONDITIONAL retained; the L=4 @512k deep pair
  is still running). Baseline: L=2 bit-identical (249.0680 at 1024k); **L=3 n_b=3 E∞ 279.7 ± 0.6 vs legacy
  315.4 ± 1.0 MeV/site (−36), bound 285.6 vs 329.4, but the three independent seeds reach 285.6 / 290.8 /
  (299.5 at 512k, unfinished)** — the dense L=3 search is still basin-limited by ~5/site between seeds (C9's
  L≥3 reliability was measured at A≤10, not at filling 1.0). L=4/L=5 (8 shards, 384 GB) idle behind the squeeze
  campaign. C2 at L≥3 needs NEW CLAIMS_FROZEN rows; re-seal + retire legacy artifacts once the rest lands.
- **2027-01-01, frame-opt figure cores STAGED.**
  - `NUQU_KEEP_RUNG_CORES=1` in `misc/run_frame_shard.py` (output only, default off) keeps every rung's core at `<campaign>/rungcores/<shard>/r<core>.npz`, plus `frame.json` with the squeeze applied (analytic per-mode r*, φ).
  - `hpc/detsvsL/submit_frame_opt_cores.sh` re-runs the production shards {bare, gaussian} × L=2,3 × A=0,4 × seeds 0,1 (16 shards) with that switch on, for `figures/fig1/frame_opt/DATA_REQUEST.md`.
- **2026-12-31, start-count tests DONE + traced TrimCI figure run STAGED.**
  - *Grow-every-start tests.* These are bare n_b=3 L=2 runs with every one of 256 starts grown to 256k (`hpc/detsvsL/submit_start_count.sh`, read with `misc/start_count_test.py`).
    - A=1 (340914): all starts are identical by 16k.
    - A=8 (340915): the 16k pick lands within 0.027 MeV/site of the best any start reached for 32 or more starts (16 starts: 0.13). Adding starts does not close it: it is a pick between nearly equal cluster placements, about the size of the seed spread already in σ.
    - No frozen number changes.
    - Production start counts differ by campaign (16/32/48/64). The 16 is the squeezed L=5 A=0 calibration, where all starts share one (empty) nucleon arrangement.
  - *Iteration traces for the fig1 TrimCI panel.* `misc/trimci_trace.py` wraps graph_arrays' stage functions; no solver change, and the traced run is bit-identical.
    - `NUQU_TRACE=1` in `misc/run_frame_shard.py` streams a production shard's iterations to `<campaign>/trace/`.
    - Production never runs the local trim (pool_factor 3, local_keep_ratio 4), so a production cycle is expand → global trim.
    - The laptop replay of 293963 is in `data/classical/2026-12-31/trimci_trace_293963_A4_s0`. The cluster run is `hpc/detsvsL/submit_trimci_trace.sh` (L=2 A=4, seeds 0 and 1).
- **2026-12-01, squeezed L=4 FROZEN + A=0 calibration DONE.** All 33 squeezed L=4 shards at 1,024k (319703 +
  re-run 319758 for A=2 s2 / A=10 s1, whose first extension OOM'd before a checkpoint and was refused "JSON behind
  its checkpoint"; a resume fix for that case is still open). All 11 cells extrapolate, σ 0.17–0.26/site, A=10
  ±0.75 (seed spread, basins); rows in CLAIMS_FROZEN 2026-12-01. Calibration (319726–8): bare L4@2048k +10.6 (1.8σ)
  and bare L5 +30.5 (6.3σ) FAIL, squeezed L5 +0.22 vs 0.34 PASSES; registry updated (4b3160a).
- **2026-11-24, A=0 vacuum calibration runs PREPPED (launched 2026-11-24, done — see above):** `hpc/detsvsL/submit_vacuum_calibration.sh`
  — bareL4: extend 294246's bare L=4 A=0 (s0,s1) 512k → 2,048k, PT2 to 1,024k (cap 960 GB); bareL5: fresh, 293963's
  L=5 settings (128k, 3 seeds); sqL5: fresh squeezed L=5 A=0 to 1,024k (2 seeds). Exact vacuum at L=5 = **352.328627 MeV/site**
  (`frame.boson_vacuum_energy`, registered in `external_bounds.json`; reproduces L=2/3/4). Bare Fock-vacuum overlap with the exact
  vacuum: 0.57 / 7.3e-2 / 8.4e-4 / 3.5e-7 at L=2–5 — the bare arms are expected to CONFIRM the miss; sqL5 should calibrate.
  After they land: rebuild `family_calibration.json` with `misc/build_family_calibration.py --data-root`.
- **2026-11-24, gate 5 (family calibration) BUILT (user decision after the collapse-rule A/B):**
  `extrapolation._family_calibration_check` / `FAMILY_CALIBRATION_GATE` (switch) / `FAMILY_CALIBRATION_MIN_L`=4;
  registry `classical/trimci/family_calibration.json` (built by `misc/build_family_calibration.py`, from the
  shards or an A/B record; rebuild it whenever new A=0 data lands), read through `external_bounds.lookup(...)["calibration"]`.
  A (frame, dim, n_b, L) family reports E∞ only if every extrapolated A=0 limit is within σ (+ the exact value's
  ±0.0005/site quoting precision) of the exact vacuum; no check → bound-only from L=4, not voting below.
  Old-vs-new (`misc/ab_family_calibration.py` → `docs/classical/ab_collapse_rule_20261123/gate5_family_calibration.md`):
  29 cells → bound only, ALL bare L≥4 (n_b=3 L=4 fails at 2.4σ; bare L=5 and n_b=2/4 L=4 have no check); every
  squeezed and bare L≤3 cell unchanged. New CLAIMS_FROZEN rows (2026-11-24): C2 L=4 and L=5 bound only, L=3 unchanged.
  Squeezed L=4 at 1,024k (319703, 21/33 in): all 11 A extrapolate, σ 0.17–0.28/site, A=0 +0.045 ± 0.168.
- **2026-11-22, branch `classical/squeeze-L4-deep` (LAUNCHED 2026-11-22 as 319703 + A/B 319705; A/B done 2026-11-23):**
  - **Deeper squeezed L=4 by EXTENSION.** `hpc/detsvsL/submit_squeeze_L4_deep.sh`: the 33 L=4 shards of
    294246 continue from their saved 512k cores to 1,024,000 dets with PT2 to 512k (`NUQU_EXTEND=1`,
    `run_frame_shard.py --resume --extend`, `checkpoint.extend_plan`), 32 cpus, 256 GB base auto-growing,
    written in place (512k JSONs backed up to `shards/pre_extend_512k/`). Equal to a fresh deeper run
    (`tests/test_extend_ladder.py`, single-threaded). ~1–1.5 days.
  - **Collapse rule (plan #2):** the literature-based fits (`trimci-coo`, and `nuqu-2026-10`'s per-seed fits)
    split a ladder only at an OUTLIER drop (≥ `COLLAPSE_OUTLIER_RATIO` = 3× the next-largest), else keep it
    whole and fit the last 6 rungs. Why: the largest drop is only 1.04–1.15× the next at L=3–5 (both frames),
    and on the smooth squeezed L=4 ladders the old cut left 2–3 PT2 rungs (8 of 11 cells bound-only). Legacy
    `nuqu-2026-09` untouched. A/B over all data = one cluster job (`submit_ab_collapse_rule.sh`,
    `misc/ab_collapse_rule.py`, data snapshot on scratch); DONE: 82/206 nuqu-2026-10 cells change, legacy 0.
  - **Squeeze vs nucleon mobility (data):** the squeeze does not change the hopping term (h = 4.29 MeV)
    or the πN coupling, so it does not free the arrangements. Select-stage trails: types reaching the best
    state 58% (L=2) / 24% (L=3) / 18% (L=4); winners are packed full-site arrangements (44, 442, 433, 4411).
  - **Reproducibility finding:** `tests/test_resume_ladder.py` was flaky on a laptop with `trimci`
    installed (2 of 3 runs). The official Davidson and multithreaded OpenBLAS/OpenMP are not bit-reproducible;
    tests now pin one thread + `NUQU_NO_OFFICIAL_DAVIDSON=1`. See `hpc/HPC_WORKFLOW.md`.
- **Gated error convention `nuqu-2026-10` (implemented 2026-10-10; THE DEFAULT since 2026-10-10 after the
  user reviewed the A/B):** `docs/classical/classical_error_convention_2026-10-08.md` §11. Per-seed fits unchanged
  (trimci-coo); the pooled layer (`extrapolation._pool_gated`) sets σ = max(bootstrap, half the extrapolation
  distance [Holmes/Tubman/Umrigar 2016], E∞ spread over seeds at matched top core, and — second pass the
  same day — the cross-check gap where the cross-check is RESOLVED), each term recorded, and reports a
  limit only if it passes four gates: post-collapse rungs; at or below EVERY same-operator variational
  bound (own seeds + `classical/trimci/external_bounds.json`: the five block2 DMRG energies at bare n_b=3
  L=2, plus the exact A=0 vacuum as a floor); a resolved cross-check overlapping within σ + σ_cc
  (`_cross_check_gate`: resolved = the cross-check's own bootstrap σ_cc within the extrapolation distance;
  L=2 σ_cc 0.004–0.036/site → resolved; L=3 σ_cc 7–145/site with a 90% interval reaching the bound → unresolved,
  does not vote, exactly as the absent L=4 power law); seed spread ≤ σ. Consequences: squeeze L=2 A=6/10
  (gap 0.008/0.012 vs σ₃ 0.006/0.011) report with σ = gap; every L=3 cell reports on the half-distance or
  the seed spread (bare L=3 ±2.6–3.6, filling-1.0 ±2.4–7.0, squeeze L=3 ±0.03–0.42/site) — the brief's
  own expected magnitudes; bare L=4 ±13; the four variational refusals (bare L=2 A=4/8 and both
  filling-1.0 L=2 baselines, refuted by DMRG) stand. §11e's one run — bare A=0 L=3 **n_b=4** at the 294246
  refs' settings — was **cluster 294253** (3 seeds, 128 GB; DONE 2026-10-11, 4.1–4.9 h, 73 GB peak;
  `data/classical/2026-10-11/Asweep_squeeze_nb4_294253/`): **n_b=4 gives 332.722 ± 2.638 vs n_b=3's
  332.728 ± 2.636, |Δ34| ≤ 0.0015/site at every rung — the +1.27/site bare L=3 vacuum miss is fit/search
  bias, not cutoff, and sits at 0.48σ.** A=0 calibration now passes at bare L=2/3 and squeeze L=2/3 (≤ 0.5σ)
  and **FAILS at bare L=4: 356.68 ± 5.77 vs exact 344.596, +12.1/site = 2.1σ** (256k cores on 64 sites; the
  PT2-linear fit closes half the gap and the exact-floor gate only catches undershoot). BUILT 2026-11-24 (see above): a fifth gate (family calibration — if the A=0 cell of a (frame, n_b, L) family misses the
  exact vacuum by > σ, the family is bound-only; would turn every bare L=4 cell bound-only, nothing else),
  or the deeper L=4 ladder (1024k, PT2 512k, ~300 GB). Details: `docs/classical/classical_calibration_results_2026-10-10.md` §5.
  Refused cells quote the bound and keep the refused limit in `gate`. `window_shift` is now
  carried to the pooled record and shown in every table; the seed PASS/FAIL verdict is retired under the
  new convention (spread is a σ term). `--sigma-convention nuqu-2026-10` on `aggregate_classical_energies`,
  `make_Asweep_figures`, `validate_classical_accepted`; `misc/ab_sigma_conventions.py` writes the
  old-vs-new A/B (`docs/classical/sigma_convention_ab_2026-10-10.md`). trimci-coo and nuqu-2026-09 bit-identical
  (`tests/test_sigma_gated.py`, incl. the real-data acceptance: bare L=2 A=4/8 refused, A=2/6/10 covered).
  Open: at L=4 the power law resolves no limit, so gate 3 is vacuous and ±6/site half-distance bars pass.
- **Extrapolation calibration (A1, DONE 2026-10-10, cluster 294249):** `hpc/dmrg/submit_dmrg_calib.sh`
  ran block2 DMRG on the identical bare n_b=3 (N_f=8) L=2 Hamiltonian at A∈{2,4,6,8,10}; table/figure
  `docs/presentation/dmrg_calibration_nb3_L2_*` from `misc/compare_dmrg_trimci.py`. **DMRG's variational
  E(χ=400) is below TrimCI's best bound at every A (0.2–1.0/site). At A=4 and A=8 it is also 0.9 / 0.7
  MeV/site below TrimCI's *extrapolated* E∞ (σ ≤ 0.01): the search missed a lower basin (DMRG S_max 2.2 / 1.96
  vs the pion-vacuum 1.685 at A=2,6,10 — arrangement superposition TrimCI cannot reach). At A=2,6,10 TrimCI's
  E∞ lands 0.04–0.24/site BELOW DMRG's (4–16σ): over-extrapolation or a DMRG arrangement basin, not yet
  separable.** So the literature σ under-covers by ≥4× where small and misses ~1/site basin errors. Caveats:
  A=4/8 not χ-converged (χ=800 blocked by the 4 h per-χ cap), 48 GB base OOM-held 1–3× per shard (peak
  73–98 GB, no DMRG checkpoint → 19–29 h wall). The extrapolator fits only the monotone tail of rungs and
  falls back to the deepest-two chord when the line lands above E(χ_max) (A=8 near-product χ=100 rung; A=4
  curving ladder). Follow-ups proposed in `docs/classical/classical_calibration_results_2026-10-10.md` §4 (χ=800 at
  A=4,8 with MEM=128; second DMRG start; L=3 A=27 anchor).
- **Infrastructure for the squeeze campaign (2026-10-08, branch `infra/resume-oom-provisioning`):**
  (C1) per-rung core checkpoints + `--resume` (bit-identical, `tests/test_resume_ladder.py`);
  (C2) auto-growing `request_memory` + `periodic_release` on memory holds + provisioning
  re-queue in both A-sweep submit files (dry-run validated on HTCondor 25.0; `oomtest` mode);
  (C3) per-rung `mem` records + `misc/analyze_shard_memory.py` (the predictive per-row MEM
  model needs the first instrumented L=4 shards); (C4) pinned uv/python/wheelhouse from
  `/nfs_scratch/bfriend3/NuQu/tools` with retries and exit 3 (**`sh hpc/detsvsL/provision_tools.sh`
  must still be run once on hep-submit**); (C5) `load(frame=)`, `make_Asweep_figures --frame
  --compare-frame --As` + binding tables. (C6) manifests NOT re-sealed: 6/8 classical manifests
  fail only on analysis-script/figure hashes, and whether to regenerate the accepted outputs under
  the `nuqu-2026-10` default (2026-10-10; `trimci-coo` before that) is the user's call. See `hpc/HPC_WORKFLOW.md` §4/§6.

**Preliminary multi-A figures:** `docs/presentation/classical_baseline_{multiA,perA}_prelim.png`, from the 80 finished shards pulled to `data/classical/2026-09-25/bare_Asweep_nb3_293963/`.
- L=2–4 extrapolate at every A. L=5 is genuinely bound-only (per-rung drops still growing).
- **Frame isospectrality / "similar-enough n_b" campaign staged (2026-09-02, `remediation/vertex-fix`).**
  Salvages the frame-optimization *energy* claims by quantifying the non-isospectrality error and
  the frame-adjusted boson cutoff. **Theory verdict** (mathematical-physicist + prior codex consult,
  see `docs/frames/lf_backevaluation.md`): the three frames are NOT on equal footing —
  **squeeze and COO are operator-identity builds** (exact finite Bogoliubov substitution / finite
  fermionic rotation), so `H_frame = P_N(U†HU)P_N` is a Ritz projection of a *genuinely isospectral*
  operator ⇒ **`E_frame ≥ E₀ᵗʳᵘᵉ` already (no back-eval needed)**, and `E_frame < E_bare` is a real
  compaction win, not a "lie"; **LF (truncated leading-order Franck–Condon) is the ONLY
  non-isospectral frame** and the only one needing `back_evaluate.py`. Back-eval is a rigorous upper
  bound at ANY reference cutoff given honest normalization (**validity ≠ tightness**). New metrics in
  `misc/run_backeval_benchmark.py`: **`eps_leak = 1 − norm_ratio²`** (exact state-specific leak
  `‖(1−P_Nf)U|ψ̃⟩‖²` — the tightness measure, surfaced from the silent `hij.py:89` ceiling drop);
  **Kato–Temple** certified lower bound (`back_evaluate.kato_temple_lower`, β = first level *strictly
  above* E₀ to skip degeneracy; brackets E₀ with the Ritz upper bound); framed occupation
  tail/histogram; `--back-eval-nf` (score the LF map-back against a LARGER-N_f reference to kill the
  silent ceiling leak); `--exact-ref` (guarded Lanczos E₀/E₁ anchor → `gap_orig` + KT). COO is routed
  around the (unimplemented) boson map-back since it's operator-identity (E_frame direct). Campaign
  `hpc/detsvsL/submit_frame_isospectrality.sh` (66 shards = ED anchor L2d1 nb2 exact-ref + **Track A** error-vs-n_b
  L{2,3}d3 dilute nb{2,3,4} + **Track B** matched-cost L{2,3}d3 fill{0.5,1.0} nb2, all 6 frames;
  reuses `run_backeval_shard.sh`). Tests: `tests/test_back_evaluate.py` (7 total; +eps_leak-shrinks-
  with-ref-cutoff, COO-isospectral-operator-identity, Kato-Temple-brackets). ED validation: at L2d1
  the squeezed n_b=1 register reaches E=460.37, below the bare n_b=2 energy 461.32 (the "similar-enough
  n_b" win in miniature). **STAGED, not launched — awaiting push + go-ahead** (smoke one shard first
  to calibrate CPU-h). Pre-fix frame energy numbers stay retired.
- **Frame-isospectrality campaign — first run + OOM fix + prelim results (2026-09-03, cluster 291037 → re-run).**
  Launched the 66-shard grid (smoke `291036` clean). **40 finished, 26 OOM'd** — root cause was a routing bug:
  squeeze-containing frames were sent into back-evaluation, and the squeeze Taylor map-back fans over EVERY
  boson mode (24 at L2d3, 81 at L3d3) up to N_f_ref → combinatorial OOM (+ a few L3 solves near the 48G limit).
  **Fix** (`misc/run_backeval_benchmark.py`): `do_backeval = has_lf` only (squeeze/COO are operator-identity →
  E_frame already variational, no map-back); LF frames back-evaluate ONLY the LF displacement (bounded,
  fermion-local) and score against the SQUEEZED operator-identity reference `H_sq = U_sq†·H_ref·U_sq` (exact
  term list) — the same bound, no all-modes fan-out (also removes a squeeze-Taylor-ceiling artifact ⇒ E_orig
  slightly tighter). Re-run of the 26 via `submit_frame_isospectrality_rerun.sh` (L2 32G / L3 96G, support-cap
  200k on the 6 dense-filling LF shards). **Prelim science from the 40 done:** (1) anchor L2d1 validates Ritz +
  Kato-Temple bracket + operator-identity; (2) cutoff converges by **n_b=3** across all frames (n_b=2 within
  ~3-4 MeV), near-vacuum framed occupation ⇒ low n_b suffices; (3) **`gaussian+coo` wins big and the win GROWS
  with filling and L**: dE_vs_bare = **−125 → −237 MeV** (L2, f0.5→f1.0), **−610 MeV** (L3, f0.5); COO alone
  also grows with filling; LF alone marginal. The two headline frames (`gaussian`, `gaussian+lf`) were the OOM
  victims and are in the re-run.
- **Release-package tooling (2026-09-14, `codex_audit/claude_remediation_checklist_2026-09-14.md`).**
  Two new `misc/` tools plus a gate fix, all on the reproducibility side (no physics changed).
  (1) **`misc/verify_accepted_manifests.py`** — re-hashes every artifact of every accepted manifest
  *now*, not at acceptance time. That gap is how the 33-shard nested manifest went stale for five
  days after the deep arm overwrote a script and a PDF it certified. Also cross-checks that a
  manifest carrying mixed provenance says so; skips `SUPERSEDED_*` by design; resolves
  basename-keyed (quantum) manifests **by digest**, since the same shard names live under
  `vertexfix_r2_290818` and `vertexfix_r3_290826` with different contents. Clean run 2026-09-14:
  151 artifacts, 8 manifests, 0 failures. (2) **`misc/diff_import_closure.py`** — walks a shard
  entry point's first-party import closure (relative imports included) and classifies each
  cross-commit difference as cosmetic (docstring/comment) or executable, so a
  `--allow-mixed-commits` acknowledgement is a check rather than an assertion.
  (3) **Gate fix in `misc/validate_classical_accepted.py`:** `mixed_commits_acknowledged` was
  computed from the embedded-plus-unmanifested case only, so a dataset with **two embedded
  commits** could be accepted under `--allow-mixed-commits` and still be written out denying the
  mix; `generating_commit` also named one of the two. Both fixed, regression-tested
  (`tests/test_validate_classical_accepted.py`, `tests/test_release_manifest_tools.py`).
  Results-tree side: the accepted N7 record is now the **combined 39-shard** manifest under
  `data/classical/2026-09-12/nb_nested_deep_293917/` (the 33-shard one is superseded and renamed),
  and `results/` has exactly one current audit response (`AUDIT_RESPONSE_2026-09-05.md`), with the
  older two moved to `results/historical/`.
- Current uncommitted changes — verify with `git diff` before assuming.
