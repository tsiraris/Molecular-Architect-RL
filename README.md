# Molecular-Architect-RL

**An end-to-end structure-based drug discovery pipeline for KRAS G12C, built around measurement
discipline rather than architectural novelty.** A graph reinforcement-learning agent proposes
molecules; a learned affinity surrogate and two independent structural oracles score them; and
every claim the pipeline makes about itself has been subjected to a pre-registered attempt to
falsify it.

![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white)
![PyG](https://img.shields.io/badge/PyG-Graph_Neural_Networks-3C2179)
![RDKit](https://img.shields.io/badge/RDKit-Cheminformatics-blue)
![RL](https://img.shields.io/badge/RL-PPO_%2F_GFlowNet-009688)
![Boltz-2](https://img.shields.io/badge/Boltz--2-co--folding-6A4C93)

---

## What distinguishes this project

Most of what is here is deliberately conventional. The distinguishing feature is the method:

**Every measurement is pre-registered.** Thresholds, verdict bands, and the design change each
verdict would trigger are written into the code *before* it runs. Predictions that fail are
recorded as failures rather than quietly dropped.

**Claims are attacked before they are trusted.** Stage 4 consisted of eight measurements built
specifically to break the conclusions of Stage 3. Six of them reversed a prior conclusion —
three reversed conclusions reached within Stage 4 itself.

**Retractions are recorded, not softened.** Where a result did not survive scrutiny it was
withdrawn from the documentation entirely rather than hedged.

**Controls are required to be capable of failing.** Several measurements in this project were
re-run because their controls, on inspection, could not have returned a negative result. Those
cases are documented alongside the results they affected.

---

## Pipeline

```
ChEMBL curation → featurisation → affinity surrogate → uncertainty
                                        ↓
                        acquisition ← trust layer → routing
                              ↓
                        generator → synthesizability gate → docking (gnina)
                                                                ↓
                                                    co-folding (Boltz-2)
                                                                ↓
                                          pose validation → physics rescoring
```

| stage | subject | status |
|---|---|---|
| **1** | Synthesizability-gated generative baseline | complete |
| **2** | Target-aware generation for KRAS G12C | complete |
| **3** | Closed-loop active learning; PPO vs GFlowNet | complete |
| **4** | Adversarial verification | complete |
| **5** | Oracle trust and qualification | complete — *see note below* |
| **6** | Representation and predictor investigation | complete |
| **7** | Reaction-space generation | in progress |

---

## Stage 1 — a generative baseline that does not reward exploits

An actor–critic GNN (GINEConv → GATv2) builds 2D molecular graphs atom by atom under a
chemically constrained action space, shaped by a multi-objective RDKit reward.

The **synthesizability gate** hard-bans exploit SMARTS patterns — carbon–sulfur triple bonds,
cumulated chains — which score QED 0.8–0.9 while being impossible to synthesise, enforces a
synthetic-accessibility ceiling, and soft-penalises PAINS and BRENK alerts. It applies to the
entire terminal reward rather than to a single term.

**The mode collapse of single-objective RL is reported openly**, at top-k uniqueness 0.02, rather
than presented as a limitation of the approach in general.

## Stage 2 — target-aware generation

A scaffold-split deep-ensemble affinity surrogate, an uncertainty-penalised reward, a rolling
Tanimoto diversity penalty, and ESM-2 pocket conditioning via FiLM.

**Resolves the Stage-1 collapse — top-k uniqueness 0.02 → 0.50 — while keeping affinity
engaged**, and validates the top-k with independent docking and PoseBusters. All 25 unique
candidates pass 3D physical validity.

## Stage 3 — the closed loop

Active learning with a covalent docking oracle, and a PPO-versus-GFlowNet comparison under the
Trajectory Balance objective.

Two implementation details carry most of the GFlowNet's performance: a **learned backward policy**
rather than a uniform one reduces trajectory-length variance from roughly 27 to 4 nats, and
**batched lockstep rollout** gives a sevenfold throughput improvement.

A **frozen Bemis–Murcko scaffold holdout**, carved at round 0, removes roughly 60% of the apparent
Spearman variance across rounds and isolates the residual signal.

## Stage 4 — adversarial verification

Eight pre-registered measurements designed to falsify every Stage-3 claim.

| measurement | verdict |
|---|---|
| Featurizer stereochemical collapse | **Material** — 11.5% of molecules collapse; ceiling \|ρ\| ≤ 0.986 |
| Reward inversion, as a committed regression test | **Fail → fixed → pass** |
| Cryptic-pocket identification, pocket-local frame | **Marginal** — ligand centroid 1.42–1.95 Å |
| Receptor-dependence ablation | **Pass** — Δ\|ρ\| 0.355, CI [0.182, 0.536] |
| Ensemble versus static receptor conditioning | **Flat** — subsystem descoped |

**Six of the eight reversed a prior conclusion.** One measurement was found to be testing a module
that the training loop never imports — a reminder that execution paths must be traced before they
are measured.

## Stage 5 — oracle trust and qualification

The pipeline's scoring functions became the object of study. The result is a **target-agnostic
framework for deciding when an oracle is entitled to speak about a given molecule** — validated
across a nine-target panel spanning eight distinct binding-site physics, and then subjected to a
pre-registered contamination audit written to be capable of destroying its own central finding.

> **Implementation withheld.** The trust layer's source, its pre-registrations and its distilled
> results are not included in this repository pending publication. What remains here is the
> pipeline it was built to measure. The framework is target-agnostic and has been validated
> outside KRAS G12C; enquiries welcome.

## Stage 6 — what actually improves a small-data affinity surrogate

Seven pre-registered measurements on the surrogate itself. **Four returned negative results**,
which is the reason the stage is worth reading.

| question | verdict |
|---|---|
| Does a frozen pretrained 3D representation beat a hand-built 2D featurizer? | **Not established** — tested twice, under two different prediction heads |
| Does an in-context tabular foundation model beat a trained GNN ensemble? | **Replicated** across 20 scaffold-disjoint splits |
| Does pooling nine targets transfer chemistry between them? | **No transfer** |
| Does more data per target still help? | **Plateaued** — eight of nine targets extract everything by 75% of their corpus |
| Is the surrogate's residual error explained by chemical novelty? | **No** — error is flat across novelty tiers |
| Is it explained by structure–activity discontinuity? | **Yes** — 42% higher error on discordant scaffold groups, permutation p = 0.0000 |

The production surrogate is now **nine per-target in-context models at Spearman 0.73–0.92**,
against the previous ensemble's 0.46–0.68 range across splits.

**One finding worth isolating.** A single RDKit descriptor (`Ipc`, reaching 10¹⁰² on this corpus)
overflows float64 during aggregation and was sufficient to move a pre-registered verdict across
zero. Numerical hygiene is not a formality.

## Stage 7 — reaction-space generation

Atom-by-atom construction plateaus at 0.14 nearest-neighbour Tanimoto to known actives, against
0.76–0.83 for real inhibitors. Reaction-space generation constrains output to synthesisable
chemistry by construction rather than filtering for it afterwards.

Currently integrating a pocket-conditional generative flow network over a 182,426-block
reaction space. Pre-registered against the published benchmark figures, with a reproduction gate
that runs first.

---

## PhysDock — physics-based validation

A companion pipeline sharing this repository: **Boltz-2 co-folding** for structure and affinity
prediction, and **OpenMM MM-GBSA** for physics-based rescoring, validated against KRAS G12C
crystal structures.

PhysDock runs in a **separate conda environment by design**. Its environment carries torch and
boltz but deliberately not rdkit, gnina, obabel, pandas or gemmi, so that the co-folding oracle's
dependency tree cannot drift into the main pipeline's. Boltz is invoked by absolute path from
campaign scripts rather than through environment activation.

Two operational details that took measurement to establish. **Boltz's directory mode pays the
model load once for an entire batch** rather than once per complex, which is the difference
between a viable and an unviable campaign at panel scale. And **sampling parameters are held
fixed across all runs** — `sampling_steps`, `diffusion_samples_affinity`, `recycling_steps` and
`step_scale` each alter the sampled distribution and break comparability between arms.

A measured limitation, reported rather than worked around: **co-folding reliability is bimodal**.
Predictions are either near-crystallographic or catastrophic, so the median describes no actual
complex, and a mean RMSD is a misleading summary statistic.

---

## Nine-target panel

The evaluation panel spans **binding-site physics rather than protein family**, because a panel
of nine kinases would succeed and fail together and add data without adding information.

| target | binding physics |
|---|---|
| KRAS G12C | cryptic allosteric pocket |
| CDK2 | ATP site |
| Carbonic anhydrase II | Zn²⁺ coordination |
| Thrombin | charged S1 salt bridge |
| HIV-1 protease | deep peptidomimetic subsites |
| Estrogen receptor α | enclosed hydrophobic pocket |
| BRD4 | water-mediated acetyl-lysine recognition |
| MDM2 | shallow protein–protein interface |
| HSP90 | induced-fit lid, conserved water network |

Molecules are **potency-stratified** rather than randomly sampled: a random ChEMBL draw is
dominated by the potent end, and a correlation computed over a compressed label range reflects
the sampling rather than the oracle.

---

## Repository layout

```
src/            pipeline code — generator, surrogate, oracles, evaluation
  admet/          ADMET oracle qualification
  activelearn/    closed-loop active learning
  eval/           generative metrics and independent top-k validation
  gflownet/       Trajectory Balance arm
  oracle/         gnina, smina, PoseBusters, covalent docking
  pocket/         ESM-2 pocket conditioning
  retro/          AiZynthFinder retrosynthesis
  reward/         multi-objective reward components
  stage4/         adversarial verification suite
  stage5/         protein–nucleic ablation, conformational prior
  surrogate/      affinity surrogate and representation studies
physdock/       Boltz-2 co-folding and MM-GBSA rescoring
data/panel/     nine-target campaign builders
artifacts/      distilled measurement outputs, by stage
configs/        target registry and campaign configuration
```

**All scripts execute from `src/`**, resolving repository paths relative to it —
for example `cd src && python -m surrogate.multitask`.

---

## Reproducing

```bash
pip install -r requirements_stage5.txt
cd src && python -m surrogate.repr_pilot     # representation pilot, Stage 6
```

`gnina` must be on PATH before any docking campaign. When it is absent, the docking wrapper falls
back to smina and returns a successful result with a null CNN score, raising nothing — so every
campaign script opens with a fail-fast probe that docks one molecule and asserts a CNN score was
returned. **Docking runtime is itself a validity check**: a covalent docking to Cys12 takes on the
order of 40 seconds, and a sub-second return indicates a missing search box or a stripped receptor.
