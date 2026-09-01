# Configuration

| file | what it defines |
|---|---|
| `targets.yaml` | The canonical target registry: ChEMBL identifier, assay type, PDB entry and chain selection for all nine panel targets |
| `kras_g12c.yaml` | The primary target's campaign configuration — receptor paths, pocket residues, docking box, covalent specification |

## Why the registry exists

The same identifiers were previously duplicated across the campaign builder, the temporal probe and
the affinity fetcher. That duplication produced a real error: one script used a **guessed** ChEMBL
identifier for the primary target rather than the verified one, and reported zero post-cutoff
molecules for a target that has 79. The arm's verdict was unchanged, but the record briefly carried
a fabricated zero.

**`targets.yaml` is the single source of truth**, and adding a target means editing this file alone.
Any script resolving a ChEMBL identifier another way is a defect.

## The covalent specification

`kras_g12c.yaml` declares the covalent attachment explicitly — the cysteine as `A:12:SG`, and the
warhead as an acrylamide SMARTS pattern. This matters beyond docking: a generator optimising
non-covalent affinity for this target optimises the wrong quantity, and the specification is what
makes that mismatch detectable rather than silent.
