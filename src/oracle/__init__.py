"""
Docking, pose validation and physics oracles.

Role in the pipeline: converts a proposed molecule into a physical score. Wraps gnina, smina and
Vina, prepares receptors, runs covalent docking to a specified cysteine, validates poses with
PoseBusters, and bridges to the PhysDock co-folding pipeline.

Two invariants govern every campaign built on this package.

**gnina must be on PATH before a campaign starts.** When it is absent, the docking wrapper falls
back to smina and returns a successful result carrying a valid Vina affinity and a null CNN
affinity, raising nothing. Campaign scripts therefore open with a fail-fast probe that docks one
molecule and asserts a CNN score was returned -- a check on the post-condition, rather than on
whether the executable appears to be present.

**Docking runtime is itself a validity check.** A docking that returns instantly has failed, not
succeeded: a correctly configured covalent docking takes on the order of 40 seconds, and a
sub-second return indicates a missing search box, a stripped receptor, or an unforwarded autobox
ligand.

Modules:
    dock               Non-covalent docking across gnina, smina and Vina, with caching.
    covalent_dock      Covalent docking to a named cysteine.
    prepare_receptor   Receptor preparation via Open Babel.
    posebusters_check  Physical validity of generated poses.
    interactions       Interaction fingerprinting.
    mmgbsa             MM-GBSA rescoring entry point.
    cache              Persistent docking cache, portable across sessions.
    physdock_bridge    Bridge to the PhysDock co-folding pipeline.
"""
