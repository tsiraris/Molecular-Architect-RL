# Docking and pose-validation oracles

Wrappers for gnina, smina and Vina, receptor preparation, PoseBusters validation, covalent docking
to Cys12, and the bridge to the PhysDock pipeline.

**Two invariants govern every docking campaign built on this package.**

**gnina must be on PATH before any campaign starts.** When it is not, `dock_smiles` falls back to
smina and returns a successful result with a valid Vina affinity and a null CNN affinity, raising
nothing. Every campaign script therefore opens with a fail-fast probe that docks one molecule and
asserts that a CNN score was returned — a check on the post-condition, rather than on whether the
executable appears to be present.

**Docking runtime is itself a validity check.** A docking that returns instantly has failed, not
succeeded: a correctly configured covalent docking to Cys12 takes on the order of 40 seconds, and a
sub-second return indicates a missing search box, a stripped receptor, or an unforwarded autobox
ligand.

## Contents

| file | size |
|---|---|
| `__init__.py` | 0 B |
| `cache.py` | 11.2 KB |
| `covalent_dock.py` | 21.5 KB |
| `dock.py` | 50.3 KB |
| `interactions.py` | 10.7 KB |
| `mmgbsa.py` | 5.1 KB |
| `physdock_bridge.py` | 19.6 KB |
| `posebusters_check.py` | 5.6 KB |
| `prepare_receptor.py` | 13.0 KB |
