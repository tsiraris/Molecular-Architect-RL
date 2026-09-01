# Stage-4 artifacts — adversarial verification

The distilled outputs of the eight pre-registered measurements that attempted to falsify every
Stage-3 claim. **Under version control**, as these are the evidence base for the reported results.

**Naming convention: `m<N>[<letter>]_<name>`,** where N is the pre-registered measurement number
and a suffix letter marks a re-run under changed conditions rather than a different measurement.
`m4b`, `m4c` and `m4d` are successive receptor-ablation arms, and **`m4c` carries the headline
result.** `m2b_reward_fixed.json` is the post-fix re-run of M2. Each script in `src/stage4/` shares
the prefix of the artifact it produces.

**The `m6_*` files are the six-receptor arm.** Five KRAS conformations — 4OBE (apo), 6OIM (holo),
5F2E, 5V9U, 6UT0 — plus an off-pocket negative control. Each has a `.log` transcript and an `.npz`
shard holding gnina CNNaffinity, raw Vina affinity and the measured labels.
`m6_shard_6OIM.npz` is the shard the Stage-5 analyses reuse.

**`ref94.csv`** is the 94-molecule reference index; `provenance/` holds the records that establish
which run produced the headline figure.

## Contents

| file | size |
|---|---|
| `m1_stereo_audit.json` | 630 B |
| `m2_reward_acceptance.json` | 2.3 KB |
| `m2b_reward_fixed.json` | 1.6 KB |
| `m3_l1_superpose.json` | 700 B |
| `m3b_l1_pocket.json` | 472 B |
| `m4.log` | 1.6 KB |
| `m4_l2_ablation.json` | 1.1 KB |
| `m4_l2_ablation.per_molecule.csv` | 2.7 KB |
| `m4b.log` | 1.9 KB |
| `m4b_SALVAGE.json` | 332 B |
| `m4b_l2_n94.json` | 1.1 KB |
| `m4b_l2_n94.per_molecule.csv` | 8.8 KB |
| `m4c.log` | 1.3 KB |
| `m4c_l2_n94.json` | 1020 B |
| `m4c_l2_n94.per_molecule.csv` | 8.8 KB |
| `m4d.log` | 1.3 KB |
| `m4d_l2_n94.json` | 1002 B |
| `m4d_l2_n94.per_molecule.csv` | 8.8 KB |
| `m5_v1.log` | 527 B |
| `m5_v15.log` | 529 B |
| `m5_v2.log` | 527 B |
| `m6_4OBE.log` | 17.7 KB |
| `m6_5F2E.log` | 17.7 KB |
| `m6_5V9U.log` | 17.7 KB |
| `m6_6OIM.log` | 17.7 KB |
| `m6_6UT0.log` | 17.7 KB |
| `m6_offpocket.log` | 17.7 KB |
| `m6_shard_4OBE.npz` | 2.9 KB |
| `m6_shard_5F2E.npz` | 2.9 KB |
| `m6_shard_5V9U.npz` | 2.9 KB |
| `m6_shard_6OIM.npz` | 2.9 KB |
| `m6_shard_6UT0.npz` | 2.9 KB |
| `m6_shard_OFFPOCKET.npz` | 2.0 KB |
| `ref94.csv` | 78 B |
