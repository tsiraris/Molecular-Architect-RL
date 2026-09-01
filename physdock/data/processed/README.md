# Processed structures and alignments

Cleaned structures and the multiple-sequence alignments used for co-folding.

`msa_raw/` caches retrieved alignments. **A cached alignment must be verified against the sequence
it accompanies before any co-folding run**, since an MSA and a sequence sitting in the same
directory are not thereby the same construct. The retrieval timeout is set to 60 s, which
accommodates the alignment service's tail latency.

## Contents

| file | size |
|---|---|
| `.gitkeep` | 0 B |
| `5F2E_5UT.sdf` | 2.5 KB |
| `5F2E_receptor.pdb` | 115.2 KB |
| `5V9U_91S.sdf` | 2.5 KB |
| `5V9U_receptor.pdb` | 113.5 KB |
| `6OIM_MOV.sdf` | 3.5 KB |
| `6OIM_receptor.pdb` | 105.8 KB |
| `6UT0_M1X.sdf` | 3.6 KB |
| `6UT0_receptor.pdb` | 213.6 KB |
| `kras_g12c.a3m` | 1.6 MB |
| `target_prep.crystals.json` | 1.7 KB |
| `target_prep.json` | 10.7 KB |
