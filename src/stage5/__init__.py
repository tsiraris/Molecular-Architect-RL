"""
Protein-nucleic ablation and conformational prior.

Role in the pipeline: two measurements of the co-folding oracle's behaviour.

The protein-nucleic ablation asks whether the co-folding model reads the nucleic-acid sequence, or
places a generic duplex into a protein groove using protein-side information alone. Its control is
a dinucleotide-preserving shuffle, which holds base composition and nearest-neighbour stacking
statistics fixed while destroying sequence identity -- a naive shuffle would change both, leaving
any degradation unattributable.

The conformational-prior measurement asks whether a diffusion ensemble contains a cryptic-open
state. Its superposition core excludes the regions being measured, so fitting cannot minimise the
quantity being reported.

Modules:
    pna_build          Complex assembly and dinucleotide-preserving shuffles.
    pna_score          Interface-frame scoring of nucleic placement.
    pna_ablate         The ablation driver.
    s1a_ensemble_open  Conformational-prior measurement over a diffusion ensemble.
"""
