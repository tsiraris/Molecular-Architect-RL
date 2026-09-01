"""
Pocket representation and conditioning.

Role in the pipeline: supplies the generator with information about the protein it is designing
for. The ESM-2 encoder produces a per-residue embedding over the pocket residues, and a FiLM layer
conditions the agent's graph embedding on it.

The conditioning layer is identity-initialised, so a conditioned agent begins numerically
identical to the unconditioned baseline and any divergence is attributable to the conditioning
signal rather than to a different initialisation.

A characterised limitation: the production encoding is mean-pooled over pocket residues and is
therefore invariant to conformation, giving an identical vector for apo and holo structures. The
limitation is in the pooling rather than in the encoder, and conformation-aware conditioning
requires a geometric pocket representation.

Modules:
    encode_pocket  ESM-2 pocket embedding.
    conditioning   Identity-initialised FiLM conditioning of the graph embedding.
"""
