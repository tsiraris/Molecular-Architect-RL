"""
ADMET endpoint qualification.

Role in the pipeline: decides whether any public ADMET model is applicable to this project's
chemistry, before one is allowed to influence generation. The reward contains QED, which is a
drug-likeness proxy rather than an ADMET prediction, so permeability, cardiotoxicity and
metabolic liability are otherwise invisible to it.

Validation precedes use because an unvalidated ADMET model inside a generative reward would be
confidently wrong exactly where it is asked to work: published models lose accuracy on chemotypes
outside their training distribution, and a generator produces novel chemotypes by design.

Modules:
    fetch_admet_data  Downloads endpoints in an isolated environment and hashes each snapshot.
    qualify_admet     Trains per-endpoint models and measures accuracy, domain coverage and
                      novelty degradation on scaffold-disjoint splits.
    empirical_domain  Measures where each endpoint's performance actually falls off, rather than
                      importing an applicability threshold from another component.
"""
