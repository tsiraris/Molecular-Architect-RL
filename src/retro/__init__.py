"""
Retrosynthetic feasibility.

Role in the pipeline: the strongest synthesizability check available to the project. A
synthetic-accessibility heuristic approximates difficulty from structural features alone;
retrosynthetic route search asks whether a route to purchasable starting materials actually
exists.

The distinction matters because the two disagree -- a model can achieve a low SA score while
failing route search -- so the heuristic is used as a hard filter and the route search as the
measurement.

Modules:
    aizynth_shortlist  Route search over a candidate shortlist.
"""
