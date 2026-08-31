"""
======================================================================================
Stage-5 S2 — Protein-Nucleic Benchmark Assembly and Sequence-Ablation Arms
======================================================================================

Role in the Pipeline:
This module builds the benchmark that answers a question about the ORACLE rather than about any
molecule: does Boltz-2 READ the nucleic-acid sequence, or does it place a generic duplex into a
protein groove using protein-side information alone? On the probe complex (1N3A) it achieved
0.77 A nucleic C1' RMSD — near-crystallographic. The question is what that accuracy is made of.
It is the same question the Stage-4 receptor ablation asked of the protein-ligand case, moved to
a different biomolecular channel, and it matters because an oracle that ignores an input cannot
be steered by that input no matter how good its headline number looks.

The Ablation:
Two arms per complex, identical in every respect except the nucleic-acid sequence:
    native   - the deposited sequence
    shuffled - a DINUCLEOTIDE-PRESERVING shuffle of it

Dinucleotide preservation is the RNA/DNA field standard (Altschul-Erikson; uShuffle). A naive
shuffle changes both sequence identity AND base composition, so a drop in accuracy could not be
attributed to either. Preserving dinucleotide frequencies holds base composition and
nearest-neighbour stacking statistics fixed while destroying the specific sequence, which is the
only variable the experiment wants to move.

Duplex Handling:
Where the two strands are base-paired, only strand 1 is shuffled and strand 2 is regenerated as
its reverse complement. Shuffling the strands independently would destroy Watson-Crick pairing
itself, so the arm would be testing "can Boltz fold an impossible duplex" rather than "does Boltz
read the sequence". Non-complementary chains — hairpins, single strands, mismatched repair
substrates — are shuffled independently and flagged in the manifest.

How Duplexes Are Detected, and Why Two Sequence Heuristics Were Discarded:
Base pairing is a PHYSICAL fact, so it is measured in the deposited structure rather than
inferred from strings. Exact reverse-complement equality found 3 duplexes in 40; a fixed-start
partial match found 5; crystal C1'-C1' distances showed 78-100% pairing in the same entries. The
cause is ordinary crystallographic overhangs — 1A1F's second strand is the reverse complement of
the first displaced by ONE base, which a fixed-start comparison scores 3/11 on a pair that is
fully complementary over its overlap. The crystal is downloaded regardless for scoring, so the
geometric test costs nothing extra. This is the strand-pairing detection failure recorded in the
the general requirement that two artifacts be paired on verified identity.

Two Guards Against a Weak Ablation:
Short strands admit few Eulerian paths, so a single shuffle draw is often near-identical to the
input (mean 49%, max 83% identity across the first build). A near-identical "shuffle" biases the
result toward null, so 24 draws are taken per strand and the most divergent is kept — every draw
preserves the dinucleotide census exactly, so this changes no invariant and only maximises the
contrast the experiment is designed to detect. Separately, complexes whose shuffle is a no-op
(homopolymers such as 1A34's poly-A/poly-U, and perfectly periodic sequences) are EXCLUDED
outright, because counting a complex whose two arms are identical dilutes the measured effect.

Runtime:
Boltz is invoked in DIRECTORY mode, once per arm, so the ~57 s model load is paid twice for the
whole benchmark rather than once per complex. On the probe, inference was 22 s against a 79 s
wall time: directory mode converts an ~105 min run into ~35 min. The saving is purely in process
overhead and changes no prediction.

What Was Measured:
Dinucleotide-preserving shuffling degrades C1' placement by +10.95 A, CI [+6.68, +15.30], on 82%
of complexes (protein-fit < 2 A cut, n = 22). Boltz-2 reads the nucleic sequence. A secondary
finding emerged from the same data: co-folding reliability is BIMODAL — near-crystallographic or
catastrophic — so the median describes no actual complex.

CLI:
    python -m stage5.pna_build --n 40
"""

import argparse, json, random, urllib.request
from pathlib import Path

# -----------------------------------------------------------------------------------------
# Complement Tables: Two tables rather than one, because using the DNA table on an RNA strand
# would silently rewrite uracil as thymine and emit a DNA sequence where the deposit has RNA.
# The alphabet of the input is therefore preserved rather than normalised, and unknown symbols
# map to N rather than raising, since lesions and modified bases are routine in these deposits.
# -----------------------------------------------------------------------------------------
COMP_DNA = {"A": "T", "T": "A", "G": "C", "C": "G", "N": "N"}                               # Watson-Crick complement for DNA, with N passing through so unknown or modified bases survive unchanged
COMP_RNA = {"A": "U", "U": "A", "G": "C", "C": "G", "N": "N"}                               # RNA uses uracil; applying the DNA table to an RNA strand would silently convert the molecule into DNA


def revcomp(s, rna=None):
    """
    Returns the reverse complement, preserving the alphabet of the input.

    How it works:
    Chooses the complement table by explicit request when one is given, and otherwise by
    detecting uracil in the sequence itself, so an RNA strand is never silently rewritten as
    DNA. Unknown symbols map to N rather than raising, because lesions, modified bases and
    unresolved positions are routine in the deposits this benchmark draws on and a hard failure
    would discard an otherwise usable complex.

    Args:
        s (str): Nucleotide sequence.
        rna (bool, optional): Force RNA output. Defaults to auto-detection from the presence
            of uracil, which prevents an RNA strand being silently rewritten as DNA.

    Returns:
        str: The reverse complement over the same alphabet.

    Example:
        >>> revcomp("AAAAA")
        'TTTTT'
        >>> revcomp("UUUUU")
        'AAAAA'
    """
    # -------------------------------------------------------------------------------------
    # Table Selection And Reversal: Two lines, both load-bearing. The first resolves the
    # alphabet, preferring the caller's explicit declaration over the uracil heuristic; the
    # second reverses and complements in one pass, mapping anything unrecognised to N.
    # -------------------------------------------------------------------------------------
    tbl = COMP_RNA if (rna if rna is not None else "U" in s.upper()) else COMP_DNA          # Keep RNA as RNA: an explicit flag wins, otherwise the presence of uracil decides the alphabet
    return "".join(tbl.get(c, "N") for c in reversed(s))                                    # Reverse and complement in one pass; unknown symbols pass through as N rather than raising


def dinuc_shuffle(seq, rng, tries=60):
    """
    Shuffles a sequence while provably preserving its dinucleotide frequencies.

    How it works:
    Implements Altschul-Erikson properly, as an Eulerian walk over the graph whose vertices are
    bases and whose edges are the adjacent pairs of the input. The previous implementation, on
    hitting a vertex with no unused outgoing edge, resumed from an arbitrary live vertex — which
    INVENTS a dinucleotide absent from the input and drops one that was present, breaking the
    exact invariant the method exists to provide. It failed on 39 of 40 sequences. A random edge
    ordering does not always admit an Eulerian path, so the walk is retried with a fresh ordering
    until the dinucleotide census of the output matches the input EXACTLY. The census is then
    VERIFIED rather than assumed, and the original sequence is returned unchanged if no valid
    walk is found, so a silently-invalid control can never propagate into the benchmark.

    Args:
        seq (str): Nucleotide sequence.
        rng (random.Random): Seeded generator, so a benchmark is reproducible.
        tries (int, optional): Maximum walk attempts. Defaults to 60.

    Returns:
        str: A sequence of identical length with identical dinucleotide frequencies, or the
        input unchanged when no valid walk exists — which the caller detects and excludes.

    Example:
        >>> import random, collections
        >>> s = "ATGCATGCATGCATGC"; out = dinuc_shuffle(s, random.Random(0))
        >>> c = lambda x: collections.Counter(x[i:i+2] for i in range(len(x)-1))
        >>> c(out) == c(s)
        True
    """
    # -------------------------------------------------------------------------------------
    # Define The Invariant Before Attempting To Preserve It: The census is expressed once, as
    # a closure, and used both to state the target and to verify the result — so the thing
    # being checked is provably the same thing that was promised. Degenerate inputs return
    # unchanged rather than fabricating variation, and the caller's no-op filter catches them.
    # -------------------------------------------------------------------------------------
    import collections                                                                      # Local import keeps the module surface small for callers that only need revcomp
    census = lambda x: collections.Counter(x[i:i + 2] for i in range(len(x) - 1))           # Dinucleotide census, the exact invariant under test, defined once and used for both target and verification
    target = census(seq)                                                                    # What the output must reproduce exactly, computed from the input before any shuffling
    if len(seq) < 4 or len(set(seq)) < 2:                                                   # Homopolymers and very short strands admit no non-trivial Eulerian rearrangement
        return seq                                                                          # Return unchanged rather than fabricate variation; the caller's no-op filter will exclude the complex

    # -------------------------------------------------------------------------------------
    # Eulerian Walk With Retry And Verification: The adjacency multigraph is rebuilt from
    # scratch on every attempt, because the walk consumes edges destructively. A dead end means
    # this particular random edge ordering admits no Eulerian path, which is a property of the
    # ordering rather than of the sequence, so the correct response is to retry rather than to
    # invent an edge — inventing one is precisely the bug this implementation replaced.
    # -------------------------------------------------------------------------------------
    for _ in range(tries):                                                                  # A random edge order need not admit an Eulerian path, so several orderings are attempted
        edges = {}                                                                          # Adjacency multigraph: each base mapped to the list of bases that followed it in the input
        for x, y in zip(seq, seq[1:]):                                                      # Every adjacent pair in the input contributes exactly one edge
            edges.setdefault(x, []).append(y)                                               # Accumulate the edge, preserving multiplicity so the census can be reproduced exactly
        for k in edges:                                                                     # Randomise the order in which edges leave each vertex, which is what makes the walk a shuffle
            rng.shuffle(edges[k])                                                           # Seeded shuffle, so the whole benchmark is reproducible from one seed
        out, cur, ok = [seq[0]], seq[0], True                                               # Walk starts at the original first base, which preserves the input's initial vertex
        for _ in range(len(seq) - 1):                                                       # Consume exactly as many edges as the original sequence had, giving an output of identical length
            if not edges.get(cur):                                                          # Dead end: this ordering admits no Eulerian path from here
                ok = False; break                                                           # Abandon this attempt and retry rather than invent an edge, which would break the census invariant
            nxt = edges[cur].pop(); out.append(nxt); cur = nxt                              # Traverse one edge, consuming it so each input adjacency is used exactly once
        cand = "".join(out)                                                                 # Assemble the candidate sequence from the traversed vertices
        if ok and len(cand) == len(seq) and census(cand) == target:                         # VERIFY the invariant instead of trusting it: same length AND identical dinucleotide census
            return cand                                                                     # Accept the first verified candidate; every accepted draw is provably census-preserving
    return seq                                                                              # No valid walk found in `tries` attempts; return the input so the caller's no-op filter flags the complex


def fetch(pid):
    """
    Retrieves the polymer entities of one PDB entry.

    How it works:
    Walks entity indices from 1 upward, stopping at the first index the REST endpoint does not
    answer for, which is how an entry's entity count is discovered without a separate query. The
    canonical one-letter sequence is taken rather than the raw one, so modified residues appear
    as their parent bases. Entries carrying a second PROTEIN entity are rejected outright: the
    ablation is cleanest on a single protein chain, and a heteromeric assembly would introduce a
    second protein-side channel that the nucleic ablation could not control for.

    Args:
        pid (str): Four-character PDB identifier.

    Returns:
        dict | None: Protein sequence and nucleic sequences, or None if the entry is
        unsuitable (no protein, no nucleic acid, or more than one protein entity).

    Example:
        >>> fetch("1N3A")                                                # doctest: +SKIP
    """
    # -------------------------------------------------------------------------------------
    # Enumerate Polymer Entities Until The Endpoint Stops Answering: Entities are numbered
    # from 1 and five is ample for the small assemblies this benchmark admits. Any request
    # failure is treated as "no further entities" rather than as an error, since the endpoint
    # answers with a 404 for an index past the end and there is nothing to distinguish that
    # from a transient failure at this level — the caller simply gets fewer chains or None.
    # -------------------------------------------------------------------------------------
    prot, nucs = None, []                                                                   # Accumulators for this entry: one protein sequence at most, and any number of nucleic chains
    for i in range(1, 6):                                                                   # Entities are numbered from 1; five is ample for the small assemblies this benchmark admits
        try:                                                                                # Guard the request, since an index past the end of the entry answers with an error
            e = json.load(urllib.request.urlopen(                                           # Fetch one polymer entity's record from the RCSB REST API
                f"https://data.rcsb.org/rest/v1/core/polymer_entity/{pid}/{i}", timeout=15))
        except Exception:                                                                   # Any failure is treated as the end of the entity list rather than as a fatal error
            break                                                                           # No further entities, or the entry is unavailable; the checks below decide whether what was collected suffices
        t = e["entity_poly"]["rcsb_entity_polymer_type"]                                    # Entity class as deposited: Protein, DNA, RNA or NA-hybrid
        s = e["entity_poly"]["pdbx_seq_one_letter_code_can"].strip().replace("\n", "")      # Canonical one-letter sequence, so modified residues appear as their parent bases, unwrapped to one line
        if t == "Protein":                                                                  # Protein entity: at most one is admitted
            if prot is not None:                                                            # A second protein entity means a heteromeric assembly
                return None                                                                 # Excluded: the ablation is cleanest on a single protein chain, with no second uncontrolled channel
            prot = s                                                                        # Retain the single protein sequence for the Boltz input
        elif t in ("DNA", "RNA", "NA-hybrid"):                                              # Any nucleic entity class contributes a strand to the complex
            nucs.append(s)                                                                  # Accumulate the strand; strand count and complementarity are decided by the caller

    # -------------------------------------------------------------------------------------
    # Require Both Sides Of The Interface: A complex missing either side cannot support a
    # nucleic-sequence ablation at all, so it is rejected here rather than filtered later.
    # -------------------------------------------------------------------------------------
    if not prot or not nucs:                                                                # Need both sides of the interface for the ablation to mean anything
        return None                                                                         # Reject the entry outright rather than pass a half-complex downstream
    return {"pdb_id": pid, "protein": prot, "nucleic": nucs}                                # Return the entry's usable content, keyed so the caller cannot mispair protein and nucleic sequences


def write_yaml(path, protein, nucleic, kind="dna"):
    """
    Writes a Boltz-2 input for one complex.

    How it works:
    Emits a minimal Boltz YAML with the protein as chain A and each nucleic strand as its own
    entity from chain B onward. The protein carries `msa: empty`, which is deliberate rather
    than a convenience. With an MSA, protein-side evolutionary signal could carry the interface
    even if the nucleic-acid sequence were ignored entirely — precisely the confound that
    confound an earlier ablation design. Single-sequence mode isolates the channel
    under test, at the cost of some absolute accuracy that both arms lose equally.

    Args:
        path (Path): Destination YAML.
        protein (str): Protein sequence.
        nucleic (list): One or more nucleic-acid sequences.
        kind (str, optional): "dna" or "rna". Defaults to "dna".

    Returns:
        None. The side effect is the YAML written to `path`.

    Example:
        >>> write_yaml(Path("1N3A.yaml"), "MKT...", ["ATGC"], "dna")     # doctest: +SKIP
    """
    # -------------------------------------------------------------------------------------
    # Assemble The Job As A Line List: Building the YAML line by line rather than through a
    # serialiser keeps the emitted file byte-identical across environments, which matters
    # because the native and shuffled arms must differ in exactly one field and nothing else.
    # Chain ids are assigned positionally from B, so a strand's identity is recoverable from
    # its chain letter when the predictions are scored.
    # -------------------------------------------------------------------------------------
    L = ["version: 1", "sequences:", "  - protein:", "      id: A",                         # Protein is always chain A; `msa: empty` puts Boltz in single-sequence mode to isolate the nucleic channel
         f"      sequence: {protein}", "      msa: empty"]
    for j, s in enumerate(nucleic):                                                         # One entity per strand, with ids assigned positionally as B, C, ... so strand identity is recoverable at scoring time
        L += [f"  - {kind}:", f"      id: {chr(66 + j)}", f"      sequence: {s}"]           # Emit this strand under the entry's nucleic class, DNA or RNA, as decided by the caller
    path.write_text("\n".join(L) + "\n")                                                    # Write the job, with a trailing newline so the file is well-formed for Boltz's parser


def main():
    """
    CLI entry point: builds both ablation arms and the manifest describing them.

    How it works:
    Walks a pre-filtered candidate list, fetching each entry and applying a series of admission
    criteria that exist to keep the ablation clean rather than to keep the benchmark large.
    Accepted complexes are shuffled — as a duplex where the crystal shows base pairing, and
    independently otherwise — written into two parallel directories, and recorded in a manifest
    that carries BOTH sequences, so the scoring step never has to reconstruct what was ablated.

    Args:
        None. Configuration is taken from the command line.

    Returns:
        None. Side effects are the two arms' YAML directories and the manifest on disk.

    Example:
        >>> main()                                                       # doctest: +SKIP
    """
    # -------------------------------------------------------------------------------------
    # CLI Parsing And Setup: The protein length cap is the runtime knob rather than a
    # scientific one — Boltz inference is O(N^2) in tokens, so a handful of large complexes
    # would dominate the wall time of the whole benchmark. The seed is fixed so that the
    # shuffled arm is reproducible byte-for-byte from a bare invocation.
    # -------------------------------------------------------------------------------------
    ap = argparse.ArgumentParser(description="Stage-5 S2: build the protein-nucleic benchmark")  # Instantiate the CLI parser with a description naming what the module builds
    ap.add_argument("--n", type=int, default=40, help="number of complexes")                # Target benchmark size; the loop stops as soon as this many complexes have been accepted
    ap.add_argument("--max_prot", type=int, default=250, help="protein length cap; runtime is O(N^2) in tokens")  # Runtime knob rather than a scientific one: a few large complexes would dominate the whole benchmark's wall time
    ap.add_argument("--out", default="../data/pna")                                         # Root under which the candidate list is read and both arms are written
    a = ap.parse_args()                                                                     # Parse sys.argv into a namespace holding the three resolved settings
    root = Path(a.out); rng = random.Random(42)                                             # Bind the output root once, and seed the shuffler so the ablation arm is reproducible byte-for-byte
    ids = (root / "candidates.txt").read_text().split()                                     # Pre-filtered candidate PDB identifiers, in the order they will be attempted
    (root / "native").mkdir(parents=True, exist_ok=True)                                    # Directory for the native arm, created on demand so a fresh space needs no manual preparation
    (root / "shuffled").mkdir(parents=True, exist_ok=True)                                  # Directory for the shuffled arm; the two are parallel so Boltz can run each in directory mode
    kept = []                                                                               # Manifest of accepted complexes, carrying both arms' sequences so scoring never reconstructs what was ablated

    # -------------------------------------------------------------------------------------
    # Admission Criteria: Each rejection below exists to protect the ablation rather than to
    # keep the benchmark small. Oversized proteins are a runtime problem; nucleic chains under
    # six bases carry no sequence information to destroy; chains over forty cost runtime
    # without adding contrast; and a sub-forty-residue "protein" is a peptide, which would also
    # fail the scorer's thirty-residue alignment minimum and produce an unusable protein fit.
    # -------------------------------------------------------------------------------------
    for pid in ids:                                                                         # Attempt candidates in list order until the benchmark is full
        if len(kept) >= a.n:                                                                # The benchmark has reached its target size
            break                                                                           # Stop rather than continue fetching entries that would be discarded
        d = fetch(pid)                                                                      # Retrieve this entry's protein and nucleic sequences, or None if it is structurally unsuitable
        if d is None or len(d["protein"]) > a.max_prot:                                     # Skip unsuitable entries and any protein past the runtime cap
            continue                                                                        # Move to the next candidate without touching the filesystem
        if any(len(s) < 6 or len(s) > 40 for s in d["nucleic"]):                            # Very short or very long nucleic chains are excluded
            continue                                                                        # The former carry no sequence information to destroy, the latter cost runtime without adding contrast
        if len(d["protein"]) < 40:                                                          # An 8-residue "protein" is a peptide, not a protein-nucleic complex
            continue                                                                        # It would also fail the scorer's 30-residue alignment minimum and yield an uninterpretable protein fit
        nuc = d["nucleic"]                                                                  # The entry's nucleic strands, bound once for the shuffling decisions below
        kind = "rna" if any("U" in s for s in nuc) else "dna"                               # Uracil marks RNA; the class is emitted into the YAML so Boltz builds the right polymer

        # ---------------------------------------------------------------------------------
        # Duplex Detection Is GEOMETRIC, Not Sequence-Based. Two sequence heuristics failed
        # here and both are recorded because the failure is instructive: exact reverse-
        # complement equality found 3 duplexes in 40, and a fixed-start partial match found 5,
        # while crystal C1'-C1' distances showed 78-100% pairing in the same entries. The cause
        # is ordinary crystallographic overhangs — 1A1F's second strand is the reverse
        # complement of the first displaced by ONE base, which a fixed-start comparison scores
        # 3/11 on a pair that is fully complementary over its overlap. Base pairing is a
        # physical fact, so it is measured in the deposited structure rather than inferred from
        # strings. The crystal is downloaded regardless for scoring, so this costs nothing.
        # ---------------------------------------------------------------------------------
        def _is_duplex(pid):                                                                # Returns True when two nucleic chains are physically base-paired in the deposited structure
            """
            Returns True when two nucleic chains are base-paired in the deposited structure.

            How it works:
            Downloads the deposit, extracts C1' glycosidic anchors per chain, and computes the
            full pairwise distance matrix between the two largest nucleic chains. A Watson-Crick
            pair spans roughly 10.5 A between C1' atoms, so a 12 A cut with a 60% coverage
            requirement identifies a duplex reliably in the presence of overhangs, lesions and
            unresolved termini — all of which defeat string comparison. Any failure returns
            False, which routes the complex to independent shuffling: the conservative choice,
            since treating a true duplex as two independent strands merely weakens the arm
            rather than producing an invalid one.

            Args:
                pid (str): Four-character PDB identifier.

            Returns:
                bool: True when the two chains are base-paired over at least 60% of the shorter.
            """
            try:                                                                            # Guard the whole geometric test, since this path is optional and must never abort a build
                import gemmi, numpy as _np, urllib.request as _u                            # Imported locally; this path is optional and its dependencies need not burden module import
                txt = _u.urlopen(f"https://files.rcsb.org/download/{pid}.pdb", timeout=20).read().decode()  # Download the deposit, which the scorer needs anyway, so the geometric test costs no extra fetch
                st = gemmi.read_pdb_string(txt); st.remove_alternative_conformations()      # Parse and collapse altlocs, which would otherwise duplicate C1' atoms and distort the coverage fraction
                ch = {}                                                                     # C1' coordinates per chain, keyed by chain name
                for c in st[0]:                                                             # Iterate the chains of the first model
                    pts = [_np.array([at.pos.x, at.pos.y, at.pos.z])                        # Collect glycosidic anchors only, which define one point per nucleotide unambiguously
                           for r in c for at in r if at.name == "C1'"]
                    if len(pts) >= 5: ch[c.name] = _np.array(pts)                           # Ignore fragments too short to judge pairing on, which would give a meaningless coverage fraction
                ks = list(ch)[:2]                                                           # The two nucleic chains, in deposition order; a duplex has exactly two
                if len(ks) < 2: return False                                                # Only one strand resolved: not a duplex, so route to independent shuffling
                D = _np.linalg.norm(ch[ks[0]][:, None] - ch[ks[1]][None], axis=-1)          # Full pairwise C1'-C1' distance matrix between the two strands
                return float((D.min(1) < 12.0).mean()) >= 0.60                              # A Watson-Crick pair spans ~10.5 A, so 12 A with 60% coverage identifies a duplex despite overhangs and lesions
            except Exception:                                                               # Any failure — network, parsing, missing atoms — is caught rather than raised
                return False                                                                # On any failure, fall back to independent shuffling, which is the conservative choice

        # ---------------------------------------------------------------------------------
        # Duplex Arm — Shuffle One Strand And Regenerate Its Partner: Shuffling both strands
        # independently would destroy Watson-Crick pairing itself, turning the arm into a test
        # of whether Boltz can fold an impossible duplex. Overhangs are the norm in
        # crystallised duplexes (2DEM is 15+14), so the partner is TRIMMED back to its
        # deposited length: emitting the full-length complement would change chain length, and
        # the shuffled arm would then differ from native in two ways at once — sequence AND
        # geometry — confounding the very comparison the benchmark exists to make.
        #
        # Short strands admit few Eulerian paths, so a single draw is often near-identical to
        # the input (mean 49%, max 83% identity across the first build). A near-identical
        # "shuffle" is a weak ablation that biases the result toward null, so several draws are
        # taken and the most divergent is kept. This changes no invariant: every draw preserves
        # the dinucleotide census exactly, and choosing among them only maximises the contrast.
        # ---------------------------------------------------------------------------------
        if len(nuc) == 2 and _is_duplex(pid):                                               # Two chains that the crystal shows to be base-paired are ablated as a duplex, not independently
            _cands = [dinuc_shuffle(nuc[0], rng) for _ in range(24)]                        # Twenty-four independent draws, every one of them census-preserving by construction
            _ident = lambda z: sum(1 for a_, b_ in zip(nuc[0], z) if a_ == b_) / max(len(z), 1)  # Per-draw identity to the native strand, the quantity to be minimised
            sh0 = min(_cands, key=_ident)                                                   # Keep the draw that diverges most from native, maximising contrast without touching any invariant
            partner = revcomp(sh0)                                                          # Its Watson-Crick complement at full length, preserving the pairing the crystal shows
            partner = "".join(o if o == "N" else n_ for o, n_ in zip(nuc[1], partner))      # Keep lesions and unknowns exactly where the crystal has them rather than emitting a fabricated base
            partner = partner[:len(nuc[1])] if len(partner) >= len(nuc[1]) else \
                      partner + nuc[1][len(partner):]                                       # Trim to the deposited length, or pad from the original, so chain length is identical between the two arms
            shuf = [sh0, partner]; dup = True                                               # Both shuffled strands, flagged as a duplex so the manifest records how the ablation was performed
        else:                                                                               # Hairpins, single strands and non-paired chains are ablated independently
            def _best(_s):                                                                  # Returns the most divergent of several census-preserving draws for one strand
                """
                Most divergent census-preserving shuffle of one strand.

                How it works:
                Takes twenty-four independent draws and keeps the one sharing fewest positions
                with the input. Every draw preserves the dinucleotide census exactly, so the
                selection maximises ablation contrast without weakening the control in any way.

                Args:
                    _s (str): The native strand to shuffle.

                Returns:
                    str: The most divergent draw, of identical length and census.
                """
                _c = [dinuc_shuffle(_s, rng) for _ in range(24)]                            # All draws preserve the census; only their divergence from native differs
                return min(_c, key=lambda z: sum(1 for a_, b_ in zip(_s, z) if a_ == b_))   # Keep the most divergent draw, maximising the contrast the experiment is designed to detect
            shuf = [_best(s) for s in nuc]; dup = False                                     # Independent shuffles for hairpins and single strands, flagged as non-duplex in the manifest

        # ---------------------------------------------------------------------------------
        # Reject No-Op Shuffles: A shuffle that returns the input is not an ablation.
        # Homopolymers (1A34 is poly-A / poly-U) and perfectly periodic sequences admit
        # essentially one Eulerian path, so the dinucleotide-preserving walk is a no-op.
        # Counting them would dilute the measured effect with complexes whose two arms are
        # IDENTICAL, biasing the result toward null — which is the direction that would make a
        # positive finding look weaker than it is, so excluding them is conservative in form
        # but is done for correctness rather than for advantage.
        # ---------------------------------------------------------------------------------
        _ident = sum(1 for a_, b_ in zip(nuc[0], shuf[0]) if a_ == b_) / max(len(nuc[0]), 1)  # Fraction of positions the shuffled strand still shares with native; note this rebinds the duplex branch's lambda
        if _ident > 0.90:                                                                   # Effectively unshuffled: the two arms would be all but identical
            print(f"  {pid}  SKIPPED: shuffle is a no-op ({_ident:.0%} identity)", flush=True)  # Report the exclusion and its reason, so the manifest's shortfall is explained in the transcript
            continue                                                                        # Excluded before it can weaken the ablation by contributing a null-by-construction complex

        # ---------------------------------------------------------------------------------
        # Emit Both Arms And Record Provenance: The two YAMLs are written into parallel
        # directories so each arm can be run in Boltz directory mode, paying the model load
        # once per arm rather than once per complex. The manifest carries BOTH sequences
        # verbatim, so the scoring step never reconstructs what was ablated and no later
        # analysis can pair an arm with the wrong sequence.
        # ---------------------------------------------------------------------------------
        write_yaml(root / "native" / f"{pid}.yaml", d["protein"], nuc, kind)                # Native arm: the deposited sequence, unchanged
        write_yaml(root / "shuffled" / f"{pid}.yaml", d["protein"], shuf, kind)             # Shuffled arm: identical in every respect except the nucleic sequence itself
        kept.append({"pdb_id": pid, "prot_len": len(d["protein"]),                          # Record both arms' sequences and the ablation mode, so scoring never has to reconstruct what was changed
                     "nuc_len": [len(s) for s in nuc], "kind": kind,
                     "complementary_duplex": dup, "native": nuc, "shuffled": shuf})
        print(f"  {pid}  prot {len(d['protein']):3d}  nuc {[len(s) for s in nuc]}  {kind}"  # Report each accepted complex as it is built, flushed so progress survives an interrupted session
              f"{'  duplex' if dup else ''}", flush=True)

    # -------------------------------------------------------------------------------------
    # Persist The Manifest And Report Cost: The manifest is written after the loop, so it can
    # never describe a benchmark that was only partly built. The mean token count is printed
    # because Boltz inference is O(N^2) in tokens, making it the single number that predicts
    # how long the two directory-mode runs will take.
    # -------------------------------------------------------------------------------------
    (root / "manifest.json").write_text(json.dumps(kept, indent=2))                         # Serialise the accepted complexes and both their arms, the record every downstream step joins against
    tok = sum(x["prot_len"] + sum(x["nuc_len"]) for x in kept) / max(len(kept), 1)          # Mean token count per complex, the quantity that predicts runtime since Boltz inference is O(N^2) in tokens
    print(f"\nbuilt {len(kept)} complexes | mean tokens {tok:.0f} | "                       # Report the realised benchmark size, its cost, and how many complexes were ablated as duplexes
          f"{sum(1 for x in kept if x['complementary_duplex'])} complementary duplexes")


if __name__ == "__main__":                                                                  # Standard guard so the module stays importable without running the CLI
    main()                                                                                  # Dispatch to the command-line entry point when executed as a script
