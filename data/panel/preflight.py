"""
======================================================================================
Stage-5 Panel — Preflight: Exercise the Full Chain on One Molecule per Target
======================================================================================

Role in the Pipeline:
This script runs before `build_campaign.py` and before any docking, and its only purpose is to
fail cheaply. The panel campaign costs roughly seven hours of mixed CPU and GPU time; every
component it depends on — RCSB download, structure parsing, chain selection, pocket definition
from the crystal ligand, receptor writing, and ChEMBL retrieval — is exercised here on ONE
molecule per target first. A component that will fail at hour six fails here in seconds instead.

How it Works:
For each of the seven panel targets the script downloads the PDB entry (caching it, so reruns
are free), strips alternative conformations and hydrogens, locates the ligand that defines the
binding site, and takes that ligand's centroid as the pocket centre. It then reduces the model
to the named protein chains, writes the receptor, RE-READS it from disk and counts residues and
chains in the re-read copy rather than in the in-memory object. That re-read is the point: it
verifies the post-condition — what actually landed on disk — instead of asserting the intention
of the operation that wrote it, which is this project's canonical guard.

Why Chains Are Named Explicitly:
Thrombin is H and L, HIV-1 protease is the A/B homodimer, and the rest are single-chain. Taking
"all chains with a CA" would silently include crystallographic partners and inflate the receptor;
naming them makes the construct an explicit, auditable decision per target rather than an
emergent property of the deposit.

Why the Ligand Code Is Sometimes None:
Where the intended ligand is unambiguous it is named (FFB, PHW, RIT, OHT). Where the deposit
carries several plausible heteroatoms, `lig=None` selects the largest organic het not on the
crystallisation-additive skip list, which is a documented heuristic rather than a hidden default.

Outputs:
    prep/{PDB}.pdb              cached raw download, so reruns cost nothing
    prep/{TARGET}_receptor.pdb  chain-selected receptor, verified by re-reading from disk
    prep/{TARGET}_centre.npy    pocket centre, the crystal ligand's centroid

CLI:
    python data/panel/preflight.py
"""

import json, urllib.request as U, pathlib, subprocess, sys
import gemmi, numpy as np, pandas as pd
from rdkit import Chem, RDLogger; RDLogger.DisableLog('rdApp.*')

# -----------------------------------------------------------------------------------------
# Panel Definition: One explicit record per target. `chains` names the protein chains to KEEP,
# making the construct an audited decision rather than whatever the deposit happens to contain;
# `lig` is the heteroatom code that defines the pocket, or None to fall back to the largest
# organic het. `chembl` and `stype` are carried so the preflight also proves the activity
# endpoint answers for this target with the assay type the campaign will request.
# -----------------------------------------------------------------------------------------
PANEL = {                                                                                   # The seven panel targets and everything needed to prepare each one, held in a single auditable table
 "CA2":      dict(pdb="1G54", chains=["A"],       lig="FFB", chembl="CHEMBL205",       stype="Ki"),
 "THROMBIN": dict(pdb="1H8D", chains=["H","L"],   lig="PHW", chembl="CHEMBL204",       stype="Ki"),
 "HIVPR":    dict(pdb="1HXW", chains=["A","B"],   lig="RIT", chembl="CHEMBL243",       stype="Ki"),
 "ERA":      dict(pdb="3ERT", chains=["A"],       lig="OHT", chembl="CHEMBL206",       stype="IC50"),
 "BRD4":     dict(pdb="3MXF", chains=["A"],       lig=None,  chembl="CHEMBL1163125",   stype="IC50"),
 "MDM2":     dict(pdb="4HG7", chains=["A"],       lig=None,  chembl="CHEMBL5023",      stype="IC50"),
 "HSP90":    dict(pdb="2XJX", chains=["A"],       lig=None,  chembl="CHEMBL3880",      stype="IC50"),
}
SKIP = {"HOH","ZN","NA","SO4","GOL","EDO","CL","HG","MG","K","CA","ACT","PO4","IOD","FMT","TRS","DMS","PEG"}  # Crystallisation additives, buffers and ions that must never be mistaken for the binding ligand when `lig` is None
root = pathlib.Path("prep"); root.mkdir(exist_ok=True)                                      # Preparation directory shared with build_campaign.py, created on demand so a fresh space needs no manual setup
ok_all = True                                                                               # Campaign-level verdict, cleared by any single target failing so the final line reports the whole preflight honestly

# -----------------------------------------------------------------------------------------
# Per-Target Preflight Loop: Each target is wrapped in its own try/except so that one failing
# target does not hide the state of the other six. The whole point of a preflight is to learn
# EVERYTHING that is broken in one pass, not to stop at the first fault and iterate seven
# times; each failure is therefore recorded and the loop continues.
# -----------------------------------------------------------------------------------------
for name, cfg in PANEL.items():                                                             # Walk the seven targets in declaration order, so the report is comparable run to run
    pid = cfg["pdb"]; line = [f"{name:9s} {pid}"]                                           # Bind this target's PDB id and start a per-target report line, built incrementally as each check passes
    try:                                                                                    # Isolate this target's failures, so one broken deposit does not conceal the status of the other six

        # ---------------------------------------------------------------------------------
        # Fetch And Clean The Deposit: The download is cached on disk, so reruns of the
        # preflight cost nothing and the campaign is reproducible from the same bytes.
        # Alternative conformations and hydrogens are stripped immediately, because both
        # would corrupt a centroid computed over ligand atoms and neither is used downstream.
        # ---------------------------------------------------------------------------------
        raw = root/f"{pid}.pdb"                                                             # Cache path for this deposit, keyed by PDB id so multiple targets sharing an entry download once
        if not raw.exists():                                                                # Download only when the cached copy is absent, making reruns free and byte-identical
            raw.write_bytes(U.urlopen(f"https://files.rcsb.org/download/{pid}.pdb", timeout=30).read())  # Fetch the deposit from RCSB and persist it verbatim, so the campaign is reproducible from these exact bytes
        st = gemmi.read_pdb_string(raw.read_text()); st.remove_alternative_conformations(); st.remove_hydrogens()  # Parse the deposit and strip altlocs and hydrogens, both of which would corrupt a ligand centroid and are unused downstream

        # ---------------------------------------------------------------------------------
        # Pocket Centre From The Intended Ligand, Or The Largest Organic Het If Unspecified:
        # Where the deposit's binding ligand is unambiguous the code is named in PANEL and
        # matched exactly. Where it is not, the largest heteroatom residue not on the additive
        # skip list is taken, which is a documented heuristic rather than a hidden default.
        # The assertion that follows is what makes the heuristic safe: a target with no
        # recoverable ligand fails here rather than producing a box centred on nothing.
        # ---------------------------------------------------------------------------------
        best = None                                                                         # Running best candidate for the pocket-defining residue, replaced whenever a larger qualifying het is found
        for ch in st[0]:                                                                    # Iterate over every chain in the first model of the deposit
            for r in ch:                                                                    # Iterate over every residue in the current chain, looking for the pocket-defining heteroatom
                if r.het_flag != "H" or r.name in SKIP: continue                            # Consider heteroatom residues only, and never a crystallisation additive, buffer component or ion
                if cfg["lig"] and r.name != cfg["lig"]: continue                            # When the intended ligand code is named, match it exactly and ignore every other het
                if best is None or len(r) > len(best): best = r                             # Keep the largest qualifying residue, which is the heuristic that resolves deposits carrying several plausible hets
        assert best is not None, "no ligand found for pocket centring"                      # Fail this target loudly rather than centring a docking box on nothing at all
        ctr = np.array([[a.pos.x,a.pos.y,a.pos.z] for a in best]).mean(0)                   # Pocket centre as the centroid of the selected ligand's atoms, which is what defines the search box for gnina
        line.append(f"lig={best.name}({len(best)}at)")                                      # Record which residue actually defined the pocket and how large it is, so the choice is auditable from the transcript

        # ---------------------------------------------------------------------------------
        # Receptor Construction: Keep Only The Named Protein Chains: Chain selection is by
        # explicit name, so the construct is an audited decision per target rather than an
        # emergent property of the deposit — thrombin is H and L, HIV-1 protease is the A/B
        # homodimer, the rest are single-chain.
        # ---------------------------------------------------------------------------------
        m = st[0]                                                                           # Bind the first model, which is the object chain removal operates on in place
        for cn in [c.name for c in m]:                                                      # Iterate over a materialised copy of the chain names, since the list is mutated inside the loop
            if cn not in cfg["chains"]: m.remove_chain(cn)                                  # Drop every chain not named for this target, including crystallographic partners and the ligand chains

        # ---------------------------------------------------------------------------------
        # Write, Then RE-READ And Verify: The receptor is written and then parsed back FROM
        # DISK, and the residue and chain counts are taken from the re-read copy rather than
        # from the in-memory object. This is the project's canonical guard: verify the
        # post-condition of the operation, do not assert the intention behind it. The size
        # assertion catches the specific failure where chain selection empties the model.
        # ---------------------------------------------------------------------------------
        rec = root/f"{name}_receptor.pdb"; st.write_pdb(str(rec))                           # Write the chain-selected receptor to the preparation directory under the target's name
        st2 = gemmi.read_structure(str(rec))                                                # Re-read the file that was just written, so every count below describes what is actually on disk
        naa = sum(1 for ch in st2[0] for r in ch if r.find_atom("CA","*"))                  # Count residues carrying an alpha carbon, which is the working definition of a polymer residue here
        nch = len([c for c in st2[0] if any(r.find_atom("CA","*") for r in c)])             # Count chains that contain at least one polymer residue, confirming the intended chain selection survived the write
        line.append(f"prot={naa}aa/{nch}ch")                                                # Record the verified size and chain count in the report line, so a wrong construct is visible immediately
        assert naa > 60, f"receptor too small ({naa} aa)"                                   # Catch the failure mode where chain selection matched nothing and left an essentially empty receptor
        np.save(root/f"{name}_centre.npy", ctr)                                             # Persist the pocket centre only after the receptor has been verified, so centre and receptor are always mutually consistent

        # ---------------------------------------------------------------------------------
        # One Ligand From ChEMBL: The final link in the chain. Retrieving a single activity
        # proves the endpoint answers for this target with the assay type the campaign will
        # request, and parsing the returned structure proves RDKit can sanitise it — the same
        # pre-condition whose absence lost three of 94 CDK2 inputs mid-run.
        # ---------------------------------------------------------------------------------
        B="https://www.ebi.ac.uk/chembl/api/data"                                           # Base URL of the ChEMBL REST API, identical to the one build_campaign.py pages against
        d=json.load(U.urlopen(f"{B}/activity?target_chembl_id={cfg['chembl']}&standard_type={cfg['stype']}"  # Request a handful of activities for this target under the exact assay type the campaign will use
                              f"&pchembl_value__isnull=false&format=json&limit=5", timeout=30))
        smi=[a["canonical_smiles"] for a in d["activities"] if a.get("canonical_smiles")][0]  # Take the first returned structure, which indexes out of range if the endpoint answered with nothing usable
        assert Chem.MolFromSmiles(smi) is not None, "ChEMBL SMILES unparseable"             # Prove RDKit can sanitise a real structure from this target, the pre-condition that lost three CDK2 inputs once
        line.append("chembl=OK")                                                            # Record that the activity endpoint and the parser both answered for this target
        print("  " + "  ".join(line), flush=True)                                           # Emit the assembled per-target report line, flushed so progress survives an interrupted session

    # -------------------------------------------------------------------------------------
    # Record The Failure And Continue: A preflight exists to enumerate every problem in one
    # pass, so a failing target clears the campaign verdict and reports its own exception
    # rather than aborting the remaining targets and forcing seven sequential iterations.
    # -------------------------------------------------------------------------------------
    except Exception as e:                                                                  # Catch anything this target raised, since the goal is a complete inventory of faults rather than the first one
        ok_all = False; print(f"  {name:9s} {pid}  FAIL: {e}", flush=True)                  # Clear the campaign verdict and report which target failed and why, flushed immediately

# -----------------------------------------------------------------------------------------
# Campaign Verdict: One unambiguous line stating whether the seven-target chain is ready. The
# message names the remedy rather than merely reporting a state, so a failed preflight tells
# the reader what to do next instead of only what went wrong.
# -----------------------------------------------------------------------------------------
print("\nPREFLIGHT", "PASSED — receptors and centres written to prep/" if ok_all else "FAILED — fix before the campaign")  # Final verdict for the whole preflight, gating whether the ~7 h campaign may be launched at all
