"""Offline smoke test: no IBM Quantum account, no simulator runs."""
import importlib.util
from pathlib import Path

import pandas as pd

PROJECT = next(p for p in Path(__file__).resolve().parent.parent.iterdir() if p.name.startswith("QClearance - "))


def test_exact_ising_ground_state_matches_archived_schedule():
    spec = importlib.util.spec_from_file_location("qaoa", PROJECT / "src" / "03_quantum_polypharmacy_qaoa.py")
    qaoa = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(qaoa)
    df_poly = pd.read_csv(PROJECT / "data" / "master_polypharmacy_10drug_inputs.csv")
    h_vec, j_mat = qaoa.build_10drug_ising_couplings(df_poly)
    archived = pd.read_csv(PROJECT / "results" / "03_polypharmacy_qaoa" / "polypharmacy_10drug_schedule.csv")
    assert qaoa.exact_ising_spectrum(h_vec, j_mat)["opt_spins"] == archived["optimal_spin"].tolist()
