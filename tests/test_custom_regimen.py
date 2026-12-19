"""Offline smoke tests: no IBM Quantum account, no simulator runs."""
import importlib.util
from pathlib import Path

import pandas as pd
import pytest

PROJECT = next(p for p in Path(__file__).resolve().parent.parent.iterdir() if p.name.startswith("QClearance - "))


@pytest.fixture(scope="module")
def qaoa():
    spec = importlib.util.spec_from_file_location("qaoa", PROJECT / "src" / "03_quantum_polypharmacy_qaoa.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_custom_regimen_reproduces_archived_10drug_schedule(qaoa, tmp_path):
    sched = qaoa.schedule_custom_regimen(PROJECT / "data" / "master_polypharmacy_10drug_inputs.csv", tmp_path)
    archived = pd.read_csv(PROJECT / "results" / "03_polypharmacy_qaoa" / "polypharmacy_10drug_schedule.csv")
    assert sched["assigned_window"].tolist() == archived["assigned_window"].tolist()
    assert (tmp_path / "custom_regimen_summary.json").exists()


def test_custom_regimen_minimal_columns_and_validation(qaoa, tmp_path):
    ok = tmp_path / "ok.csv"
    ok.write_text("drug_name,therapeutic_conc_uM,extracted_potency_uM\nA,0.2,3\nB,0.5,0.03\nC,0.1,5\n")
    sched = qaoa.schedule_custom_regimen(ok, tmp_path / "out")
    assert sched["assigned_window"].iloc[0] == "08:00 Morning"  # anchor is pinned
    assert sched["assigned_window"].iloc[1] == "20:00 Evening"  # strong inhibitor is separated

    bad = tmp_path / "bad.csv"
    bad.write_text("drug_name,therapeutic_conc_uM,extracted_potency_uM\nA,0.2,0\nB,0.5,0.03\n")
    with pytest.raises(ValueError, match="extracted_potency_uM"):
        qaoa.schedule_custom_regimen(bad, tmp_path / "out")
