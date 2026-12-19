"""Offline test: no IBM Quantum account, no job."""
import importlib.util
from pathlib import Path

PROJECT = next(p for p in Path(__file__).resolve().parent.parent.iterdir() if p.name.startswith("QClearance - "))


def test_offline_calibration_screening_matches_hardware_run():
    spec = importlib.util.spec_from_file_location("screened", PROJECT / "src" / "05_ibm_vqlds_readout_screened.py")
    scr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scr)
    csv = next((PROJECT / "device calibrations IBM").glob("2 *.csv"))
    chain, meas_errs, cz_errs, excluded = scr.select_readout_screened_8q_chain(
        scr.backend_from_calibration_csv(csv, "ibm_marrakesh")
    )
    assert excluded == [86, 87]
    assert chain == [44, 43, 56, 63, 64, 65, 77, 85]  # the chain job dblfd858ft8s738t086g ran on
    assert len(cz_errs) == 7 and max(meas_errs) < 0.04
