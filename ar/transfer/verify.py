"""Verify the transfer study. Comparisons run after isolated worker processes."""
from pathlib import Path
import hashlib
import sys

import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
mode = sys.argv[1] if len(sys.argv) > 1 else "check"
run = Path(sys.argv[2]) if len(sys.argv) > 2 else root


def hashes():
    for line in (root / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed input: {name}")
    print("OK: archived inputs and results")


def diagnostics():
    for table, keys, fields in [
        ("local_jacobian", ["case", "method"], ["rho", "rho2", "weighted_norm"]),
        ("critical", ["case", "factor"], ["critical", "rho", "near_real"]),
        ("azimuth", ["case", "mode", "mean_constraint"], ["rho", "weighted_norm"]),
    ]:
        def read(directory):
            return pd.read_csv(directory / f"{table}.csv").set_index(keys).sort_index()[fields]
        actual = read(run / "arprinciple")
        expected = read(root / "prior")
        pd.testing.assert_frame_equal(actual, expected, rtol=1e-6, atol=1e-8)
        print(f"OK: {table}, {len(actual)} rows")
    print("OK: fixed-T subproblem only")


def baseline():
    with np.load(run / "physics/part/physics_87.npz") as p, \
         np.load(run / "arprinciple/part/part-recover_87.npz") as r, \
         np.load(root / "prior/physics_87.npz") as ref_p, \
         np.load(root / "power/frozen.npz") as ref_r:
        assert p["A"].shape == (56, 9)
        np.testing.assert_array_equal(p["A"], r["A"])
        np.testing.assert_allclose(p["c6"], ref_p["c6"], rtol=1e-6, atol=1e-8)
        np.testing.assert_allclose(r["c5"], ref_r["part-recover_87"], rtol=1e-6, atol=1e-8)
    print("OK: seed 87, matching points, physics c6 and recovery c5 reproduced")


def evaluation():
    with np.load(run / "arprinciple/nine.npz") as bank:
        assert bank["x"].shape == (9, 4, 12, 18)
        assert np.isfinite(bank["x"]).all()
        np.testing.assert_allclose(bank["P"][:, 0], [7.5, 11.5, 15.5] + [11.5]*6)
    sector = pd.read_csv(run / "sector/sector.csv")
    contrast = pd.read_csv(run / "sector/contrast.csv")
    assert len(sector) == 16 and (sector.balance < 2e-7).all()
    for grid in ("M", "V"):
        a = sector.query("grid == @grid and t == 1 and sign == 1")
        assert sorted(a["shift"]) == [0, 1]
        np.testing.assert_allclose(a.flux, a.flux.iloc[0], rtol=1e-8)
    for grid, value in [("V", -1.56874), ("M", -1.49557), ("wall", -.51046)]:
        row = contrast.query("stage == @grid and t == 1")
        np.testing.assert_allclose(row.dU_pp.item(), value, atol=.0001)
    control = pd.read_csv(run / "power/control.csv")
    ref = control.query("method == 'reference'")
    assert len(ref) == 4 and (ref.maxP_mismatch < 1e-8).all()
    assert (ref.exactI_pct * ref.exactP_pct < 0).all()
    v = ref.query("grid_or_seed == 'V'").sort_values("pair")
    np.testing.assert_allclose(v.exactP_pct, [.038038, -.021430], atol=.0001)
    frozen = control.query("method == 'frozen_self'")
    assert (frozen.exactI_pct * frozen.exactP_pct < 0).groupby(frozen.pair).sum().tolist() == [1, 3]
    forecast = pd.read_csv(run / "power/self.csv")
    cols = ["pair", "grid_or_seed", "exactI_pct", "exactP_pct"]
    np.testing.assert_allclose(forecast[cols].astype(float), frozen[cols].astype(float), atol=1e-8)
    assert len(pd.read_csv(run / "power/solves.csv")) == 24
    print("OK: 9 equilibria, 16 sector and 24 power cases, rotation and sign checks")


if __name__ == "__main__":
    {"hashes": hashes, "baseline": baseline, "diagnostics": diagnostics,
     "check": evaluation, "evaluate": evaluation}[mode]()
