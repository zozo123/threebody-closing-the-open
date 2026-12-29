"""Regression tests for the physical residuals, not for a passing BLAS path."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import mpmath as mp
import pytest

from threebody_atlas.high_precision_reduced import reduced_rhs_and_jacobian
from threebody_atlas.precise_flow import DPS, _accel, chart, converged

EVIDENCE = Path(__file__).resolve().parents[1] / "research/evidence"
BASE = EVIDENCE / "V1_HYBRID_CRITICAL_ROOTS_2026-08-15.json"
REFINED = EVIDENCE / "V1_MIXED_REFINED_ROOTS_2026-12-29.json"


def test_fixed_point_variational_acceleration_matches_mpmath():
    with mp.workdps(DPS):
        bits = mp.mp.prec
        masses = [mp.mpf(s) for s in ("0.928", "0.883", "1")]
        q = [mp.mpf(s) for s in ("-0.25", "0.10", "0.95", "-0.29")]
        phi = [mp.sin(i) for i in range(32)]
        rhs, jac = reduced_rhs_and_jacobian(q + [0] * 4, masses)
        expected = rhs[4:] + [
            mp.fsum(jac[i][k] * phi[8 * k + j] for k in range(4))
            for i in range(4, 8)
            for j in range(8)
        ]
        actual = _accel(
            [x.to_fixed(bits) for x in q + phi], [m.to_fixed(bits) for m in masses], bits
        )
        for x, y in zip(actual, expected, strict=True):
            assert abs(mp.ldexp(mp.mpf(x), -bits) - y) < mp.mpf("1e-49")


@pytest.mark.parametrize("cell,event", [(256, 7.82737674e-8), (594, 2.73433138e-8)])
def test_bad_sources_fail_at_published_decimals_and_refinements_pass(cell, event):
    original = next(row for row in json.loads(BASE.read_bytes())["roots"] if row["cell_id"] == cell)
    refined = next(
        row for row in json.loads(REFINED.read_bytes())["roots"] if row["cell_id"] == cell
    )
    with mp.workdps(DPS):
        before = converged(chart(original), 1, ["plus_one"])
        after = converged(chart(refined), 1, ["plus_one"])
        assert abs(before.event("plus_one") - event) < 1e-15
        assert before.event("plus_one") > 2e-8
        assert abs(after.event("plus_one")) < 1e-10
        assert after.closure <= 1e-7
        assert float(after.event("plus_one")) == refined["event"]
        assert float(after.closure) == refined["closure"]


def test_correction_catalog_is_bound_and_in_bracket():
    catalog = json.loads(REFINED.read_bytes())
    assert catalog["source_roots_sha256"] == hashlib.sha256(BASE.read_bytes()).hexdigest()
    base = {row["cell_id"]: row for row in json.loads(BASE.read_bytes())["roots"]}
    cells = set()
    for path in EVIDENCE.glob("V1_MIXED_GERMS_*_2026-08-16.json"):
        record = json.loads(path.read_bytes())
        assert (
            record["source_refinements_sha256"] == hashlib.sha256(REFINED.read_bytes()).hexdigest()
        )
        cells.update(g["source_cell_id"] for g in record["germs"])
    assert {row["cell_id"] for row in catalog["roots"]} == cells == {256, 260, 392, 396, 592, 594}
    for row in catalog["roots"]:
        original = base[row["cell_id"]]
        assert row["event_mode"] == original["event_mode"]
        m1, m2, m3 = map(float, row["masses"])
        assert (m1, m3) == (original["masses"][0], original["masses"][2])
        lo, hi = sorted(original["source_m2_bracket"])
        assert lo <= m2 <= hi
