#!/usr/bin/env python3
"""Build a SHA-bound correction catalog without overwriting the historical census.

Hold m1,m3 fixed. Solve the eight periodic residuals and the selected event
together for x1,v1,v2,T,m2; never leave the original published cell.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mpmath as mp

from threebody_atlas.precise_flow import DPS, chart, converged, flow


@mp.workdps(DPS)
def refine(row):
    mode = row["event_mode"]
    m3 = mp.mpf(str(row["masses"][2]))
    y = chart(row)
    lo, hi = sorted(mp.mpf(str(v)) for v in row["source_m2_bracket"])
    free = (0, 1, 2, 3, 5)

    def residual(z):
        f = flow(z, m3, levels=16, fraction="0.18")
        return mp.matrix(f.residual + [f.event(mode)])

    # Local chord iteration. A fixed high-precision finite-difference Jacobian
    # suffices close to a root. Reject extrapolation and non-convergence.
    for i in range(10):
        if not lo <= y[5] <= hi:
            raise RuntimeError(f"cell {row['cell_id']}: left m2 bracket")
        r = residual(y)
        if mp.norm(r) < mp.mpf("1e-18"):
            break
        if i == 0:
            h = mp.mpf("1e-12")
            jac = mp.matrix(9, 5)
            for column, j in enumerate(free):
                trial = y.copy()
                trial[j] += h
                jac[:, column] = (residual(trial) - r) / h
        dy, _ = mp.qr_solve(jac, -r)
        for j, d in zip(free, dy, strict=True):
            y[j] += d
    else:
        raise RuntimeError(f"cell {row['cell_id']}: localization failed")

    coords = [mp.nstr(v, 38) for v in y]
    result = {
        k: row[k]
        for k in ("cell_id", "event_mode", "orientation", "published_labels", "source_m2_bracket")
    }
    result.update(zip(("x1", "v1", "v2", "period"), coords[:4], strict=True))
    result["masses"] = [*coords[4:], str(m3)]
    # Report the flow at the actual serialized parameters.
    f = converged(chart(result), m3, [mode])
    event = f.event(mode)
    if not (abs(event) <= mp.mpf("1e-10") and f.closure <= mp.mpf("1e-7")):
        raise RuntimeError(f"cell {row['cell_id']}: missed gate after serialization")
    result.update(
        estimator="mpmath",
        status="ok",
        passed=True,
        iterations=i,
        event=float(event),
        closure=float(f.closure),
        alpha=mp.nstr(f.alpha, 32),
        beta=mp.nstr(f.beta, 32),
        discriminant=mp.nstr(f.discriminant, 32),
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cell", action="append", type=int, required=True)
    args = parser.parse_args()
    data = args.roots.read_bytes()
    base = {row["cell_id"]: row for row in json.loads(data)["roots"]}
    selected = [base[k] for k in sorted(set(args.cell))]
    with ProcessPoolExecutor(max_workers=min(16, len(selected))) as pool:
        roots = list(pool.map(refine, selected))
    record = {
        "schema": "atlas.v1.mixed-source-refinements/1",
        "source_roots": str(args.roots),
        "source_roots_sha256": hashlib.sha256(data).hexdigest(),
        "method": "in-bracket mpmath shooting + event; extrapolated Verlet",
        "dps": DPS,
        "roots": roots,
    }
    args.output.write_text(json.dumps(record, indent=2) + "\n")
    for row in roots:
        print(row["cell_id"], row["event"], row["closure"])


if __name__ == "__main__":
    main()
