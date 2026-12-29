#!/usr/bin/env python3
"""Launch the four local event-curve germs from one canonical mixed organizer.

The canonical BigFloat record supplies the organizer itself.  For each of the
two smooth event equations, a frozen localized catalog root supplies only the
orientation of the local tangent.  Two signed pseudo-arclength correctors are
then launched from the organizer.  The output is accepted only when both
directions are distinct in the mass plane and every new solution satisfies the
frozen event and periodic-closure gates.

The independent float64 seed for the centre comes from the accompanying
screen artifact, under either ``direct_candidate`` (the wall-continuation
screen) or ``direct_mixed_vertex_retry`` (the junction screen's own direct
solve).  Both are float64 pipelines that never read the canonical BigFloat
chart.  That is what makes the 1e-4 centre/organizer agreement check below an
independent cross-pipeline test.  Seeding the centre FROM the canonical chart
would make the same check near-tautological; do not do it without stamping the
provenance and withdrawing the independence claim.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import mpmath as mp
import numpy as np

from threebody_atlas.critical_manifold import critical_predictor
from threebody_atlas.jax_diffrax import adaptive_mixed_system_and_jacobian
from threebody_atlas.precise_flow import DPS, chart, converged, flow

MODES = ("plus_one", "minus_one")
EVENT_GATE = 2e-8
CLOSURE_GATE = 1e-7
# Every float64 screen key that can supply an INDEPENDENT mixed-vertex centre,
# in priority order.  ``direct_candidate`` is the wall-continuation screen
# (scripts/locate_secondary_right_mixed.py); ``direct_mixed_vertex_retry`` is
# the junction screen's own final direct solve
# (scripts/trace_junction_organizer.py, replayed by
# scripts/retry_direct_mixed_vertex.py).  Both are seeded from a float64
# pipeline that never reads the canonical BigFloat chart, so the 1e-4
# agreement check below stays a genuine independent-agreement test.
CANDIDATE_KEYS = ("direct_candidate", "direct_mixed_vertex_retry")
# Gauss-Newton CONDITIONING for the centre refinement, tried in this fixed order.
# Neither entry is a gate: whichever weighting is used, the refined centre is
# accepted only if it clears CLOSURE_GATE and EVENT_GATE below, unchanged.
CENTER_CLOSURE_SCALES = (1e-6, 1e-4)
ACCEPTED_CANDIDATE_STATUSES = frozenset({"accepted_screening_candidate", "accepted", "passed"})
REQUIRED_CANDIDATE_FIELDS = ("x1", "v1", "v2", "period")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@mp.workdps(DPS)
def localized(row: dict[str, Any], mode: str) -> np.ndarray:
    """Check the stored chart as-is, before using it to orient a secant."""
    y = chart(row)
    result = converged(y, str(row["masses"][2]), [mode])
    closure = result.closure
    value = result.event(mode)
    if closure > CLOSURE_GATE or abs(value) > EVENT_GATE:
        raise SystemExit(
            f"source cell {row.get('cell_id')} fails frozen gates after reevaluation: "
            f"closure={float(closure):.3e} event={float(value):.3e}"
        )
    return np.asarray(y, dtype=float)


def refined_sources(roots_path, selected, refinements_path):
    """Apply an explicit, hash-bound overlay; the census is a historical measurement."""
    catalog = json.loads(refinements_path.read_bytes())
    if catalog["source_roots_sha256"] != sha256_file(roots_path):
        raise SystemExit("refinements do not belong to this census")
    rows = {r["cell_id"]: r for r in catalog["roots"]}
    if len(rows) != len(catalog["roots"]):
        raise SystemExit("duplicate refined cell")
    for cell, old in selected.items():
        new = rows.get(cell)
        lo, hi = sorted(old["source_m2_bracket"])
        if (
            not new
            or new["event_mode"] != old["event_mode"]
            or float(new["masses"][0]) != old["masses"][0]
            or float(new["masses"][2]) != old["masses"][2]
            or not lo <= float(new["masses"][1]) <= hi
        ):
            raise SystemExit(f"missing or incompatible refinement for cell {cell}")
    return {cell: rows[cell] for cell in selected}


@mp.workdps(DPS)
def correct(
    seed,
    m3,
    modes,
    closure_scale,
    *,
    predictor=None,
    arc_gradient=None,
    arc_scale=None,
    mass_center=None,
):
    """Gauss-Newton on the direct-vertex or augmented critical system.

    Same residual blocks as solve_direct_vertex / advance_augmented_critical.
    JAX provides *only* derivatives. Use mp for the residuals and QR, and
    repeat the flow at two resolutions on the actual serialized chart.
    """
    y = [mp.mpf(str(v)) for v in seed]
    origin = mp.matrix([mp.mpf(str(v)) for v in predictor]) if predictor is not None else None
    weights = [closure_scale] * 8 + [2e-4] * len(modes)
    if arc_gradient is not None:
        weights.append(arc_scale)
    indices = list(range(8)) + [8 + MODES.index(mode) for mode in modes]
    for _ in range(12):
        f = flow(y, str(m3))
        residual = f.residual + [f.event(mode) for mode in modes]
        if arc_gradient is not None:
            residual.append(mp.fdot(arc_gradient, mp.matrix(y) - origin))
        if mp.norm(residual) < mp.mpf("1e-13"):
            break
        _, joint = adaptive_mixed_system_and_jacobian(np.asarray(y, dtype=float), m3=m3)
        jac = joint[indices]
        if arc_gradient is not None:
            jac = np.vstack((jac, arc_gradient))
        rhs = mp.matrix([-r / w for r, w in zip(residual, weights, strict=True)])
        update, _ = mp.qr_solve(mp.matrix((jac / np.asarray(weights)[:, None]).tolist()), rhs)
        y = [v + d for v, d in zip(y, update, strict=True)]
        if mass_center is not None and any(
            abs(y[4 + i] - mass_center[i]) > 0.002 for i in range(2)
        ):
            raise RuntimeError("center refinement left the mass box")
        if not (
            -2 <= y[0] <= 2
            and abs(y[1]) <= 10
            and abs(y[2]) <= 10
            and 0.1 <= y[3] <= 20
            and all(0.5 <= m <= 1.5 for m in y[4:])
        ):
            raise RuntimeError("corrector left chart bounds")
    else:
        raise RuntimeError("high-precision corrector did not converge")

    # The germ schema uses JSON numbers. Do not report the smaller errors
    # at a private, unrounded iterate.
    vector = np.asarray(y, dtype=float)
    stored = [mp.mpf(str(float(v))) for v in vector]
    f = converged(stored, str(m3), modes)
    if f.closure > CLOSURE_GATE or any(abs(f.event(m)) > EVENT_GATE for m in modes):
        raise RuntimeError("serialized chart misses frozen closure or event gate")
    return vector, f


def accepted_candidate(screen: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Return the first accepted independent float64 mixed-vertex candidate.

    Two float64 pipelines emit a mixed ``(alpha, beta) = (4, 4)`` candidate in
    the same six-variable chart, under two different keys.  Either is a valid
    centre seed; neither ever consults the canonical BigFloat organizer.
    """
    rejections: list[str] = []
    for key in CANDIDATE_KEYS:
        candidate = screen.get(key)
        if not isinstance(candidate, dict):
            continue
        status = str(candidate.get("status") or "")
        if candidate.get("success") is not True and status not in ACCEPTED_CANDIDATE_STATUSES:
            rejections.append(
                f"{key}: not accepted (success={candidate.get('success')!r} status={status!r})"
            )
            continue
        if len(candidate.get("masses") or []) < 3:
            rejections.append(f"{key}: needs three masses")
            continue
        missing = [field for field in REQUIRED_CANDIDATE_FIELDS if candidate.get(field) is None]
        if missing:
            rejections.append(f"{key}: missing chart fields {missing}")
            continue
        return key, candidate
    detail = "; ".join(rejections) if rejections else f"none of {list(CANDIDATE_KEYS)} present"
    raise SystemExit(f"screen record needs an accepted direct mixed candidate ({detail})")


def center_points(
    screen: dict[str, Any], canonical: dict[str, Any]
) -> tuple[np.ndarray, float, str, float]:
    """Refine the independent screen and compare to (never seed from) the organizer."""
    if canonical.get("passed") is not True:
        raise SystemExit("canonical organizer record is not passed")
    candidate_key, candidate = accepted_candidate(screen)
    masses = canonical.get("masses") or []
    candidate_masses = candidate.get("masses") or []
    if len(masses) < 3:
        raise SystemExit("canonical organizer record needs three masses")
    seed = np.asarray(
        [
            candidate["x1"],
            candidate["v1"],
            candidate["v2"],
            candidate["period"],
            candidate_masses[0],
            candidate_masses[1],
        ],
        dtype=float,
    )
    canonical_mass = np.asarray([float(masses[0]), float(masses[1])], dtype=float)
    candidate_mass = np.asarray(
        [float(candidate_masses[0]), float(candidate_masses[1])], dtype=float
    )
    initial_shift = float(np.linalg.norm(candidate_mass - canonical_mass))
    if not initial_shift <= 1e-4:
        raise SystemExit(
            f"Float64 mixed seed is not bound to the canonical organizer: {initial_shift:.3e}"
        )
    failures: list[str] = []
    for closure_scale in CENTER_CLOSURE_SCALES:
        try:
            vector, f = correct(
                seed, float(masses[2]), MODES, closure_scale, mass_center=canonical_mass
            )
            if mp.hypot(f.alpha - 4, f.beta - 4) > 2e-8:
                raise RuntimeError("missed mixed invariant target")
        except RuntimeError as exc:
            failures.append(f"closure_scale={closure_scale:.0e}: {exc}")
            continue
        refined_shift = float(np.linalg.norm(vector[4:] - canonical_mass))
        if not refined_shift <= 1e-4:
            raise SystemExit(f"refined center left the canonical organizer: {refined_shift:.3e}")
        return vector, refined_shift, candidate_key, float(closure_scale)
    raise SystemExit("mixed center refinement failed: " + "; ".join(failures))


def trace_germ(
    source,
    center,
    mode,
    m3,
    *,
    mixed_node,
    direction,
    source_cell_id,
    canonical_mass,
    signed_step,
) -> dict[str, Any]:
    predictor, tangent, scales = critical_predictor(source, center, signed_step)
    # Start on the periodic family, not at a potentially badly non-periodic
    # secant extrapolation. The first linear solve projects the displacement
    # onto the local tangent. The signed target hyperplane never changes.
    gradient = tangent / scales
    y, f = correct(
        center,
        m3,
        (mode,),
        1e-6,
        predictor=predictor,
        arc_gradient=gradient,
        arc_scale=max(abs(signed_step), 1e-4),
    )
    arc = float(np.dot(y - predictor, gradient))
    if abs(arc) > 5e-5:
        raise RuntimeError(f"augmented critical correction missed arc gate: {arc}")
    return {
        "mixed_node": mixed_node,
        "event_mode": mode,
        "direction": direction,
        "status": "traced",
        "ends_on": mixed_node,
        "masses": [float(y[4]), float(y[5]), m3],
        "x1": float(y[0]),
        "v1": float(y[1]),
        "v2": float(y[2]),
        "period": float(y[3]),
        "closure": float(f.closure),
        "event": float(f.event(mode)),
        "arclength_residual": arc,
        "scaled_tangent": tangent.tolist(),
        "signed_arclength_step": float(signed_step),
        "source_cell_id": int(source_cell_id),
        "canonical_bound": True,
        "canonical_distance": float(np.linalg.norm(y[4:] - canonical_mass)),
        "canonical_bracketed": True,
    }


def directional_audit(germs: list[dict[str, Any]], canonical_mass: np.ndarray) -> dict[str, Any]:
    audit: dict[str, Any] = {}
    for mode in MODES:
        rows = {row["direction"]: row for row in germs if row["event_mode"] == mode}
        if set(rows) != {"+", "-"}:
            raise SystemExit(f"{mode} does not have exactly two signed germs")
        plus = np.asarray(rows["+"]["masses"][:2], dtype=float) - canonical_mass
        minus = np.asarray(rows["-"]["masses"][:2], dtype=float) - canonical_mass
        dot = float(np.dot(plus, minus))
        distances = [float(np.linalg.norm(plus)), float(np.linalg.norm(minus))]
        if dot >= 0.0:
            raise SystemExit(
                f"{mode} signed correctors do not leave the organizer in opposite mass directions"
            )
        audit[mode] = {
            "mass_displacement_dot_product": dot,
            "canonical_distances": distances,
            "opposite_mass_directions": True,
        }
    return audit


@mp.workdps(DPS)
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("roots_json")
    parser.add_argument("screen_json")
    parser.add_argument("canonical_json")
    parser.add_argument("output")
    parser.add_argument("--refinements", type=Path, help="SHA-bound source correction catalog")
    parser.add_argument("--mixed-node", required=True)
    parser.add_argument("--cell", action="append", type=int, required=True)
    parser.add_argument("--step", type=float, default=7.5e-4)
    parser.add_argument("--max-canonical-distance", type=float, default=0.008)
    parser.add_argument(
        "--min-canonical-distance",
        type=float,
        default=1e-5,
        help=(
            "reject a germ that is numerically indistinguishable from the organizer; a germ that "
            "never left the vertex is not a germ, it is the vertex reported twice"
        ),
    )
    args = parser.parse_args()
    if args.step <= 0.0:
        raise SystemExit("--step must be positive")
    if not 0.0 <= args.min_canonical_distance < args.max_canonical_distance:
        raise SystemExit("--min-canonical-distance must be below --max-canonical-distance")

    roots_path = Path(args.roots_json)
    screen_path = Path(args.screen_json)
    canonical_path = Path(args.canonical_json)
    roots_payload = json.loads(roots_path.read_text(encoding="utf-8"))
    screen = json.loads(screen_path.read_text(encoding="utf-8"))
    canonical = json.loads(canonical_path.read_text(encoding="utf-8"))
    selected = {
        int(row["cell_id"]): row
        for row in roots_payload.get("roots", [])
        if int(row.get("cell_id", -1)) in set(args.cell)
    }
    if set(selected) != set(args.cell):
        raise SystemExit(
            f"missing requested source cells: {sorted(set(args.cell) - set(selected))}"
        )
    if args.refinements:
        selected = refined_sources(roots_path, selected, args.refinements)
    by_mode = {str(row.get("event_mode")): row for row in selected.values()}
    if len(selected) != len(MODES) or set(by_mode) != set(MODES):
        raise SystemExit(
            f"source cells must supply one root for each of {MODES}: {sorted(by_mode)}"
        )

    center, center_shift, center_seed_source, center_closure_scale = center_points(
        screen, canonical
    )
    center_mass = center[4:]
    canonical_mass = np.asarray(
        [float(canonical["masses"][0]), float(canonical["masses"][1])],
        dtype=float,
    )
    germs: list[dict[str, Any]] = []
    for mode in MODES:
        if float(by_mode[mode]["masses"][2]) != float(canonical["masses"][2]):
            raise SystemExit("source and organizer m3 differ")
        source = localized(by_mode[mode], mode)
        for direction, signed_step in (("+", args.step), ("-", -args.step)):
            germ = trace_germ(
                source,
                center,
                mode,
                float(canonical["masses"][2]),
                mixed_node=args.mixed_node,
                direction=direction,
                source_cell_id=int(by_mode[mode]["cell_id"]),
                canonical_mass=canonical_mass,
                signed_step=signed_step,
            )
            if germ["closure"] > CLOSURE_GATE or abs(germ["event"]) > EVENT_GATE:
                raise SystemExit(f"{mode}:{direction} misses the frozen numerical gates")
            if germ["canonical_distance"] > args.max_canonical_distance:
                raise SystemExit(
                    f"{mode}:{direction} leaves the local germ radius: "
                    f"{germ['canonical_distance']:.3e} > {args.max_canonical_distance:.3e}; "
                    "re-run this organizer at a smaller --step"
                )
            if germ["canonical_distance"] < args.min_canonical_distance:
                raise SystemExit(
                    f"{mode}:{direction} is degenerate at the organizer: "
                    f"{germ['canonical_distance']:.3e} < {args.min_canonical_distance:.3e}; "
                    "re-run this organizer at a larger --step"
                )
            germs.append(germ)

    audit = directional_audit(germs, center_mass)
    record = {
        "schema": "atlas.v1.mixed-germs/1",
        "claim_status": (
            "four canonical-centered mpmath-corrected pseudo-arclength germs; organizer truth is supplied "
            "by the independently reproduced canonical artifact"
        ),
        "passed": True,
        "mixed_node": args.mixed_node,
        "canonical_masses": [float(value) for value in canonical_mass] + [1.0],
        "float64_center_masses": [float(value) for value in center_mass] + [1.0],
        "center_shift_from_canonical": center_shift,
        "center_seed_source": center_seed_source,
        "center_seed_independent_of_canonical": True,
        "center_residual_closure_scale": center_closure_scale,
        "frozen_gates": {"event": EVENT_GATE, "closure": CLOSURE_GATE},
        "germ_radius_bounds": {
            "min_canonical_distance": float(args.min_canonical_distance),
            "max_canonical_distance": float(args.max_canonical_distance),
        },
        "signed_arclength_step": float(args.step),
        "gate_evaluator": {"method": "mpmath extrapolated Verlet", "dps": DPS},
        "source_roots": str(roots_path),
        "source_roots_sha256": sha256_file(roots_path),
        "screen": str(screen_path),
        "screen_sha256": sha256_file(screen_path),
        "canonical": str(canonical_path),
        "canonical_sha256": sha256_file(canonical_path),
        "directional_audit": audit,
        "germs": germs,
    }
    if args.refinements:
        record["source_refinements"] = str(args.refinements)
        record["source_refinements_sha256"] = sha256_file(args.refinements)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "mixed_node": args.mixed_node,
                "germs": len(germs),
                "center_seed_source": center_seed_source,
                "center_residual_closure_scale": center_closure_scale,
                "center_shift_from_canonical": center_shift,
                "step": float(args.step),
                "max_closure": max(row["closure"] for row in germs),
                "max_event": max(abs(row["event"]) for row in germs),
                "min_canonical_distance": min(row["canonical_distance"] for row in germs),
                "max_canonical_distance": max(row["canonical_distance"] for row in germs),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
