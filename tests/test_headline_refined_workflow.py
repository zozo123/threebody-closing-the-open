"""Keep the headline-germ CI wired to the SHA-bound source corrections."""

from __future__ import annotations

import hashlib
import json
import shlex
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github/workflows/headline-mixed-germs.yml"
HISTORICAL = "research/evidence/V1_HYBRID_CRITICAL_ROOTS_2026-08-15.json"
REFINED = "research/evidence/V1_MIXED_REFINED_ROOTS_2026-12-29.json"


def test_headline_workflow_uses_bound_source_refinements() -> None:
    workflow = yaml.load(WORKFLOW.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
    steps = workflow["jobs"]["germs"]["steps"]
    run = next(step["run"] for step in steps if step.get("name", "").startswith("Trace four"))
    command = next(
        line for line in run.replace("\\\n", " ").splitlines()
        if "scripts/trace_canonical_mixed_germs.py" in line
    )
    args = shlex.split(command)
    assert HISTORICAL in args
    assert args[args.index("--refinements") + 1] == REFINED
    assert workflow["permissions"]["contents"] == "read"

    catalog = json.loads((ROOT / REFINED).read_text(encoding="utf-8"))
    assert catalog["source_roots"] == HISTORICAL
    assert catalog["source_roots_sha256"] == hashlib.sha256(
        (ROOT / HISTORICAL).read_bytes()
    ).hexdigest()
    cells = set()
    for line in run.splitlines():
        if line.strip().startswith("trace_germs ") and not line.strip().endswith("{"):
            _, _, _, plus, minus, _ = shlex.split(line)
            cells.update((int(plus), int(minus)))
    assert cells == {row["cell_id"] for row in catalog["roots"]}


def test_changes_to_bound_source_inputs_trigger_headline_workflow() -> None:
    workflow = yaml.load(WORKFLOW.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
    required = {
        HISTORICAL,
        REFINED,
        "scripts/refine_mixed_sources.py",
        "scripts/trace_canonical_mixed_germs.py",
        "src/threebody_atlas/precise_flow.py",
        "tests/test_headline_refined_workflow.py",
    }
    for event in ("pull_request", "push"):
        assert required <= set(workflow["on"][event]["paths"])
