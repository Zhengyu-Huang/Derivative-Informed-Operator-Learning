"""Verify all 96 frozen small-box endpoints and select by true SU2 feasibility.

This separate output tree leaves the surrogate search's selections untouched.
Every endpoint is eligible, including nonconverged or proxy-infeasible ones.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from . import optimize_risk as core
from .data_utility import (SU2EndpointRunner, saved_path, _last_match, _read_numeric_csv,
                           canonicalize_surface, pressure_force_coefficients,
                           pressure_moment_coefficient)

# Completed studies retain their original source inventory. New runs also bind
# the data-path and input-validation code extracted from the original modules.
_ORIGINAL_SOURCES = ("verify_all_candidates.py", "optimize_risk.py", "data_utility.py")
_VERIFICATION_SOURCES = (*_ORIGINAL_SOURCES, "optimization_inputs.py", "archives.py")

TOLERANCE = 1e-4
OUTPUT_NAME = "selection_all_candidates_su2"
RAW_FILES = ("candidate_input.json", "deform.cfg", "flow.cfg", "deform.log",
             "flow.log", "surface_flow.csv", "history.csv", "summary.json", "endpoint.npz")


def _digest(document):
    return hashlib.sha256(json.dumps(document, sort_keys=True, allow_nan=False,
                                     separators=(",", ":")).encode()).hexdigest()


def _child(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Candidate evidence path leaves its output directory")
    return path


def _evidence(output, raw):
    return {path.relative_to(output).as_posix(): core._sha256(path)
            for name in RAW_FILES if (path := raw / name).is_file()}


def _su2_values(summary, thickness):
    names = ("drag", "lift", "moment_z", "residual_log10")
    values = {name: float(summary[name]) for name in names}
    if not all(math.isfinite(v) for v in (*values.values(), thickness)):
        raise ValueError("Nonfinite SU2 coefficient, residual or thickness")
    margins = {"lift": values["lift"] - .327, "moment_z": values["moment_z"],
               "maximum_thickness": float(thickness) - .12}
    return {"quality_pass": True, **values, "iterations": int(summary["iterations"]),
            "maximum_thickness": float(thickness), "margins": margins,
            "feasible": all(v >= -TOLERANCE for v in margins.values())}


def _audit_raw(runner, raw, amplitudes):
    """Reconstruct accepted values from raw evidence, including on resume."""
    summary = core._read_json(raw / "summary.json")
    if (summary.get("success") is not True
            or not np.array_equal(np.asarray(summary.get("amplitudes", [])), amplitudes)):
        raise ValueError("SU2 result belongs to another physical design")
    for name, flow in (("deform.cfg", False), ("flow.cfg", True)):
        if (raw / name).read_text(encoding="utf-8") != runner._render_config(amplitudes, flow=flow):
            raise ValueError(f"SU2 raw configuration changed: {name}")
    history = _read_numeric_csv(raw / "history.csv")
    for column, key in (("CL", "lift"), ("CD", "drag"), ("CMz", "moment_z"), ("rms[Rho]", "residual_log10")):
        if not math.isfinite(float(history[column][-1])) or float(history[column][-1]) != float(summary[key]):
            raise ValueError(f"SU2 summary differs from raw {column}")
    if int(history["Inner_Iter"][-1]) + 1 != int(summary["iterations"]):
        raise ValueError("SU2 iteration count differs from raw history")
    deformation = (raw / "deform.log").read_text(encoding="utf-8", errors="replace")
    flow = (raw / "flow.log").read_text(encoding="utf-8", errors="replace")
    error = _last_match(r"Error:\s*([+\-0-9.eE]+)", deformation)
    area = _last_match(r"Min\. area:\s*([+\-0-9.eE]+)", deformation)
    if ("Exit Success" not in deformation or "Exit Success" not in flow
            or error is None or area is None or not math.isfinite(error) or not math.isfinite(area)
            or error != float(summary["deformation_error"]) or area != float(summary["minimum_cell_area"])
            or error > 1e-8 or area <= 0 or float(summary["residual_log10"]) > runner.residual_limit):
        raise ValueError("Saved SU2 endpoint fails its mesh/flow quality gate")
    surface = _read_numeric_csv(raw / "surface_flow.csv")
    geometry, pressure = canonicalize_surface(surface, runner.points_per_branch)
    with np.load(raw / "endpoint.npz", allow_pickle=False) as saved:
        if (not np.allclose(geometry, saved["geometry"], rtol=0, atol=1e-12)
                or not np.allclose(pressure, saved["pressure"], rtol=0, atol=1e-12)
                or np.min(geometry[0] - geometry[1]) <= 0):
            raise ValueError("Saved SU2 arrays differ from the raw pressure surface")
    lift, drag = pressure_force_coefficients(surface, runner.aoa_deg)
    for value, name in ((lift, "lift"), (drag, "drag")):
        relative = abs(value - summary[name]) / max(abs(summary[name]), np.finfo(float).eps)
        if not math.isfinite(relative) or relative > 1e-7:
            raise ValueError("Saved SU2 pressure force integration failed")
    moment = pressure_moment_coefficient(surface, runner.moment_reference_x, runner.moment_reference_y)
    absolute = abs(moment - summary["moment_z"])
    relative = absolute / max(abs(summary["moment_z"]), np.finfo(float).eps)
    if not math.isfinite(relative) or (relative > 5e-3 and absolute > 5e-5):
        raise ValueError("Saved SU2 pressure moment integration failed")
    # This helper interpolates the raw surface at 8192 x positions per branch.
    return _su2_values(summary, core._su2_surface_maximum_thickness(raw))


def select_candidate(candidates):
    eligible = [row for row in candidates if row["verification_status"] == "verified"
                and row["su2"].get("quality_pass") is True and row["su2"].get("feasible") is True
                and math.isfinite(float(row["su2"]["drag"]))]
    return min(eligible, key=lambda row: (row["su2"]["drag"], row["start_index"])) if eligible else None


def _validate_result(output, runner, document, fingerprint, record):
    content = {key: value for key, value in document.items() if key != "result_sha256"}
    if document.get("result_sha256") != _digest(content):
        raise ValueError("Committed candidate result SHA changed")
    if (document.get("fingerprint") != fingerprint or document.get("start_index") != record["start_index"]
            or document.get("optimizer") != record["optimizer"]
            or document.get("surrogate") != record["surrogate"]):
        raise ValueError("Committed candidate belongs to different frozen inputs")
    raw = _child(output, document["raw_path"])
    evidence = document["evidence"]
    if not evidence or evidence != _evidence(output, raw):
        raise ValueError("Committed candidate raw evidence SHA changed")
    if core._read_json(raw / "candidate_input.json") != fingerprint:
        raise ValueError("Candidate raw identity differs")
    if document["verification_status"] == "verified":
        if document["su2"] != _audit_raw(runner, raw, np.asarray(record["physical_design_variables"])):
            raise ValueError("Committed SU2 values differ from raw evidence")
    elif document["verification_status"] == "quality_failed":
        su2 = document["su2"]
        if (su2.get("quality_pass") is not False or su2.get("feasible") is not None
                or not core._is_candidate_quality_failure(RuntimeError(su2.get("failure_reason", "")))):
            raise ValueError("Unrecognized committed quality failure")
    else:
        raise ValueError("Unknown candidate verification status")


def _run_candidate(output, runner, fingerprint, record, counters):
    directory = output / f"x{fingerprint['scale']}" / fingerprint["arm"] / f"start_{record['start_index']:02d}"
    completed = directory / "result.json"
    if completed.exists():
        document = core._read_json(completed)
        _validate_result(output, runner, document, fingerprint, record)
        counters["resumed_results"] += 1
        return document
    point = np.asarray(record["physical_design_variables"], dtype=np.float64)
    raw = None
    for attempt in sorted((directory / "raw").glob("attempt_*")):
        identity, summary = attempt / "candidate_input.json", attempt / "summary.json"
        if (identity.is_file() and summary.is_file() and core._read_json(identity) == fingerprint
                and core._read_json(summary).get("success") is True):
            raw = attempt
            counters["reused_uncommitted_successes"] += 1
            break
    status = "verified"
    if raw is None:
        raw = core._next_attempt(directory)
        raw.mkdir(parents=True, exist_ok=False)
        core._write_once(raw / "candidate_input.json", fingerprint)
        counters["solver_calls_this_invocation"] += 1
        try:
            runner.run(point, raw)
        except RuntimeError as error:
            if not core._is_candidate_quality_failure(error):
                raise
            status, su2 = "quality_failed", core._quality_failure(error)
    if status == "verified":
        su2 = _audit_raw(runner, raw, point)
    document = {"schema_version": 1, "fingerprint": fingerprint, "start_index": record["start_index"],
                "physical_design_variables": record["physical_design_variables"],
                "optimizer": record["optimizer"], "surrogate": record["surrogate"],
                "verification_status": status, "su2": su2,
                "raw_path": raw.relative_to(output).as_posix(), "evidence": _evidence(output, raw)}
    document["result_sha256"] = _digest(document)
    _validate_result(output, runner, document, fingerprint, record)
    core._write_once(completed, document)
    return document


def _group_result(output, scale, arm, records, search_hash):
    if len(records) != 8 or [row["start_index"] for row in records] != list(range(8)):
        raise ValueError("True selection requires all eight ordered endpoints")
    selected = select_candidate(records)
    return {"scale": scale, "arm": arm, "sample_size": 3072 * scale,
            **{key: records[0]["fingerprint"][key] for key in
               ("linearization_point", "algorithm_version", "training_root")
               if key in records[0].get("fingerprint", {})},
            "source_search_sha256": search_hash, "candidates": records,
            "candidate_files": [{"file": f"x{scale}/{arm}/start_{row['start_index']:02d}/result.json",
                                  "sha256": core._sha256(output / f"x{scale}" / arm / f"start_{row['start_index']:02d}" / "result.json")}
                                 for row in records],
            "counts": {"completed": 8, "physical_feasible": sum(r["su2"].get("feasible") is True for r in records),
                       "quality_failed": sum(r["verification_status"] == "quality_failed" for r in records)},
            "selection_status": "selected" if selected is not None else "no_feasible_candidate",
            "selected_start_index": None if selected is None else selected["start_index"],
            "selected_candidate": selected}


def _candidate_fingerprint(plan, plan_hash, scale, arm, record, search_hash):
    return {"scale": scale, "arm": arm, "start_index": record["start_index"],
            "plan_sha256": plan_hash, "source_search_sha256": search_hash,
            "physical_design_variables": record["physical_design_variables"],
            **(plan["model_selection"]["arms"][arm] if "model_selection" in plan else {})}


def _prepare(data_root, search_root, **model_selection):
    inputs = core.prepare_inputs(data_root, **model_selection)
    frozen = core._load_frozen(search_root, inputs)
    limits = inputs.config["optimization"]["constraints"]
    if (limits["CL_min"] != .327 or limits["CMz_min"] != 0
            or limits["maximum_thickness_over_chord_min"] != .12
            or frozen["risk_multiplier"] != 3 or frozen["sobol_starts"] != 7):
        raise ValueError("All-candidate verification requires the registered small-box 3-sigma protocol")
    runner = SU2EndpointRunner(inputs.config, core.REPOSITORY_ROOT)
    assets = {name: core._sha256(path) for name, path in (
        ("template", runner.template_path), ("mesh", runner.mesh_path),
        ("SU2_DEF", runner.su2_def), ("SU2_CFD", runner.su2_cfd))}
    if assets != inputs.generation_source_hashes:
        raise ValueError("SU2 verification assets differ from data generation")
    plan = {"schema_version": 1, "data_root": str(data_root), "search_root": str(search_root),
            "global_freeze_sha256": core._sha256(search_root / "frozen_searches.json"),
            "manifest_sha256": inputs.manifest_sha256, "assets_sha256": assets,
            "implementation_sha256": {name: core._sha256(Path(__file__).with_name(name))
                                      for name in _VERIFICATION_SOURCES},
            "physical_bound": .0025, "physical_margin_tolerance": TOLERANCE,
            "groups": len(core.SCALES) * len(core.ARMS), "candidates_per_group": 8,
            "searches": frozen["searches"],
            "selection": "minimum (true SU2 drag,start_index) among all quality-passing physically feasible endpoints",
            **({"model_selection": inputs.model_selection}
               if getattr(inputs, "model_selection", None) is not None else {})}
    return inputs, runner, plan


def _completed_report(data_root, search_root, output, runner, current_plan, **model_selection):
    """Audit an already complete experiment without rewriting its provenance.

    Implementation hashes identify the code that produced the saved evidence.
    A completed result can be read after a code cleanup, but every scientific
    input, frozen endpoint, solver asset, raw result and selection must agree.
    An incomplete run still requires the exact original implementation hashes.
    """
    from .plot_sources import load_report

    report = load_report(output)
    recorded_plan = core._read_json(output / "plan.json")
    implementation = recorded_plan.get("implementation_sha256", {})
    if (set(implementation) not in (set(_ORIGINAL_SOURCES), set(_VERIFICATION_SOURCES))
            or any(not isinstance(value, str) or len(value) != 64
                   or any(char not in "0123456789abcdef" for char in value)
                   for value in implementation.values())):
        raise ValueError("Completed verification lacks its recorded implementation hashes")
    # Compare current locations, then use the untouched recorded plan to
    # authenticate the original candidate fingerprints and report bytes.
    def scientific(plan):
        return {key: value for key, value in plan.items() if key != "implementation_sha256"}

    recorded = scientific(recorded_plan)
    if "search_root" in recorded:
        recorded["search_root"] = str(saved_path(recorded["search_root"]))
    if "model_selection" in recorded:
        recorded["model_selection"] = core.local_model_selection(recorded["model_selection"])
    if recorded != scientific(current_plan):
        raise ValueError("Completed verification inputs differ from the frozen plan")
    plan_hash = core._sha256(output / "plan.json")
    groups = {}
    candidate_count = 0
    for scale in core.SCALES:
        groups[str(scale)] = {}
        for arm in core.ARMS:
            search_path = search_root / f"x{scale}" / arm / "search.json"
            search_hash = recorded_plan["searches"][str(scale)][arm]["search_sha256"]
            if core._sha256(search_path) != search_hash:
                raise ValueError("Frozen search changed during completed verification audit")
            records = core._read_json(search_path)["records"]
            candidates = report["groups"][str(scale)][arm]["candidates"]
            for record, candidate in zip(records, candidates, strict=True):
                fingerprint = _candidate_fingerprint(recorded_plan, plan_hash, scale, arm, record, search_hash)
                _validate_result(output, runner, candidate, fingerprint, record)
            groups[str(scale)][arm] = _group_result(output, scale, arm, candidates, search_hash)
            candidate_count += len(candidates)
    expected_report = {"schema_version": 1, "status": "complete", "plan_sha256": plan_hash,
                       "physical_margin_tolerance": TOLERANCE, "group_count": current_plan["groups"],
                       "candidate_count": candidate_count, "selection": current_plan["selection"],
                       "test_set_used_for_selection": False,
                       "surrogate_or_optimizer_success_required": False, "groups": groups,
                       **({"model_selection": recorded_plan["model_selection"]} if "model_selection" in recorded_plan else {})}
    if report != expected_report:
        raise ValueError("Completed verification report differs from its audited candidates and selection plan")
    if _prepare(data_root, search_root, **model_selection)[2] != current_plan:
        raise ValueError("Frozen inputs changed during completed verification audit")
    return report


def verify_all(data_root: Path, search_root: Path, output_root: Path | None = None, *,
               training_root: Path | None = None, baseline_training_root: Path | None = None,
               dt_training_root: Path | None = None,
               linearization_point: str = core.CHORD_POINT, verify_only: bool = False):
    data_root, search_root = Path(data_root).resolve(), Path(search_root).resolve()
    output = (Path(output_root) if output_root is not None else search_root.parent / OUTPUT_NAME).resolve()
    if (output == data_root or not output.is_relative_to(data_root)
            or output == search_root or output.is_relative_to(search_root) or search_root.is_relative_to(output)):
        raise ValueError("Use a separate all-candidate output directory inside the data cohort")
    model_selection = dict(training_root=training_root, baseline_training_root=baseline_training_root,
                           linearization_point=linearization_point,
                           **({"dt_training_root": dt_training_root} if dt_training_root is not None else {}))
    inputs, runner, plan = _prepare(data_root, search_root, **model_selection)  # Before SU2.
    if verify_only or (output / "selection_report.json").is_file():
        return _completed_report(data_root, search_root, output, runner, plan, **model_selection)
    counters = {"solver_calls_this_invocation": 0, "resumed_results": 0, "reused_uncommitted_successes": 0}
    records, groups = [], {}

    def status(stage, current=None, error=None):
        core._write_json_atomic(output / "status.json", {
            "stage": stage, "updated_at": datetime.now(timezone.utc).isoformat(),
            "expected_groups": plan["groups"], "expected_candidates": 8 * plan["groups"],
            "completed_candidates": len(records), "completed_groups": sum(len(v) for v in groups.values()),
            "physically_feasible": sum(r["su2"].get("feasible") is True for r in records),
            "quality_failed": sum(r["verification_status"] == "quality_failed" for r in records),
            "current": current, "error": error, **counters})

    with core._output_lock(output):
        core._write_once(output / "plan.json", plan)
        plan_hash = core._sha256(output / "plan.json")
        try:
            for scale in core.SCALES:
                groups[str(scale)] = {}
                for arm in core.ARMS:
                    group_hash = plan["searches"][str(scale)][arm]["search_sha256"]
                    search_path = search_root / f"x{scale}" / arm / "search.json"
                    if core._sha256(search_path) != group_hash:
                        raise ValueError("Frozen search changed during verification")
                    candidates = []
                    for record in core._read_json(search_path)["records"]:
                        current = {"scale": scale, "arm": arm, "start_index": record["start_index"]}
                        status("running", current)
                        print(f"SU2 x{scale} {arm} {record['start_index']+1}/8; completed {len(records)}/{8*plan['groups']}", flush=True)
                        fingerprint = _candidate_fingerprint(plan, plan_hash, scale, arm, record, group_hash)
                        result = _run_candidate(output, runner, fingerprint, record, counters)
                        candidates.append(result)
                        records.append(result)
                    groups[str(scale)][arm] = _group_result(output, scale, arm, candidates, group_hash)
            # Reauthenticate source models, frozen searches, code and solver assets.
            if _prepare(data_root, search_root, **model_selection)[2] != plan:
                raise ValueError("Frozen inputs changed during all-candidate verification")
            report = {"schema_version": 1, "status": "complete", "plan_sha256": plan_hash,
                      "physical_margin_tolerance": TOLERANCE, "group_count": plan["groups"],
                      "candidate_count": len(records), "selection": plan["selection"],
                      "test_set_used_for_selection": False, "surrogate_or_optimizer_success_required": False,
                      "groups": groups,
                      **({"model_selection": plan["model_selection"]} if "model_selection" in plan else {})}
            core._write_once(output / "selection_report.json", report)
            status("complete")
            return report
        except Exception as error:
            status("failed", error=str(error))
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=core.DEFAULT_DATA_ROOT)
    parser.add_argument("--search-root", type=Path, help="Default: DATA_ROOT/optimization_risk_8starts_3sigma")
    parser.add_argument("--verify-only", action="store_true",
                        help="Audit a completed selection without writing files or launching SU2")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--training-root", type=Path)
    parser.add_argument("--baseline-training-root", type=Path)
    parser.add_argument("--dt-training-root", type=Path)
    parser.add_argument("--linearization-point", choices=core.LINEARIZATION_POINTS, default=core.CHORD_POINT)
    args = parser.parse_args(argv)
    search_root = args.search_root or args.data_root / core.DEFAULT_OUTPUT_ROOT.name
    report = verify_all(args.data_root, search_root, args.output_root,
                        training_root=args.training_root, baseline_training_root=args.baseline_training_root,
                        **({"dt_training_root": args.dt_training_root} if args.dt_training_root is not None else {}),
                        **({"verify_only": True} if args.verify_only else {}),
                        linearization_point=args.linearization_point)
    print(json.dumps({"groups": report["group_count"], "candidates": report["candidate_count"]}))


if __name__ == "__main__":
    main()
