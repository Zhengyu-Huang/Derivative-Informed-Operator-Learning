"""The single optimization CLI separates planning, search and PDE verification."""
from pathlib import Path

import pytest

from script.NRD import optimize_risk as optimization


def test_search_plan_has_four_scales_five_members_eight_starts_without_work(tmp_path, monkeypatch):
    for name in ("search", "make_solver", "_load_models", "atomic_write_json"):
        monkeypatch.setattr(optimization, name, lambda *a, **k: pytest.fail("A plan must not execute work"))
    result = optimization.main(["search", "--data-dir", str(tmp_path), "--dry-run"])
    assert result["selected_cohort"]["scales"] == [.25, .5, 1, 2]
    assert len(result["groups"]) == 8 and result["total_starts"] == 64
    assert result["ensemble_size"] == 5 and result["pde_forward_solves"] == 0
    assert not result["models_loaded"] and not result["inputs_authenticated"]
    assert "risk3" not in result["output_dir"] and "risk" not in result
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("output_flag,training_flag", [("--output-root", "--training-root"),
                                                       ("--output-dir", "--training-dir")])
def test_search_cli_aliases_pass_standard_map_and_single_scale(tmp_path, monkeypatch, output_flag, training_flag):
    calls = []
    monkeypatch.setattr(optimization, "search", lambda **kwargs: calls.append(kwargs) or {"status": "fixture"})
    optimization.main(["search", output_flag, str(tmp_path / "out"), training_flag, str(tmp_path / "models"),
                       "--scales", "1", "--quiet"])
    assert calls[0]["scales"] == [1] and "risk" not in calls[0]
    assert calls[0]["output_dir"] == tmp_path / "out" and calls[0]["training_dir"] == tmp_path / "models"
    assert calls[0]["progress"] is False


def test_reference_and_verify_dispatch_remain_separate(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(optimization, "load_config", lambda path: {"fixture": True})
    monkeypatch.setattr(optimization, "run_optimization", lambda config, **kw: calls.append((config, kw)) or {"status": "fixture"})
    optimization.main(["reference", "--output-root", str(tmp_path), "--max-new-starts", "0"])
    assert calls[0][0] == {"fixture": True} and calls[0][1]["max_new_starts"] == 0
    monkeypatch.setattr(optimization, "verify", lambda **kw: calls.append(kw) or {"status": "fixture"})
    optimization.main(["verify", "--output-root", str(tmp_path)])
    assert "risk" not in calls[1] and calls[1]["output_dir"] == tmp_path


def test_verify_requires_global_freeze_before_constructing_any_pde(tmp_path, monkeypatch):
    monkeypatch.setattr(optimization, "_reference", lambda *a: pytest.fail("No PDE setup before global freeze"))
    with pytest.raises(FileNotFoundError):
        optimization.verify(tmp_path)


def test_removed_risk_cli_rejected_and_existing_map_paths_preserved(tmp_path):
    for command in ("search", "verify"):
        for value in ("0", "3", "-1", "1", "2", "3.0"):
            with pytest.raises(SystemExit):
                optimization.build_parser().parse_args([command, "--risk", value])
    assert optimization._default_output(tmp_path, [1]).name == "optimization_map_x1_8starts"
    assert optimization._default_output(tmp_path, [1, 2, 4, 8]).name == "optimization_map_x1_x2_x4_x8_8starts"
