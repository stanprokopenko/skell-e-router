"""scripts/test_litellm_versions.py must not report success without production's LiteLLM.

Regression: with no skell-e-web checkout next to the repo, the script printed a
warning, tested only the pyproject minimum and exited 0.
"""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests import conftest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "test_litellm_versions.py"


@pytest.fixture
def script(monkeypatch):
    spec = importlib.util.spec_from_file_location("litellm_versions_script", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.tested = []
    monkeypatch.setattr(module, "minimum_version", lambda: "1.100.1")
    monkeypatch.setattr(module, "environment", lambda venv_dir, version: module.tested.append(version) or "python")
    monkeypatch.setattr(module, "show", lambda command, **kwargs: 0)
    return module


def test_stops_when_the_production_version_is_unknown(script, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(script, "skell_e_web_version", lambda: None)

    with pytest.raises(SystemExit) as stopped:
        script.main(["--venv-dir", str(tmp_path)])

    assert stopped.value.code not in (0, None)
    assert script.tested == []
    assert "--web-version" in capsys.readouterr().err


def test_an_extra_version_does_not_stand_in_for_production(script, monkeypatch, tmp_path):
    monkeypatch.setattr(script, "skell_e_web_version", lambda: None)

    with pytest.raises(SystemExit) as stopped:
        script.main(["--venv-dir", str(tmp_path), "--also", "1.114.2"])

    assert stopped.value.code not in (0, None)
    assert script.tested == []


def test_runs_with_the_production_version_given_by_hand(script, monkeypatch, tmp_path):
    monkeypatch.setattr(script, "skell_e_web_version", lambda: None)

    assert script.main(["--venv-dir", str(tmp_path), "--web-version", "1.106.6"]) == 0
    assert script.tested == ["1.100.1", "1.106.6"]


def test_runs_with_the_pin_read_from_skell_e_web(script, monkeypatch, tmp_path):
    monkeypatch.setattr(script, "skell_e_web_version", lambda: "1.106.6")

    assert script.main(["--venv-dir", str(tmp_path), "--also", "1.114.2"]) == 0
    assert script.tested == ["1.100.1", "1.106.6", "1.114.2"]


def test_one_failing_version_fails_the_run(script, monkeypatch, tmp_path):
    monkeypatch.setattr(script, "skell_e_web_version", lambda: "1.106.6")
    monkeypatch.setattr(script, "show", lambda command, **kwargs: int("litellm-1.106.6" in str(command[0])))
    monkeypatch.setattr(script, "environment",
                        lambda venv_dir, version: f"litellm-{version}/python")

    assert script.main(["--venv-dir", str(tmp_path)]) == 1


def test_each_version_runs_on_both_model_lists(script, monkeypatch, tmp_path):
    """LiteLLM drops what its list says a model cannot take, and the two lists disagree."""
    monkeypatch.setattr(script, "skell_e_web_version", lambda: "1.106.6")
    monkeypatch.setattr(script, "environment", lambda venv_dir, version: version)
    runs = []
    monkeypatch.setattr(script, "show", lambda command, env, **kwargs: runs.append(
        (command[0], env["SKELL_E_ROUTER_EXPECT_MODEL_LIST"], env["LITELLM_LOCAL_MODEL_COST_MAP"])) or 0)

    assert script.main(["--venv-dir", str(tmp_path)]) == 0
    assert runs == [("1.100.1", "remote", "False"), ("1.100.1", "local", "True"),
                    ("1.106.6", "remote", "False"), ("1.106.6", "local", "True")]


def test_one_failing_model_list_fails_the_run(script, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(script, "skell_e_web_version", lambda: "1.106.6")
    monkeypatch.setattr(script, "environment", lambda venv_dir, version: version)
    monkeypatch.setattr(script, "show", lambda command, env, **kwargs: int(
        command[0] == "1.106.6" and env["SKELL_E_ROUTER_EXPECT_MODEL_LIST"] == "local"))

    assert script.main(["--venv-dir", str(tmp_path)]) == 1
    assert "LiteLLM 1.106.6 (skell-e-web production), local model list: FAILED" in capsys.readouterr().out


@pytest.mark.parametrize("thread_alive, stops", [(True, True), (False, False)], ids=["still installing", "installed"])
def test_a_remote_list_run_does_not_start_while_litellm_still_installs_the_list(monkeypatch, thread_alive, stops):
    """Regression: once the 120 second wait was over, a list reported as remote was
    accepted with LiteLLM's download thread still alive, so tests could start on one
    list and finish on the other."""
    clock = [0.0]
    download = SimpleNamespace(name="litellm-model-cost-map-refresh")
    monkeypatch.setenv("SKELL_E_ROUTER_EXPECT_MODEL_LIST", "remote")
    monkeypatch.setattr(conftest, "_litellm_model_list", lambda: "remote")
    monkeypatch.setattr(conftest, "time", SimpleNamespace(
        monotonic=lambda: clock[0], sleep=lambda seconds: clock.__setitem__(0, clock[0] + seconds)))
    monkeypatch.setattr(conftest, "threading", SimpleNamespace(enumerate=lambda: [download] if thread_alive else []))

    if stops:
        with pytest.raises(pytest.exit.Exception) as stopped:
            conftest.pytest_sessionstart(None)
        assert stopped.value.returncode == 2 and "still installing" in str(stopped.value)
        assert clock[0] >= 120
    else:
        conftest.pytest_sessionstart(None)
        assert clock[0] == 0
