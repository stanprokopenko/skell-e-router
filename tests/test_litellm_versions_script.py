"""scripts/test_litellm_versions.py must not report success without the versions that ship.

Regression: with no skell-e-web checkout next to the repo, the script printed a
warning, tested only the pyproject minimum and exited 0.
"""

import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "test_litellm_versions.py"
LISTED = {"litellm": ["1.100.1", "1.106.6"], "google-genai": ["2.23.0", "3.12.0"]}


def load_script():
    spec = importlib.util.spec_from_file_location("litellm_versions_script", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def script(monkeypatch):
    module = load_script()
    module.tested = []

    def environment(venv_dir, combination):
        module.tested.append(tuple(combination))
        return "/".join(combination)

    monkeypatch.setattr(module, "tested_versions", lambda: LISTED)
    monkeypatch.setattr(module, "minimum_version", lambda: "1.100.1")
    monkeypatch.setattr(module, "skell_e_web_version", lambda: None)
    monkeypatch.setattr(module, "environment", environment)
    monkeypatch.setattr(module, "show", lambda command, **kwargs: 0)
    return module


def test_the_real_list_covers_the_minimum_litellm():
    script = load_script()

    versions = script.tested_versions()
    assert script.minimum_version() in versions["litellm"]
    assert versions["google-genai"]


def test_runs_every_litellm_with_every_google_genai(script, tmp_path):
    assert script.main(["--venv-dir", str(tmp_path)]) == 0
    assert script.tested == [("1.100.1", "2.23.0"), ("1.100.1", "3.12.0"),
                             ("1.106.6", "2.23.0"), ("1.106.6", "3.12.0")]


def test_an_extra_litellm_runs_on_top_of_the_list(script, tmp_path):
    assert script.main(["--venv-dir", str(tmp_path), "--also", "1.114.2"]) == 0
    assert len(script.tested) == 6
    assert ("1.114.2", "3.12.0") in script.tested


def test_one_combination_can_run_alone_and_says_it_is_partial(script, tmp_path, capsys):
    assert script.main(["--venv-dir", str(tmp_path), "--litellm", "1.106.6", "--google-genai", "2.23.0"]) == 0
    assert script.tested == [("1.106.6", "2.23.0")]
    assert "does not cover the whole list" in capsys.readouterr().out


@pytest.mark.parametrize("name, version", [("minimum_version", "1.99.0"), ("skell_e_web_version", "1.107.1")])
def test_stops_when_the_list_misses_a_version_that_ships(script, monkeypatch, tmp_path, capsys, name, version):
    monkeypatch.setattr(script, name, lambda: version)

    with pytest.raises(SystemExit) as stopped:
        script.main(["--venv-dir", str(tmp_path), "--also", version])

    assert stopped.value.code not in (0, None)
    assert script.tested == []
    assert version in capsys.readouterr().err


def test_one_failing_combination_fails_the_run(script, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(script, "show", lambda command, **kwargs: int(command[0] == "1.106.6/2.23.0"))

    assert script.main(["--venv-dir", str(tmp_path)]) == 1
    assert "LiteLLM 1.106.6 with google-genai 2.23.0: FAILED" in capsys.readouterr().out
    assert len(script.tested) == 4


def test_the_github_matrix_holds_the_same_combinations(script, capsys):
    assert script.main(["--list-json"]) == 0

    matrix = json.loads(capsys.readouterr().out)
    assert matrix["include"][0] == {"litellm": "1.100.1", "google_genai": "2.23.0"}
    assert len(matrix["include"]) == 4
    assert script.tested == []


@pytest.mark.parametrize("pin", ["1.106.6", "1.107.0rc1", "1.106.6.post2"])
def test_the_whole_production_pin_is_read(monkeypatch, tmp_path, pin):
    script = load_script()
    backend = tmp_path / "skell-e-web" / "backend"
    backend.mkdir(parents=True)
    (backend / "requirements.txt").write_text(
        "\n".join(["fastapi==0.1", f"litellm=={pin}  # pinned on purpose", "orjson>=3.9", ""]),
        encoding="utf-8")
    monkeypatch.setattr(script, "main_checkout", lambda: tmp_path / "skell-e-router")

    assert script.skell_e_web_version() == pin
