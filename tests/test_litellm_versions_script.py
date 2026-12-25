"""scripts/test_litellm_versions.py must not report success without the versions that ship.

Regression: with no skell-e-web checkout next to the repo, the script printed a
warning, tested only the pyproject minimum and exited 0.
"""

import importlib.util
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests import conftest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "test_litellm_versions.py"
LISTED = {"litellm": ["1.100.1", "1.106.6"], "google-genai": ["2.23.0", "3.12.0"], "anthropic": ["0.77.0", "2.25.0"]}
MINIMUMS = {"litellm": "1.100.1", "anthropic": "0.77.0"}


def finished(env, code=0, passed=3):
    """What a pytest run leaves behind: its count of passed tests and its exit code."""
    Path(env["SKELL_E_ROUTER_PASSED_COUNT_FILE"]).write_text(str(passed), encoding="utf-8")
    return code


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
    monkeypatch.setattr(module, "minimum_version", MINIMUMS.get)
    monkeypatch.setattr(module, "skell_e_web_version", lambda: None)
    monkeypatch.setattr(module, "environment", environment)
    monkeypatch.setattr(module, "show", lambda command, env, **kwargs: finished(env))
    return module


def test_the_real_list_covers_the_minimums():
    script = load_script()

    versions = script.tested_versions()
    for library in ("litellm", "anthropic"):
        assert script.minimum_version(library) in versions[library]
    assert versions["google-genai"]


def test_every_listed_anthropic_sdk_is_one_the_router_accepts():
    """A major above the limit in pyproject.toml would be tested and never installed."""
    script = load_script()
    limit = re.search(r"^anthropic>=[\w.]+,<(\d+)$", "\n".join(script.pyproject()["project"]["dependencies"]),
                      re.MULTILINE).group(1)
    assert int(script.tested_versions()["anthropic"][-1].split(".")[0]) == int(limit) - 1


@pytest.mark.parametrize("library", ["litellm", "google-genai", "anthropic"])
def test_the_real_list_is_oldest_first(library):
    """The script takes the last entry as the newest."""
    versions = load_script().tested_versions()[library]
    assert versions == sorted(versions, key=lambda version: [int(part) for part in version.split(".")])


def test_runs_every_litellm_with_every_google_genai_and_each_older_anthropic_once(script, tmp_path):
    assert script.main(["--venv-dir", str(tmp_path)]) == 0
    assert script.tested == [("1.100.1", "2.23.0", "2.25.0"), ("1.100.1", "3.12.0", "2.25.0"),
                             ("1.106.6", "2.23.0", "2.25.0"), ("1.106.6", "3.12.0", "2.25.0"),
                             ("1.106.6", "3.12.0", "0.77.0")]


def test_an_extra_litellm_runs_on_top_of_the_list(script, tmp_path):
    assert script.main(["--venv-dir", str(tmp_path), "--also", "1.114.2"]) == 0
    assert len(script.tested) == 7
    assert ("1.114.2", "3.12.0", "2.25.0") in script.tested
    # Regression: the older Anthropic SDK moved to the extra LiteLLM, and its listed run was gone.
    assert [run for run in script.tested if run[2] == "0.77.0"] == [("1.106.6", "3.12.0", "0.77.0")]


def test_one_combination_can_run_alone_and_says_it_is_partial(script, tmp_path, capsys):
    assert script.main(["--venv-dir", str(tmp_path), "--litellm", "1.106.6", "--google-genai", "2.23.0",
                        "--anthropic", "0.77.0"]) == 0
    assert script.tested == [("1.106.6", "2.23.0", "0.77.0")]
    assert "does not cover the whole list and suite" in capsys.readouterr().out


@pytest.mark.parametrize("name, version", [("minimum_version", "1.99.0"), ("skell_e_web_version", "1.107.1")])
def test_stops_when_the_list_misses_a_version_that_ships(script, monkeypatch, tmp_path, capsys, name, version):
    monkeypatch.setattr(script, name, lambda *library: version)

    with pytest.raises(SystemExit) as stopped:
        script.main(["--venv-dir", str(tmp_path), "--also", version])

    assert stopped.value.code not in (0, None)
    assert script.tested == []
    assert version in capsys.readouterr().err


def test_one_failing_combination_fails_the_run(script, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(script, "show", lambda command, env, **kwargs: finished(
        env, code=int(command[0] == "1.106.6/2.23.0/2.25.0")))

    assert script.main(["--venv-dir", str(tmp_path)]) == 1
    assert ("LiteLLM 1.106.6 with google-genai 2.23.0 and anthropic 2.25.0, remote model list: FAILED"
            in capsys.readouterr().out)
    assert len(script.tested) == 5


def test_the_github_matrix_holds_the_same_combinations(script, capsys):
    assert script.main(["--list-json"]) == 0

    matrix = json.loads(capsys.readouterr().out)
    assert matrix["include"][0] == {"litellm": "1.100.1", "google_genai": "2.23.0", "anthropic": "2.25.0"}
    assert len(matrix["include"]) == 5
    assert script.tested == []


@pytest.mark.parametrize("arguments", [["--list-json"], ["--venv-dir", "unused"]], ids=["list", "run"])
@pytest.mark.parametrize("name", ["litellm", "google-genai", "anthropic"])
@pytest.mark.parametrize("versions", [[], None, "3.12.0"], ids=["empty", "missing", "not a list"])
def test_a_library_without_versions_stops_the_script(script, monkeypatch, capsys, arguments, name, versions):
    """Regression: an empty google-genai list made zero combinations, and zero failures counted as a pass."""
    monkeypatch.setattr(script, "tested_versions", lambda: {**LISTED, name: versions})

    with pytest.raises(SystemExit) as stopped:
        script.main(arguments)

    assert stopped.value.code not in (0, None)
    assert script.tested == []
    assert name in capsys.readouterr().err


@pytest.mark.parametrize("passed", [0, None], ids=["only collected", "pytest never got to its summary"])
def test_a_run_that_passed_no_test_is_a_failure(script, monkeypatch, tmp_path, capsys, passed):
    """Regression: ``-- --collect-only`` runs nothing, exits 0 and was reported as passed."""
    monkeypatch.setattr(script, "show",
                        lambda command, env, **kwargs: 0 if passed is None else finished(env, passed=passed))

    assert script.main(["--venv-dir", str(tmp_path)]) == 1
    output = capsys.readouterr().out
    assert output.count("FAILED, no test passed") == 10
    assert ": passed" not in output


def test_pytest_reports_how_many_tests_passed(monkeypatch, tmp_path):
    """The other half of the check above: tests/conftest.py writes the count."""
    count = tmp_path / "passed"
    monkeypatch.setenv("SKELL_E_ROUTER_PASSED_COUNT_FILE", str(count))
    monkeypatch.setenv("SKELL_E_ROUTER_LITELLM_VERSIONS_RUN", "1")

    conftest.pytest_terminal_summary(SimpleNamespace(stats={"passed": ["a", "b"], "skipped": ["c"]}))
    assert count.read_text(encoding="utf-8") == "2"
    conftest.pytest_terminal_summary(SimpleNamespace(stats={}))
    assert count.read_text(encoding="utf-8") == "0"


def test_the_flag_that_hides_the_note_writes_no_file(monkeypatch, tmp_path):
    """Regression: a run by hand with SKELL_E_ROUTER_LITELLM_VERSIONS_RUN=1 overwrote a file named 1."""
    monkeypatch.delenv("SKELL_E_ROUTER_PASSED_COUNT_FILE", raising=False)
    monkeypatch.setenv("SKELL_E_ROUTER_LITELLM_VERSIONS_RUN", "1")
    monkeypatch.chdir(tmp_path)
    bystander = tmp_path / "1"
    bystander.write_text("mine", encoding="utf-8")
    lines = []

    conftest.pytest_terminal_summary(SimpleNamespace(stats={"passed": ["a"]}, write_line=lines.append))

    assert bystander.read_text(encoding="utf-8") == "mine"
    assert list(tmp_path.iterdir()) == [bystander]
    assert lines == []


@pytest.fixture
def web_requirements(tmp_path):
    """The script with a skell-e-web checkout next to the repo, and its requirements file."""
    script = load_script()
    script.main_checkout = lambda: tmp_path / "skell-e-router"
    requirements = tmp_path / "skell-e-web" / "backend" / "requirements.txt"
    requirements.parent.mkdir(parents=True)
    return script, requirements


@pytest.mark.parametrize("line, version", [
    ("litellm==1.106.6  # pinned on purpose", "1.106.6"),
    ("litellm==1.107.0rc1", "1.107.0rc1"),
    ("litellm==1.106.6.post2", "1.106.6.post2"),
    ("litellm == 1.108.1", "1.108.1"),
    ("litellm[mcp]==1.108.1", "1.108.1"),
    ("  LiteLLM [mcp, proxy] == 1.108.1#not a comment without a space", None),
    ("  LiteLLM [mcp, proxy] == 1.108.1 # comment", "1.108.1"),
    ("litellm-proxy-extras==0.4.1\nlitellm==1.108.1", "1.108.1"),
    ("litellm>=1.106.6", None),
    ("litellm==1.106.*", None),
    ("litellm==1.106.6,!=1.107.0", None),
    ("litellm==1.106.6; python_version < '3.12'", None),
    ("litellm @ https://example.com/litellm.whl", None),
    ("litellm==1.106.6\nlitellm==1.108.1", None),
    ("# litellm==1.106.6", None),
    ("", None),
])
def test_production_pin_is_read_whole_or_stops_the_script(web_requirements, line, version):
    """Regression: a pin with a space or an extra was not recognized, and an unread
    pin was treated like a missing checkout, so nothing compared it with the list."""
    script, requirements = web_requirements
    requirements.write_text(f"fastapi==0.1\n{line}\norjson>=3.9\n", encoding="utf-8")

    if version:
        assert script.skell_e_web_version() == version
    else:
        with pytest.raises(SystemExit) as stopped:
            script.skell_e_web_version()
        assert "requirements.txt" in str(stopped.value)


def test_only_an_absent_checkout_skips_the_production_pin(web_requirements):
    script, requirements = web_requirements

    with pytest.raises(SystemExit):  # the checkout is there, its requirements file is not
        script.skell_e_web_version()
    requirements.parent.rmdir()
    requirements.parent.parent.rmdir()
    assert script.skell_e_web_version() is None


def test_each_combination_runs_on_both_model_lists(script, monkeypatch, tmp_path):
    """LiteLLM drops what its list says a model cannot take, and the two lists disagree."""
    runs = []
    monkeypatch.setattr(script, "show", lambda command, env, **kwargs: runs.append(
        (command[0], env["SKELL_E_ROUTER_EXPECT_MODEL_LIST"], env["LITELLM_LOCAL_MODEL_COST_MAP"])) or finished(env))

    assert script.main(["--venv-dir", str(tmp_path), "--google-genai", "3.12.0", "--anthropic", "2.25.0"]) == 0
    assert runs == [("1.100.1/3.12.0/2.25.0", "remote", "False"), ("1.100.1/3.12.0/2.25.0", "local", "True"),
                    ("1.106.6/3.12.0/2.25.0", "remote", "False"), ("1.106.6/3.12.0/2.25.0", "local", "True")]


def test_one_failing_model_list_fails_the_run(script, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(script, "show", lambda command, env, **kwargs: finished(env, code=int(
        command[0] == "1.106.6/2.23.0/2.25.0" and env["SKELL_E_ROUTER_EXPECT_MODEL_LIST"] == "local")))

    assert script.main(["--venv-dir", str(tmp_path)]) == 1
    output = capsys.readouterr().out
    assert "LiteLLM 1.106.6 with google-genai 2.23.0 and anthropic 2.25.0, local model list: FAILED" in output
    assert "LiteLLM 1.106.6 with google-genai 2.23.0 and anthropic 2.25.0, remote model list: passed" in output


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
