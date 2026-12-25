"""Isolate tests before the router or its provider libraries are imported."""

import os
import threading
import time

# LiteLLM can load .env on import. Never give it a real key to cache or
# a vault session to use, even during collection or fixture teardown.
os.environ["PYTHON_DOTENV_DISABLED"] = "1"
for _name in tuple(os.environ):
    if _name.upper().endswith(("_KEY", "_TOKEN", "_SECRET", "_PASSWORD")):
        os.environ.pop(_name)
# A developer's own vault choice must not steer the 1Password tests.
os.environ.pop("SKELL_E_ROUTER_OP_VAULT", None)

from importlib.metadata import version
from pathlib import Path

import pytest

from skell_e_router import utils
from skell_e_router.model_config import MODEL_CONFIG
from tests.helpers import CHAT_COMPLETIONS_MODEL, make_chat_completions_model


def _litellm_model_list() -> str:
    """LiteLLM's name for the model list it loaded at import.

    "remote" is the current list it downloads. "local" is the copy inside the
    package, used when LITELLM_LOCAL_MODEL_COST_MAP=True or the download fails.
    """
    from litellm.litellm_core_utils.get_model_cost_map import get_model_cost_map_source_info
    return get_model_cost_map_source_info()["source"]


def _list_download_running() -> bool:
    return any(thread.name.startswith("litellm-model-cost-map") for thread in threading.enumerate())


def pytest_sessionstart(session):
    """A run on the wrong model list would report the other list as tested."""
    expected = os.environ.get("SKELL_E_ROUTER_EXPECT_MODEL_LIST")
    # LiteLLM 1.114 starts on its local list and installs the downloaded one from a
    # background thread, which reports "remote" just before it installs. Tests must
    # not start on one list and finish on the other, so wait for the thread to end.
    deadline = time.monotonic() + 120
    while expected == "remote" and time.monotonic() < deadline and (
            _litellm_model_list() != "remote" or _list_download_running()):
        time.sleep(0.2)
    if expected and _litellm_model_list() != expected:
        pytest.exit(f"This run was to test LiteLLM on its {expected} model list, and LiteLLM "
                    f"loaded its {_litellm_model_list()} one. Nothing was tested.", returncode=2)
    if expected == "remote" and _list_download_running():
        pytest.exit("This run was to test LiteLLM on its remote model list, and LiteLLM was still "
                    "installing it after 120 seconds. Nothing was tested.", returncode=2)


def pytest_terminal_summary(terminalreporter):
    """One pair of versions on one model list is not what ships. Say so after every run."""
    count_file = os.environ.get("SKELL_E_ROUTER_PASSED_COUNT_FILE")
    if count_file:  # set by the script, which fails a run in which no test passed
        Path(count_file).write_text(str(len(terminalreporter.stats.get("passed", []))), encoding="utf-8")
    if os.environ.get("SKELL_E_ROUTER_LITELLM_VERSIONS_RUN"):  # hides the note below, any value
        return
    terminalreporter.write_line(
        f"This run covers LiteLLM {version('litellm')} on its {_litellm_model_list()} model list with "
        f"google-genai {version('google-genai')} and anthropic {version('anthropic')} only. GitHub runs every supported version on both model "
        "lists on each push. To do it here, run python scripts/test_litellm_versions.py.")


@pytest.fixture(autouse=True)
def no_real_1password(monkeypatch):
    """No test reads the real vault or reuses another test's cached read.

    Tests of the 1Password step patch `_find_op` and `subprocess.run` again.
    """
    monkeypatch.setattr(utils, "_find_op", lambda: None)
    monkeypatch.setattr(utils, "_op_scope", None)
    monkeypatch.setattr(utils, "_op_hits", {})
    monkeypatch.setattr(utils, "_op_misses", {})
    monkeypatch.setattr(utils, "_op_name_locks", {})
    monkeypatch.setattr(utils, "_op_vault_id", None)
    monkeypatch.setattr(utils, "_op_vault_missed_at", None)


# A non-reasoning OpenAI model on Chat Completions, registered for one test.
@pytest.fixture
def chat_completions_model(monkeypatch):
    monkeypatch.setitem(MODEL_CONFIG, CHAT_COMPLETIONS_MODEL, make_chat_completions_model())
    return CHAT_COMPLETIONS_MODEL
