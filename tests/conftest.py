"""Isolate tests before the router or its provider libraries are imported."""

import os

# LiteLLM can load .env on import. Never give it a real key to cache or
# a vault session to use, even during collection or fixture teardown.
os.environ["PYTHON_DOTENV_DISABLED"] = "1"
for _name in tuple(os.environ):
    if _name.upper().endswith(("_KEY", "_TOKEN", "_SECRET", "_PASSWORD")):
        os.environ.pop(_name)
# A developer's own vault choice must not steer the 1Password tests.
os.environ.pop("SKELL_E_ROUTER_OP_VAULT", None)

from importlib.metadata import version

import pytest

from skell_e_router import utils


def pytest_terminal_summary(terminalreporter):
    """One LiteLLM and google-genai pair is not the versions that ship. Say so after every run."""
    if os.environ.get("SKELL_E_ROUTER_LITELLM_VERSIONS_RUN"):
        return
    terminalreporter.write_line(
        f"This run covers LiteLLM {version('litellm')} with google-genai {version('google-genai')} only. "
        "GitHub runs every supported version on each push. To do it here, run "
        "python scripts/test_litellm_versions.py.")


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
