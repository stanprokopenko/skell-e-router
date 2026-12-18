"""Pytest conftest — re-exports helpers so existing test_config.py keeps working."""

import os

import pytest

from skell_e_router import utils

# Real keys never enter a test run: a failed assertion prints the values it
# compared. This changes the test process's own environment only.
for _name in [*utils.PROVIDER_ENV_KEY.values(), "TYPESAFE_API_KEY", "GOOGLE_API_KEY", "OP_SERVICE_ACCOUNT_TOKEN"]:
    os.environ.pop(_name, None)


@pytest.fixture(autouse=True)
def no_real_1password(monkeypatch):
    """No test reads the real vault or reuses another test's cached read.

    Tests of the 1Password step patch `_find_op` and `subprocess.run` again.
    """
    monkeypatch.setattr(utils, "_find_op", lambda: None)
    monkeypatch.setattr(utils, "_op_hits", {})
    monkeypatch.setattr(utils, "_op_misses", {})
    monkeypatch.setattr(utils, "_op_name_locks", {})
