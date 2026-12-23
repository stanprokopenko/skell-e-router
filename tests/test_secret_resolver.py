"""Key lookup order: config dict, then the process environment, then 1Password.

No test here reads the real vault. `vault` swaps the `op` subprocess for a
recorder, and conftest's autouse fixture hides `op` from every other test.
"""

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

import skell_e_router
from skell_e_router import classification, utils
from skell_e_router.embeddings import get_embedding
from skell_e_router.gemini_deep_research import DeepResearchError, _get_client as dr_get_client
from skell_e_router.images import _resolve_image_key, resolve_image_alias
from skell_e_router.utils import (
    PROVIDER_ENV_KEY,
    REQUIRED_ENV_KEYS,
    RouterError,
    _ask_ai_direct_anthropic,
    _ask_ai_direct_gemini,
    _check_provider_key,
    _find_op as real_find_op,  # bound at import, before conftest replaces it
    _resolve_api_key,
    ask_ai,
    check_environment_variables,
    resolve_model_alias,
    resolve_secret,
    upload_file,
)
from tests.helpers import make_litellm_embedding_response
from tests.test_classification import QUESTIONS, http_response, sent_headers

OP_PATH = r"C:\tools\op.exe"
VAULT_ID = "abcdefghijklmnopqrstuvwx26"
OTHER_VAULT_ID = "zyxwvutsrqponmlkjihgfedc62"
VAULT_ENV = "SKELL_E_ROUTER_OP_VAULT"
LIST_ARGS = [OP_PATH, "vault", "list", "--format", "json"]


def test_process_has_no_inherited_credentials():
    names = {*PROVIDER_ENV_KEY.values(), "TYPESAFE_API_KEY", "GOOGLE_API_KEY", "OP_SERVICE_ACCOUNT_TOKEN",
             "SKELL_E_ROUTER_OP_VAULT"}
    inherited_names = names.intersection(os.environ)
    assert not inherited_names
    dotenv_disabled = os.environ.get("PYTHON_DOTENV_DISABLED")
    assert dotenv_disabled == "1"


class Vault:
    """Records `op` calls. Answers `vault list` from `vaults` and `read` from `items`."""

    def __init__(self):
        self.calls = []
        self.items = None  # None: every item exists, with the value "vault-<NAME>"
        self.error = None  # raised by `read`
        self.returncode = 0  # of `read`
        self.vaults = [{"id": VAULT_ID, "name": "Any Name", "content_version": 7}]
        self.list_output = None  # raw bytes to print in place of `vaults`
        self.list_error = None
        self.list_returncode = 0
        self.list_seconds = 0
        self._lock = threading.Lock()

    def run(self, args, **kwargs):
        with self._lock:
            self.calls.append((args, kwargs))
        if args[1] == "vault":
            return self._list(args)
        if self.error is not None:
            raise self.error
        name = args[-1].split("/")[-2]
        if self.returncode != 0 or (self.items is not None and name not in self.items):
            return subprocess.CompletedProcess(args, self.returncode or 1, b"", b"[ERROR] not found")
        value = f"vault-{name}" if self.items is None else self.items[name]
        return subprocess.CompletedProcess(args, 0, value.encode(), b"")

    def _list(self, args):
        time.sleep(self.list_seconds)
        if self.list_error is not None:
            raise self.list_error
        if self.list_returncode != 0:
            return subprocess.CompletedProcess(args, self.list_returncode, b"", b"[ERROR] no session")
        output = json.dumps(self.vaults).encode() if self.list_output is None else self.list_output
        return subprocess.CompletedProcess(args, 0, output, b"")

    @property
    def reads(self):
        return [call for call in self.calls if call[0][1] == "read"]

    @property
    def lists(self):
        return [call for call in self.calls if call[0][1] == "vault"]

    @property
    def names(self):
        return [args[-1].split("/")[-2] for args, _ in self.reads]

    @property
    def references(self):
        return [args[-1] for args, _ in self.reads]


@pytest.fixture
def vault(monkeypatch):
    """A machine with the agent sign-in, the `op` CLI and no provider variables."""
    fake = Vault()
    monkeypatch.setattr(os, "environ", {"OP_SERVICE_ACCOUNT_TOKEN": "ops_test", "PATH": ""})
    monkeypatch.setattr(utils, "_find_op", lambda: OP_PATH)
    monkeypatch.setattr(utils.subprocess, "run", fake.run)
    return fake


@pytest.fixture
def clock(monkeypatch):
    """The resolver's clock, moved by hand: `clock.now += 61`."""
    fake = SimpleNamespace(now=1000.0)
    monkeypatch.setattr(utils, "time", SimpleNamespace(monotonic=lambda: fake.now))
    return fake


# ---------------------------------------------------------------------------
# Order
# ---------------------------------------------------------------------------

class TestOrder:

    def test_config_wins_and_nothing_else_is_read(self, vault):
        os.environ["OPENAI_API_KEY"] = "sk-env"
        assert resolve_secret("OPENAI_API_KEY", {"openai_api_key": "sk-config"}) == "sk-config"
        assert vault.calls == []

    def test_env_wins_over_1password(self, vault):
        os.environ["OPENAI_API_KEY"] = "sk-env"
        assert resolve_secret("OPENAI_API_KEY", {"gemini_api_key": "other"}) == "sk-env"
        assert vault.calls == []

    def test_1password_is_last(self, vault):
        assert resolve_secret("OPENAI_API_KEY") == "vault-OPENAI_API_KEY"

    @pytest.mark.parametrize("config", [{"openai_api_key": ""}, {"openai_api_key": None}, {}])
    def test_empty_config_value_falls_through(self, vault, config):
        os.environ["OPENAI_API_KEY"] = "sk-env"
        assert resolve_secret("OPENAI_API_KEY", config) == "sk-env"

    def test_empty_env_value_falls_through(self, vault):
        os.environ["OPENAI_API_KEY"] = ""
        assert resolve_secret("OPENAI_API_KEY") == "vault-OPENAI_API_KEY"

    def test_none_when_nowhere(self, vault):
        vault.items = {}
        assert resolve_secret("OPENAI_API_KEY") is None


# ---------------------------------------------------------------------------
# The 1Password step
# ---------------------------------------------------------------------------

class TestOpRead:

    def test_command(self, vault):
        resolve_secret("GROQ_API_KEY")
        (args, kwargs), = vault.reads
        assert args == [OP_PATH, "read", "--no-newline", f"op://{VAULT_ID}/GROQ_API_KEY/credential"]
        assert kwargs["stdin"] is subprocess.DEVNULL
        assert kwargs["capture_output"] is True
        assert kwargs["timeout"] == 10
        assert "shell" not in kwargs

    @pytest.mark.skipif(sys.platform != "win32", reason="Windows console flag")
    def test_opens_no_window(self, vault):
        resolve_secret("GROQ_API_KEY")
        assert len(vault.calls) == 2
        for _, kwargs in vault.calls:
            assert kwargs["creationflags"] == subprocess.CREATE_NO_WINDOW

    def test_trailing_newline_is_stripped(self, vault):
        vault.items = {"GROQ_API_KEY": "gsk-value\r\n"}
        assert resolve_secret("GROQ_API_KEY") == "gsk-value"

    def test_one_read_per_name_per_process(self, vault):
        for _ in range(3):
            assert resolve_secret("GROQ_API_KEY") == "vault-GROQ_API_KEY"
        resolve_secret("XAI_API_KEY")
        assert vault.names == ["GROQ_API_KEY", "XAI_API_KEY"]

    def test_cache_respects_sign_out_and_account_changes(self, vault):
        vault.items = {"GROQ_API_KEY": "first"}
        assert resolve_secret("GROQ_API_KEY") == "first"
        assert resolve_secret("META_API_KEY") is None
        os.environ["OP_SERVICE_ACCOUNT_TOKEN"] = "ops_other"
        vault.items = {"GROQ_API_KEY": "second", "META_API_KEY": "now-present"}
        assert resolve_secret("GROQ_API_KEY") == "second"
        assert resolve_secret("META_API_KEY") == "now-present"
        del os.environ["OP_SERVICE_ACCOUNT_TOKEN"]
        assert resolve_secret("GROQ_API_KEY") is None
        assert len(vault.reads) == 4
        assert len(vault.lists) == 2

    @pytest.mark.parametrize("variable", ["OP_SERVICE_ACCOUNT_TOKEN", VAULT_ENV])
    def test_scope_changed_while_waiting_for_cached_key(self, vault, monkeypatch, variable):
        name = "GROQ_API_KEY"
        assert resolve_secret(name) == "vault-GROQ_API_KEY"
        # Model a change just before the caller acquires the per-name lock,
        # with no intervening lookup to update the router's cached scope.
        lock = MagicMock()
        lock.__enter__.side_effect = lambda: os.environ.update({variable: "changed"})
        monkeypatch.setitem(utils._op_name_locks, name, lock)
        assert resolve_secret(name) is None
        assert len(vault.reads) == 1

    def test_retry_deadline_follows_discovery_then_individual_item(self, vault, clock):
        name = "GROQ_API_KEY"
        retry = skell_e_router.vault_retry_at
        assert retry(name) is None
        vault.vaults = []
        assert resolve_secret("XAI_API_KEY") is None
        clock.now += 59
        assert resolve_secret(name) is None
        assert retry(name) == clock.now + 1
        clock.now += 1
        vault.vaults = [{"id": VAULT_ID}]
        vault.items = {}
        assert resolve_secret(name) is None
        assert retry(name) == clock.now + 60
        assert retry("XAI_API_KEY") is None
        os.environ[VAULT_ENV] = "changed"
        assert retry(name) is None
        assert len(vault.lists) == 2
        assert len(vault.reads) == 1

    @pytest.mark.parametrize("stage", ["vault", "read"])
    def test_live_clear_retires_old_session_even_after_same_token_signin(self, vault, monkeypatch, stage):
        entered, release = threading.Event(), threading.Event()
        old = []
        name = "GROQ_API_KEY"

        def pause(args, **kwargs):
            answer = vault.run(args, **kwargs)
            if args[1] == stage and not entered.is_set():
                entered.set()
                assert release.wait(10)
            return answer

        monkeypatch.setattr(utils.subprocess, "run", pause)
        worker = threading.Thread(target=lambda: old.append(resolve_secret(name)))
        worker.start()
        try:
            assert entered.wait(5)
            skell_e_router.clear_vault_cache()
            # A lookup for a different item restores the same token scope.
            # Its search waits behind discovery, so establish the scope via
            # a failed CLI lookup that needs no discovery lock.
            with monkeypatch.context() as m:
                m.setattr(utils, "_find_op", lambda: None)
                assert resolve_secret("XAI_API_KEY") is None
            vault.vaults = [{"id": OTHER_VAULT_ID}]
            vault.items = {name: "fresh"}
        finally:
            release.set()
            worker.join(5)
        assert old == [None]
        assert resolve_secret(name) == "fresh"
        assert vault.references[-1] == f"op://{OTHER_VAULT_ID}/{name}/credential"

    def test_old_waiter_cannot_start_discovery_for_a_new_session(self, vault, monkeypatch):
        # Switch sessions while the old reader is waiting for the search lock.
        def switch():
            skell_e_router.clear_vault_cache()
            with monkeypatch.context() as m:
                m.setattr(utils, "_find_op", lambda: None)
                assert resolve_secret("XAI_API_KEY") is None

        lock = MagicMock()
        lock.__enter__.side_effect = switch
        monkeypatch.setattr(utils, "_op_vault_lock", lock)
        assert resolve_secret("GROQ_API_KEY") is None
        assert not vault.calls

    def test_expired_item_miss_cannot_hide_a_newer_discovery_miss(self, vault, clock, monkeypatch):
        name = "GROQ_API_KEY"
        with monkeypatch.context() as m:
            m.setattr(utils, "_find_op", lambda: None)
            assert resolve_secret(name) is None
        clock.now += 61
        vault.vaults = []
        assert resolve_secret(name) is None
        assert skell_e_router.vault_retry_at(name) == clock.now + 60

    def test_account_changed_during_read(self, vault, monkeypatch):
        def switch(args, **kwargs):
            if args[1] == "read":
                os.environ["OP_SERVICE_ACCOUNT_TOKEN"] = "ops_other"
            return vault.run(args, **kwargs)

        monkeypatch.setattr(utils.subprocess, "run", switch)
        assert resolve_secret("GROQ_API_KEY") is None
        assert len(vault.reads) == 1
        assert not utils._op_hits

    def test_failed_cli_output_is_private(self, vault, monkeypatch, capsys, caplog):
        marker = b"synthetic-cli-output"
        failures = [
            subprocess.TimeoutExpired("op", 10, output=marker, stderr=marker),
            subprocess.CompletedProcess(["op"], 1, stdout=marker, stderr=marker),
        ]

        def run(args, **kwargs):
            if args[1] == "vault":
                return vault.run(args, **kwargs)
            failure = failures.pop(0)
            if isinstance(failure, Exception):
                raise failure
            return failure

        monkeypatch.setattr(utils.subprocess, "run", run)
        for name in ("OPENAI_API_KEY", "GROQ_API_KEY"):
            assert resolve_secret(name) is None
        output = capsys.readouterr()
        assert marker.decode() not in output.out + output.err + caplog.text
        assert not failures

    def test_threads_share_one_read(self, vault):
        results = []
        threads = [threading.Thread(target=lambda: results.append(resolve_secret("GROQ_API_KEY")))
                   for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert results == ["vault-GROQ_API_KEY"] * 8
        assert len(vault.reads) == 1
        assert len(vault.lists) == 1

    def test_miss_is_not_retried_straight_away(self, vault):
        vault.items = {}
        assert resolve_secret("META_API_KEY") is None
        assert resolve_secret("META_API_KEY") is None
        assert len(vault.reads) == 1
        assert len(vault.lists) == 1

    def test_miss_is_retried_after_the_wait(self, vault, monkeypatch):
        monkeypatch.setattr(utils, "_OP_MISS_TTL_SECONDS", 0)
        vault.items = {}
        assert resolve_secret("META_API_KEY") is None
        vault.items = {"META_API_KEY": "now-saved"}
        assert resolve_secret("META_API_KEY") == "now-saved"

    def test_skipped_without_the_service_account_token(self, vault):
        del os.environ["OP_SERVICE_ACCOUNT_TOKEN"]
        assert resolve_secret("GROQ_API_KEY") is None
        assert vault.calls == []

    def test_skipped_when_op_is_not_installed(self, vault, monkeypatch):
        monkeypatch.setattr(utils, "_find_op", lambda: None)
        assert resolve_secret("GROQ_API_KEY") is None
        assert vault.calls == []

    @pytest.mark.parametrize("error", [
        subprocess.TimeoutExpired(cmd="op", timeout=10),
        FileNotFoundError("op"),
        PermissionError("op"),
    ])
    def test_failure_to_run_is_a_miss(self, vault, error):
        vault.error = error
        assert resolve_secret("GROQ_API_KEY") is None

    def test_nonzero_exit_is_a_miss(self, vault):
        vault.returncode = 1
        assert resolve_secret("GROQ_API_KEY") is None

    @pytest.mark.parametrize("name", ["groq_api_key", "A/../B", "A B", "", "-n", "1ABC", "A\n"])
    def test_odd_names_never_reach_op(self, vault, name):
        assert resolve_secret(name) is None
        assert vault.calls == []

    def test_other_tests_cannot_reach_the_vault(self, monkeypatch):
        """conftest's guard: token present, `op` still hidden."""
        run = MagicMock()
        monkeypatch.setattr(utils.subprocess, "run", run)
        monkeypatch.setenv("OP_SERVICE_ACCOUNT_TOKEN", "ops_test")
        monkeypatch.delenv("GROQ_API_KEY", raising=False)
        assert resolve_secret("GROQ_API_KEY") is None
        run.assert_not_called()


# ---------------------------------------------------------------------------
# Which vault: the one the service account can read, or the one the variable names
# ---------------------------------------------------------------------------

class TestVaultSearch:

    def test_command(self, vault):
        resolve_secret("GROQ_API_KEY")
        (args, kwargs), = vault.lists
        assert args == LIST_ARGS
        assert kwargs["stdin"] is subprocess.DEVNULL
        assert kwargs["capture_output"] is True
        assert kwargs["timeout"] == 10
        assert kwargs["env"]["OP_SERVICE_ACCOUNT_TOKEN"] == "ops_test"
        assert "shell" not in kwargs

    def test_the_one_vault_is_read_by_id(self, vault):
        assert resolve_secret("GROQ_API_KEY") == "vault-GROQ_API_KEY"
        assert [args for args, _ in vault.calls] == [
            LIST_ARGS,
            [OP_PATH, "read", "--no-newline", f"op://{VAULT_ID}/GROQ_API_KEY/credential"],
        ]

    @pytest.mark.parametrize("vaults", [
        [],
        [{"id": VAULT_ID}, {"id": OTHER_VAULT_ID}],
        [{"id": VAULT_ID}, {"id": VAULT_ID}],
    ], ids=["none", "two", "same-twice"])
    def test_any_other_number_of_vaults_reads_nothing(self, vault, vaults):
        vault.vaults = vaults
        assert resolve_secret("GROQ_API_KEY") is None
        assert vault.reads == []

    @pytest.mark.parametrize("output", [
        b"", b"not json", b"[", b"null", b"true", b"7", b'"' + VAULT_ID.encode() + b'"',
        b'{"id": "' + VAULT_ID.encode() + b'"}', b"[null]", b'[["id"]]', b'["' + VAULT_ID.encode() + b'"]',
        b"\xff\xfe\x00[", b"[" * 100_000,
    ])
    def test_malformed_list_reads_nothing(self, vault, output):
        vault.list_output = output
        assert resolve_secret("GROQ_API_KEY") is None
        assert vault.reads == []

    @pytest.mark.parametrize("vault_id", [
        VAULT_ID.upper(), VAULT_ID[:25], VAULT_ID + "a", VAULT_ID + "\n", " " + VAULT_ID[1:],
        VAULT_ID[:12] + "/" + VAULT_ID[13:], VAULT_ID[:25] + "\u00e9", "Any Name", "", None, 26, [VAULT_ID],
    ])
    def test_odd_vault_id_reads_nothing(self, vault, vault_id):
        vault.vaults = [{"id": vault_id, "name": "Any Name"}]
        assert resolve_secret("GROQ_API_KEY") is None
        assert vault.reads == []

    def test_vault_without_an_id_reads_nothing(self, vault):
        vault.vaults = [{"name": VAULT_ID}]
        assert resolve_secret("GROQ_API_KEY") is None
        assert vault.reads == []

    def test_nonzero_exit_reads_nothing(self, vault):
        vault.list_returncode = 1
        vault.list_output = json.dumps(vault.vaults).encode()
        assert resolve_secret("GROQ_API_KEY") is None
        assert vault.reads == []

    @pytest.mark.parametrize("error", [
        subprocess.TimeoutExpired(cmd="op", timeout=10),
        FileNotFoundError("op"),
        PermissionError("op"),
    ])
    def test_failure_to_run_reads_nothing(self, vault, error):
        vault.list_error = error
        assert resolve_secret("GROQ_API_KEY") is None
        assert vault.reads == []

    def test_failed_search_output_is_private(self, vault, monkeypatch, capsys, caplog):
        marker = b"synthetic-cli-output"
        run = MagicMock(side_effect=[
            subprocess.CompletedProcess(["op"], 1, stdout=marker, stderr=marker),
            subprocess.CompletedProcess(["op"], 0, stdout=b'[{"id": "' + marker + b'"}]', stderr=marker),
            subprocess.TimeoutExpired("op", 10, output=marker, stderr=marker),
        ])
        monkeypatch.setattr(utils.subprocess, "run", run)
        monkeypatch.setattr(utils, "_OP_MISS_TTL_SECONDS", 0)
        for _ in range(3):
            assert resolve_secret("GROQ_API_KEY") is None
        output = capsys.readouterr()
        assert marker.decode() not in output.out + output.err + caplog.text
        assert run.call_count == 3

    def test_one_search_for_many_names(self, vault):
        for name in REQUIRED_ENV_KEYS * 2:
            assert resolve_secret(name) == f"vault-{name}"
        assert len(vault.lists) == 1
        assert vault.names == REQUIRED_ENV_KEYS

    def test_threads_reading_different_names_share_one_search(self, vault):
        vault.list_seconds = 0.2
        results = {}
        threads = [threading.Thread(target=lambda name=name: results.update({name: resolve_secret(name)}))
                   for name in REQUIRED_ENV_KEYS]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert results == {name: f"vault-{name}" for name in REQUIRED_ENV_KEYS}
        assert len(vault.lists) == 1
        assert sorted(vault.names) == sorted(REQUIRED_ENV_KEYS)

    def test_threads_share_one_failed_search(self, vault):
        vault.list_seconds = 0.2
        vault.vaults = []
        results = []
        threads = [threading.Thread(target=lambda name=name: results.append(resolve_secret(name)))
                   for name in REQUIRED_ENV_KEYS]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert results == [None] * len(REQUIRED_ENV_KEYS)
        assert len(vault.calls) == 1

    def test_found_vault_is_kept(self, vault, clock):
        assert resolve_secret("GROQ_API_KEY") == "vault-GROQ_API_KEY"
        vault.vaults = []
        clock.now += 100_000
        assert resolve_secret("XAI_API_KEY") == "vault-XAI_API_KEY"
        assert len(vault.lists) == 1

    def test_failed_search_is_not_repeated_straight_away(self, vault, clock):
        vault.list_returncode = 1
        for name in REQUIRED_ENV_KEYS * 2:
            assert resolve_secret(name) is None
            clock.now += 1
        assert len(vault.calls) == 1

    def test_failed_search_is_retried_after_the_wait(self, vault, clock):
        vault.list_error = subprocess.TimeoutExpired(cmd="op", timeout=10)
        assert resolve_secret("GROQ_API_KEY") is None
        clock.now += 30
        assert resolve_secret("XAI_API_KEY") is None
        clock.now += 29
        vault.list_error = None
        assert resolve_secret("GROQ_API_KEY") is None
        assert len(vault.calls) == 1
        # One second past the wait. XAI was last refused 31 seconds ago, and
        # that refusal must not hide it now that the vault is known.
        clock.now += 2
        assert resolve_secret("XAI_API_KEY") == "vault-XAI_API_KEY"
        assert resolve_secret("GROQ_API_KEY") == "vault-GROQ_API_KEY"
        assert len(vault.lists) == 2
        assert vault.names == ["XAI_API_KEY", "GROQ_API_KEY"]

    def test_failed_search_is_not_a_miss_for_the_name(self, vault):
        vault.vaults = []
        assert resolve_secret("GROQ_API_KEY") is None
        assert utils._op_misses == {}
        assert utils._op_vault_missed_at is not None

    def test_missing_item_keeps_its_own_wait(self, vault, clock):
        vault.items = {}
        assert resolve_secret("META_API_KEY") is None
        vault.items = {"META_API_KEY": "now-saved"}
        clock.now += 59
        assert resolve_secret("META_API_KEY") is None
        clock.now += 2
        assert resolve_secret("META_API_KEY") == "now-saved"
        assert len(vault.lists) == 1

    def test_new_token_searches_again(self, vault):
        assert resolve_secret("GROQ_API_KEY") == "vault-GROQ_API_KEY"
        os.environ["OP_SERVICE_ACCOUNT_TOKEN"] = "ops_other"
        vault.vaults = [{"id": OTHER_VAULT_ID}]
        assert resolve_secret("GROQ_API_KEY") == "vault-GROQ_API_KEY"
        assert vault.references == [f"op://{VAULT_ID}/GROQ_API_KEY/credential",
                                    f"op://{OTHER_VAULT_ID}/GROQ_API_KEY/credential"]
        assert [kwargs["env"]["OP_SERVICE_ACCOUNT_TOKEN"] for _, kwargs in vault.calls] == [
            "ops_test", "ops_test", "ops_other", "ops_other"]

    def test_new_token_forgets_a_failed_search(self, vault, clock):
        vault.vaults = []
        assert resolve_secret("GROQ_API_KEY") is None
        os.environ["OP_SERVICE_ACCOUNT_TOKEN"] = "ops_other"
        vault.vaults = [{"id": OTHER_VAULT_ID}]
        assert resolve_secret("GROQ_API_KEY") == "vault-GROQ_API_KEY"

    def test_account_changed_during_search(self, vault, monkeypatch):
        def switch(args, **kwargs):
            if args[1] == "vault" and os.environ["OP_SERVICE_ACCOUNT_TOKEN"] == "ops_test":
                os.environ["OP_SERVICE_ACCOUNT_TOKEN"] = "ops_other"
                vault.run(args, **kwargs)
                return subprocess.CompletedProcess(args, 0, json.dumps([{"id": VAULT_ID}]).encode(), b"")
            return vault.run(args, **kwargs)

        vault.vaults = [{"id": OTHER_VAULT_ID}]
        monkeypatch.setattr(utils.subprocess, "run", switch)
        assert resolve_secret("GROQ_API_KEY") is None
        assert vault.reads == []
        assert utils._op_vault_id is None
        assert utils._op_vault_missed_at is None
        assert utils._op_misses == {}
        # The first account's vault is never read with the second account's token.
        assert resolve_secret("GROQ_API_KEY") == "vault-GROQ_API_KEY"
        assert vault.references == [f"op://{OTHER_VAULT_ID}/GROQ_API_KEY/credential"]
        assert len(vault.lists) == 2

    def test_account_changed_by_another_thread_during_search(self, vault, monkeypatch):
        started, release = threading.Event(), threading.Event()

        def run(args, **kwargs):
            token = kwargs["env"]["OP_SERVICE_ACCOUNT_TOKEN"]
            if args[1] != "vault":
                return vault.run(args, **kwargs)
            vault.run(args, **kwargs)
            if token == "ops_test":
                started.set()
                assert release.wait(10)
            vault_id = VAULT_ID if token == "ops_test" else OTHER_VAULT_ID
            return subprocess.CompletedProcess(args, 0, json.dumps([{"id": vault_id}]).encode(), b"")

        monkeypatch.setattr(utils.subprocess, "run", run)
        results = {}
        first = threading.Thread(target=lambda: results.update(first=resolve_secret("GROQ_API_KEY")))
        first.start()
        assert started.wait(10)
        first_scope = utils._op_scope
        os.environ["OP_SERVICE_ACCOUNT_TOKEN"] = "ops_other"
        second = threading.Thread(target=lambda: results.update(second=resolve_secret("XAI_API_KEY")))
        second.start()
        deadline = time.monotonic() + 10
        while utils._op_scope == first_scope and time.monotonic() < deadline:
            time.sleep(0.01)
        assert utils._op_scope != first_scope
        release.set()
        first.join(10)
        second.join(10)
        assert results == {"first": None, "second": "vault-XAI_API_KEY"}
        assert vault.references == [f"op://{OTHER_VAULT_ID}/XAI_API_KEY/credential"]
        assert utils._op_vault_id == OTHER_VAULT_ID
        assert len(vault.lists) == 2

    def test_fork_reset_forgets_the_vault(self, vault, monkeypatch):
        for name in ("_op_guard", "_op_vault_lock"):
            monkeypatch.setattr(utils, name, getattr(utils, name))
        assert resolve_secret("GROQ_API_KEY") == "vault-GROQ_API_KEY"
        assert utils._op_vault_id == VAULT_ID
        held = utils._op_vault_lock
        held.acquire()  # as if a thread that did not survive the fork held it
        try:
            utils._reset_op_cache()
            assert utils._op_vault_id is None
            assert utils._op_vault_missed_at is None
            assert utils._op_vault_lock is not held
            vault.vaults = [{"id": OTHER_VAULT_ID}]
            assert resolve_secret("GROQ_API_KEY") == "vault-GROQ_API_KEY"
            assert vault.references[-1] == f"op://{OTHER_VAULT_ID}/GROQ_API_KEY/credential"
            assert len(vault.lists) == 2
        finally:
            held.release()

    def test_fork_reset_forgets_a_failed_search(self, vault, monkeypatch):
        for name in ("_op_guard", "_op_vault_lock"):
            monkeypatch.setattr(utils, name, getattr(utils, name))
        vault.vaults = []
        assert resolve_secret("GROQ_API_KEY") is None
        utils._reset_op_cache()
        assert utils._op_vault_missed_at is None
        vault.vaults = [{"id": VAULT_ID}]
        assert resolve_secret("GROQ_API_KEY") == "vault-GROQ_API_KEY"


class TestVaultOverride:

    @pytest.mark.parametrize("name", [
        "Any Name", "a", " padded ", OTHER_VAULT_ID, "Caf\u00e9 keys", "dots.and-dashes_1", "x" * 100,
    ])
    def test_named_vault_is_read_without_a_search(self, vault, name):
        os.environ[VAULT_ENV] = name
        assert resolve_secret("GROQ_API_KEY") == "vault-GROQ_API_KEY"
        (args, kwargs), = vault.calls
        assert args == [OP_PATH, "read", "--no-newline", f"op://{name}/GROQ_API_KEY/credential"]
        assert kwargs["env"][VAULT_ENV] == name

    @pytest.mark.parametrize("name", [
        "a/b", "/", "a/", "/a", " ", "   ", "\t", "a\tb", "a\nb", "a\r", "a\x00b", "\x7f", "a\x1bb",
        "a\u200bb", "a\u00a0b", "a\u2028b", "\ud800", "x" * 101,
    ])
    def test_odd_name_reads_nothing_and_runs_nothing(self, vault, name):
        os.environ[VAULT_ENV] = name
        assert resolve_secret("GROQ_API_KEY") is None
        assert vault.calls == []

    def test_odd_name_is_not_remembered(self, vault):
        os.environ[VAULT_ENV] = "a/b"
        assert resolve_secret("GROQ_API_KEY") is None
        assert utils._op_misses == {}
        os.environ[VAULT_ENV] = "Any Name"
        assert resolve_secret("GROQ_API_KEY") == "vault-GROQ_API_KEY"
        assert vault.lists == []

    def test_empty_name_means_search(self, vault):
        os.environ[VAULT_ENV] = ""
        assert resolve_secret("GROQ_API_KEY") == "vault-GROQ_API_KEY"
        assert vault.references == [f"op://{VAULT_ID}/GROQ_API_KEY/credential"]
        assert VAULT_ENV not in vault.calls[0][1]["env"]

    def test_search_runs_without_the_variable_in_the_child(self, vault):
        resolve_secret("GROQ_API_KEY")
        for _, kwargs in vault.calls:
            assert VAULT_ENV not in kwargs["env"]

    def test_cache_is_per_vault(self, vault):
        os.environ[VAULT_ENV] = "One"
        vault.items = {"GROQ_API_KEY": "from-one"}
        assert resolve_secret("GROQ_API_KEY") == "from-one"
        assert resolve_secret("META_API_KEY") is None
        os.environ[VAULT_ENV] = "Two"
        vault.items = {"GROQ_API_KEY": "from-two", "META_API_KEY": "only-in-two"}
        assert resolve_secret("GROQ_API_KEY") == "from-two"
        assert resolve_secret("META_API_KEY") == "only-in-two"
        del os.environ[VAULT_ENV]
        vault.items = {"GROQ_API_KEY": "from-the-one-vault"}
        assert resolve_secret("GROQ_API_KEY") == "from-the-one-vault"
        assert vault.references == [
            "op://One/GROQ_API_KEY/credential", "op://One/META_API_KEY/credential",
            "op://Two/GROQ_API_KEY/credential", "op://Two/META_API_KEY/credential",
            f"op://{VAULT_ID}/GROQ_API_KEY/credential",
        ]
        assert len(vault.lists) == 1

    def test_found_vault_is_not_reused_for_a_named_one(self, vault):
        assert resolve_secret("GROQ_API_KEY") == "vault-GROQ_API_KEY"
        os.environ[VAULT_ENV] = "a/b"
        assert resolve_secret("GROQ_API_KEY") is None
        assert resolve_secret("XAI_API_KEY") is None
        assert len(vault.calls) == 2

    def test_name_changed_during_read(self, vault, monkeypatch):
        def switch(args, **kwargs):
            os.environ[VAULT_ENV] = "Two"
            return vault.run(args, **kwargs)

        os.environ[VAULT_ENV] = "One"
        monkeypatch.setattr(utils.subprocess, "run", switch)
        assert resolve_secret("GROQ_API_KEY") is None
        assert vault.references == ["op://One/GROQ_API_KEY/credential"]
        assert not utils._op_hits

    def test_name_set_during_search(self, vault, monkeypatch):
        def switch(args, **kwargs):
            os.environ[VAULT_ENV] = "Two"
            return vault.run(args, **kwargs)

        monkeypatch.setattr(utils.subprocess, "run", switch)
        assert resolve_secret("GROQ_API_KEY") is None
        assert vault.reads == []
        assert utils._op_vault_id is None

    def test_missing_item_in_a_named_vault_waits(self, vault):
        os.environ[VAULT_ENV] = "Any Name"
        vault.items = {}
        assert resolve_secret("META_API_KEY") is None
        assert resolve_secret("META_API_KEY") is None
        assert len(vault.calls) == 1


class TestNoVaultName:

    def test_router_names_no_vault(self):
        assert not hasattr(utils, "OP_VAULT")
        assert "OP_VAULT" not in skell_e_router.__all__

    def test_shipped_files_do_not_name_the_old_vault(self):
        forbidden = ("Stan Dev" + " Secrets").lower().encode()
        root = Path(__file__).resolve().parents[1]
        files = [root / "README.md", *(path for path in (root / "skell_e_router").rglob("*") if path.is_file())]
        assert len(files) > 10
        named = [str(path.relative_to(root)) for path in files if forbidden in path.read_bytes().lower()]
        assert named == []


class TestFindOp:

    FILENAME = "op.exe" if sys.platform == "win32" else "op"

    def test_project_cannot_shadow_installed_op(self, tmp_path, monkeypatch):
        project = tmp_path / "node_modules" / ".bin"
        project.mkdir(parents=True)
        (project / self.FILENAME).write_bytes(b"")
        installed = tmp_path / "Microsoft" / "WinGet" / "Links"
        installed.mkdir(parents=True)
        (installed / self.FILENAME).write_bytes(b"")
        if sys.platform == "win32":
            monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
        else:
            monkeypatch.setattr(utils, "_op_install_dirs", lambda: {installed})
        monkeypatch.setenv("PATH", str(project))
        assert real_find_op() is None
        monkeypatch.setenv("PATH", os.pathsep.join([str(project), f'"{installed}"']))
        assert real_find_op() == str(installed / self.FILENAME)

    def test_ignores_the_current_folder(self, tmp_path, monkeypatch):
        (tmp_path / self.FILENAME).write_bytes(b"")
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("PATH", os.pathsep.join(["", ".", "relative", str(tmp_path)]))
        assert real_find_op() is None

    def test_none_without_path(self, monkeypatch):
        monkeypatch.delenv("PATH", raising=False)
        assert real_find_op() is None


# ---------------------------------------------------------------------------
# Every key reader, with the variables gone and the key only in 1Password
# ---------------------------------------------------------------------------

class TestCallSites:

    @pytest.mark.parametrize("provider,name", sorted(PROVIDER_ENV_KEY.items()))
    def test_every_provider_key_resolves(self, vault, provider, name):
        model = MagicMock(provider=provider)
        _check_provider_key(model, None)
        assert _resolve_api_key(model, None) == f"vault-{name}"

    def test_missing_provider_key_still_raises(self, vault):
        vault.items = {}
        with pytest.raises(RouterError) as exc:
            _check_provider_key(MagicMock(provider="meta"), None)
        assert exc.value.code == "MISSING_ENV"
        assert exc.value.details == {"required": "META_API_KEY", "provider": "meta"}

    def test_ask_ai_hands_litellm_the_key(self, vault):
        with patch("skell_e_router.utils.litellm") as litellm:
            litellm.completion.return_value = MagicMock()
            litellm.completion.return_value.choices[0].message.content = "ok"
            litellm.completion.return_value.choices[0].finish_reason = "stop"
            ask_ai("gpt-5.6-sol", "Hi")
        assert litellm.completion.call_args.kwargs["api_key"] == "vault-OPENAI_API_KEY"

    def test_ask_ai_hands_the_gemini_sdk_the_key(self, vault):
        seen = {}

        def call(**kwargs):
            seen.update(kwargs)
            raise RuntimeError("stop here")

        with patch("skell_e_router.utils._call_gemini_direct", side_effect=call):
            with pytest.raises(RouterError):
                ask_ai("gemini-3-flash-preview", "Hi", direct_sdk=True)
        assert seen["api_key"] == "vault-GEMINI_API_KEY"

    def test_ask_ai_hands_the_anthropic_sdk_the_key(self, vault):
        seen = {}

        def call(**kwargs):
            seen.update(kwargs)
            raise RuntimeError("stop here")

        with patch("skell_e_router.utils._call_anthropic_direct", side_effect=call):
            with pytest.raises(RouterError):
                ask_ai("claude-haiku-4-5", "Hi", direct_sdk=True)
        assert seen["api_key"] == "vault-ANTHROPIC_API_KEY"

    @pytest.mark.parametrize("direct,alias,call_name,name", [
        (_ask_ai_direct_gemini, "gemini-3-flash-preview", "_call_gemini_direct", "GEMINI_API_KEY"),
        (_ask_ai_direct_anthropic, "claude-haiku-4-5", "_call_anthropic_direct", "ANTHROPIC_API_KEY"),
    ])
    def test_direct_paths_resolve_when_called_without_a_key(self, vault, direct, alias, call_name, name):
        seen = {}

        def call(**kwargs):
            seen.update(kwargs)
            raise RuntimeError("stop here")

        with patch(f"skell_e_router.utils.{call_name}", side_effect=call):
            with pytest.raises(RouterError):
                direct(resolve_model_alias(alias), [{"role": "user", "content": "Hi"}], None,
                       "none", False, None, {})
        assert seen["api_key"] == f"vault-{name}"

    def test_upload_file(self, vault):
        with patch("skell_e_router.utils.litellm") as litellm:
            litellm.create_file.return_value = MagicMock(id="files/abc")
            upload_file(b"bytes", "video/mp4", wait_until_ready=False)
        assert litellm.create_file.call_args.kwargs["api_key"] == "vault-GEMINI_API_KEY"

    def test_upload_file_missing_key(self, vault):
        vault.items = {}
        with pytest.raises(RouterError) as exc:
            upload_file(b"bytes", "video/mp4", wait_until_ready=False)
        assert exc.value.code == "MISSING_ENV"

    def test_image_key(self, vault):
        assert _resolve_image_key(resolve_image_alias("gpt-image"), None) == "vault-OPENAI_API_KEY"

    def test_image_key_missing(self, vault):
        vault.items = {}
        with pytest.raises(RouterError) as exc:
            _resolve_image_key(resolve_image_alias("gpt-image"), None)
        assert exc.value.code == "MISSING_ENV"

    @pytest.mark.parametrize("alias,literal_text,name", [
        ("openai-embedding-3-large", False, "OPENAI_API_KEY"),
        ("gemini-embedding-2", False, "GEMINI_API_KEY"),
        ("gemini-embedding-2", True, "GEMINI_API_KEY"),
    ])
    def test_embedding_key(self, vault, alias, literal_text, name):
        with patch("skell_e_router.embeddings.litellm.embedding") as embedding:
            embedding.return_value = make_litellm_embedding_response()
            get_embedding(alias, "hello", literal_text=literal_text)
        assert embedding.call_args.kwargs["api_key"] == f"vault-{name}"

    def test_embedding_missing_key(self, vault):
        vault.items = {}
        with pytest.raises(RouterError) as exc:
            get_embedding("gemini-embedding-2", "hello", literal_text=True)
        assert exc.value.code == "MISSING_ENV"

    def test_deep_research_client(self, vault):
        with patch("skell_e_router.gemini_deep_research.genai") as genai, \
                patch("skell_e_router.gemini_deep_research.GENAI_AVAILABLE", True):
            dr_get_client(None)
        genai.Client.assert_called_once_with(api_key="vault-GEMINI_API_KEY", http_options={"api_version": "v1beta"})

    def test_deep_research_missing_key(self, vault):
        vault.items = {}
        with patch("skell_e_router.gemini_deep_research.GENAI_AVAILABLE", True):
            with pytest.raises(DeepResearchError) as exc:
                dr_get_client(None)
        assert exc.value.code == "MISSING_API_KEY"

    def test_classify_reads_the_vault_without_config(self, vault, monkeypatch):
        post = MagicMock(return_value=http_response())
        monkeypatch.setattr(classification, "_http", lambda: MagicMock(post=post))
        classification.classify("jev", {"message": "Refund me"}, QUESTIONS)
        assert sent_headers(post.call_args) == {"Authorization": "Bearer vault-TYPESAFE_API_KEY"}

    def test_classify_config_dict_stays_the_only_source(self, vault):
        with pytest.raises(RouterError, match="MISSING_ENV"):
            classification.classify("jev", {"message": "Refund me"}, QUESTIONS, config={})
        assert vault.calls == []

    def test_check_environment_variables_passes_from_the_vault(self, vault):
        assert check_environment_variables() is True
        assert sorted(vault.names) == sorted(REQUIRED_ENV_KEYS)

    def test_check_environment_variables_names_what_is_missing(self, vault):
        os.environ["OPENAI_API_KEY"] = "sk-env"
        vault.items = {"GROQ_API_KEY": "gsk"}
        with pytest.raises(RouterError) as exc:
            check_environment_variables(config={"xai_api_key": "xai"})
        assert exc.value.code == "MISSING_ENV"
        assert exc.value.details["missing"] == ["GEMINI_API_KEY", "ANTHROPIC_API_KEY", "DEEPINFRA_API_KEY"]
        # Tracebacks with locals must not dump the other providers' credentials.
        frame = exc.traceback[-1].frame
        assert all(type(item) is bool for item in frame.f_locals["found"])

