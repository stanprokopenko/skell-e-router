"""Run the test suite on every LiteLLM version the router ships with.

A green suite on one LiteLLM says nothing about another. The router calls and
overrides LiteLLM internals, and those change between releases: 3.59.0 passed
on LiteLLM 1.100.1 and failed every OpenAI Responses call on 1.106.6, the
version skell-e-web runs in production.

Versions tested:
  - the minimum in pyproject.toml (Solar Sailer and the shared Python pin it)
  - the pin in skell-e-web's backend/requirements.txt, read from the checkout
    next to this repo, or the version passed with --web-version. With neither,
    the script stops: a run without production's version proves nothing about it
  - any passed with --also, for example the release you plan to move to

Each version runs twice, once per model list LiteLLM can be on. LiteLLM reads
the list at import: "remote" is the current one it downloads, "local" is the
copy inside the package, used when LITELLM_LOCAL_MODEL_COST_MAP=True (Solar
Sailer sets it) or the download fails. The local copy does not know models
released after that LiteLLM, and LiteLLM drops what its list says a model
cannot take. A run that lands on the other list than the one asked for stops.

Usage, from the repo root or a worktree:
  python scripts/test_litellm_versions.py --venv-dir D:\\agent-builds\\skell-e-router\\<task>-<date>
  python scripts/test_litellm_versions.py --venv-dir <dir> --also 1.114.2 -- -k responses

One environment per version is built under --venv-dir and reused on later runs.
Exit code 0 only if the suite passes on every version.
"""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
TEST_TOOLS = ("pytest", "pytest-asyncio", "orjson")  # orjson: skell-e-web installs it beside LiteLLM
# LiteLLM's name for each model list -> the LITELLM_LOCAL_MODEL_COST_MAP value that selects it.
MODEL_LISTS = {"remote": "False", "local": "True"}


def run(command, **kwargs):
    return subprocess.run([str(part) for part in command], creationflags=NO_WINDOW, **kwargs)


def show(command, **kwargs) -> int:
    """Run and print the output as it arrives. A windowless child has no console to print to."""
    process = subprocess.Popen([str(part) for part in command], creationflags=NO_WINDOW, text=True,
                               encoding="utf-8", errors="replace",
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, **kwargs)
    for line in process.stdout:
        print(line, end="", flush=True)
    return process.wait()


def minimum_version() -> str:
    text = (REPO / "pyproject.toml").read_text(encoding="utf-8")
    return re.search(r'"litellm(?:\[[^\]]*\])?>=([\d.]+)', text).group(1)


def main_checkout() -> Path:
    """The repo's main checkout, also when this file runs from a worktree."""
    common = run(["git", "-C", REPO, "rev-parse", "--path-format=absolute", "--git-common-dir"],
                 capture_output=True, text=True).stdout.strip()
    return Path(common).parent if common else REPO


def skell_e_web_version() -> str | None:
    requirements = main_checkout().parent / "skell-e-web" / "backend" / "requirements.txt"
    if not requirements.is_file():
        return None
    match = re.search(r"^litellm==([\d.]+)", requirements.read_text(encoding="utf-8"), re.MULTILINE)
    return match.group(1) if match else None


def environment(venv_dir: Path, version: str) -> Path:
    """Python of an environment holding this checkout and exactly this LiteLLM."""
    home = venv_dir / f"litellm-{version}"
    python = home / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.is_file():
        run([sys.executable, "-m", "venv", home], check=True)
    # Every run: points the environment at this checkout and adds new dependencies.
    if show([python, "-m", "pip", "install", "--quiet", "--disable-pip-version-check",
             "-e", REPO, f"litellm[mcp]=={version}", *TEST_TOOLS]):
        raise SystemExit(f"Could not install LiteLLM {version} into {home}.")
    # The tests block the network. LiteLLM 1.100.1 downloads this tokenizer on first use.
    installed = run([python, "-W", "ignore", "-c",
                     "import litellm, tiktoken; tiktoken.get_encoding('o200k_base'); "
                     "from importlib.metadata import version; print(version('litellm'))"],
                    capture_output=True, text=True, check=True).stdout.split()[-1]
    if installed != version:
        raise SystemExit(f"Wanted LiteLLM {version} in {home}, found {installed}.")
    return python


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--web-version", metavar="VERSION",
                        help="LiteLLM version skell-e-web runs, when its checkout is not next to this repo")
    parser.add_argument("--venv-dir", type=Path, default=os.environ.get("SKELL_E_ROUTER_TEST_VENVS"),
                        help="folder for one environment per version (or set SKELL_E_ROUTER_TEST_VENVS)")
    parser.add_argument("--also", action="append", default=[], metavar="VERSION",
                        help="one more LiteLLM version to test; repeat for several")
    parser.add_argument("pytest_args", nargs="*", help="arguments for pytest, after --")
    args = parser.parse_args(argv)
    if args.venv_dir is None:
        parser.error("pass --venv-dir. On Stan's PC use D:\\agent-builds\\skell-e-router\\<task>-<date>.")

    web = args.web_version or skell_e_web_version()
    if web is None:
        parser.error("skell-e-web's LiteLLM pin was not found in backend/requirements.txt of a checkout "
                     "next to this repo. Pass the version production runs with --web-version.")
    versions = list(dict.fromkeys([minimum_version(), web, *args.also]))

    results = {}
    for version in versions:
        python = environment(Path(args.venv_dir), version)
        for model_list, local_only in MODEL_LISTS.items():
            print(f"\n=== LiteLLM {version}, {model_list} model list ===", flush=True)
            results[version, model_list] = show(
                [python, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests", *args.pytest_args],
                cwd=REPO, env={**os.environ, "SKELL_E_ROUTER_LITELLM_VERSIONS_RUN": "1",
                               "LITELLM_LOCAL_MODEL_COST_MAP": local_only,
                               "SKELL_E_ROUTER_EXPECT_MODEL_LIST": model_list})

    print("\n=== Result ===")
    for (version, model_list), code in results.items():
        note = " (skell-e-web production)" if version == web else ""
        print(f"LiteLLM {version}{note}, {model_list} model list: "
              f"{'passed' if code == 0 else f'FAILED, pytest exit code {code}'}")
    return 0 if all(code == 0 for code in results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
