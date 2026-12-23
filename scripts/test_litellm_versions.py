"""Run the test suite on every LiteLLM and google-genai version the router supports.

A green suite on one LiteLLM says nothing about another. The router calls and
overrides LiteLLM internals, and those change between releases: 3.59.0 passed
on LiteLLM 1.100.1 and failed every OpenAI Responses call on 1.106.6, the
version skell-e-web runs in production. google-genai 3.0 changed its default
API version the same way.

The versions are listed once, in pyproject.toml under
[tool.skell-e-router.tested-versions]. Every LiteLLM runs with every
google-genai. The script stops if the list misses the minimum LiteLLM in
pyproject.toml, or the pin in skell-e-web's backend/requirements.txt when that
checkout is next to this repo.

Each combination runs twice, once per model list LiteLLM can be on. LiteLLM reads
the list at import: "remote" is the current one it downloads, "local" is the
copy inside the package, used when LITELLM_LOCAL_MODEL_COST_MAP=True (Solar
Sailer sets it) or the download fails. The local copy does not know models
released after that LiteLLM, and LiteLLM drops what its list says a model
cannot take. A run that lands on the other list than the one asked for stops.

Usage, from the repo root or a worktree:
  python scripts/test_litellm_versions.py --venv-dir D:\\agent-builds\\skell-e-router\\<task>-<date>
  python scripts/test_litellm_versions.py --venv-dir <dir> --also 1.115.0 -- -k responses
  python scripts/test_litellm_versions.py --venv-dir <dir> --litellm 1.106.6 --google-genai 3.12.0

.github/workflows/tests.yml runs the last form once per combination, taken from --list-json.

One environment per combination is built under --venv-dir and reused on later runs.
Exit code 0 only if the suite passes on every combination that ran.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import NamedTuple

REPO = Path(__file__).resolve().parent.parent
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
TEST_TOOLS = ("pytest", "pytest-asyncio", "orjson")  # orjson: skell-e-web installs it beside LiteLLM
# LiteLLM's name for each model list -> the LITELLM_LOCAL_MODEL_COST_MAP value that selects it.
MODEL_LISTS = {"remote": "False", "local": "True"}


class Combination(NamedTuple):
    """One environment the suite runs in."""

    litellm: str
    google_genai: str

    def __str__(self) -> str:
        return f"LiteLLM {self.litellm} with google-genai {self.google_genai}"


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


def pyproject() -> dict:
    return tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))


def tested_versions() -> dict[str, list[str]]:
    return pyproject()["tool"]["skell-e-router"]["tested-versions"]


def minimum_version() -> str:
    dependencies = "\n".join(pyproject()["project"]["dependencies"])
    return re.search(r"^litellm(?:\[[^\]]*\])?>=([\w.]+)", dependencies, re.MULTILINE).group(1)


def main_checkout() -> Path:
    """The repo's main checkout, also when this file runs from a worktree."""
    common = run(["git", "-C", REPO, "rev-parse", "--path-format=absolute", "--git-common-dir"],
                 capture_output=True, text=True).stdout.strip()
    return Path(common).parent if common else REPO


def skell_e_web_version() -> str | None:
    requirements = main_checkout().parent / "skell-e-web" / "backend" / "requirements.txt"
    if not requirements.is_file():
        return None
    # The whole version, so a suffix such as rc1 or .post2 is compared too.
    match = re.search(r"^litellm==([^\s#;,]+)", requirements.read_text(encoding="utf-8"), re.MULTILINE)
    return match.group(1) if match else None


def missing_versions(listed: list[str]) -> list[str]:
    """Why this LiteLLM list cannot vouch for the versions that ship. Empty when it can."""
    problems = []
    if minimum_version() not in listed:
        problems.append(f"the minimum in pyproject.toml, {minimum_version()}")
    web = skell_e_web_version()
    if web and web not in listed:
        problems.append(f"skell-e-web's production pin, {web}")
    return problems


def environment(venv_dir: Path, combination: Combination) -> Path:
    """Python of an environment holding this checkout and exactly these versions."""
    home = venv_dir / f"litellm-{combination.litellm}-genai-{combination.google_genai}"
    python = home / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.is_file():
        run([sys.executable, "-m", "venv", home], check=True)
    # Every run: points the environment at this checkout and adds new dependencies.
    if show([python, "-m", "pip", "install", "--quiet", "--disable-pip-version-check", "-e", REPO,
             f"litellm[mcp]=={combination.litellm}", f"google-genai=={combination.google_genai}", *TEST_TOOLS]):
        raise SystemExit(f"Could not install {combination} into {home}.")
    # The tests block the network. LiteLLM 1.100.1 downloads this tokenizer on first use.
    installed = run([python, "-W", "ignore", "-c",
                     "import litellm, tiktoken; tiktoken.get_encoding('o200k_base'); "
                     "from importlib.metadata import version; print(version('litellm'), version('google-genai'))"],
                    stdout=subprocess.PIPE, text=True, check=True).stdout.split()[-2:]
    if installed != list(combination):
        raise SystemExit(f"Wanted {combination} in {home}, found {' and '.join(installed)}.")
    return python


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--venv-dir", type=Path, default=os.environ.get("SKELL_E_ROUTER_TEST_VENVS"),
                        help="folder for one environment per combination (or set SKELL_E_ROUTER_TEST_VENVS)")
    parser.add_argument("--also", action="append", default=[], metavar="VERSION",
                        help="one more LiteLLM version on top of the list; repeat for several")
    parser.add_argument("--litellm", action="append", metavar="VERSION",
                        help="run only this LiteLLM version; repeat for several")
    parser.add_argument("--google-genai", action="append", metavar="VERSION",
                        help="run only this google-genai version; repeat for several")
    parser.add_argument("--list-json", action="store_true",
                        help="print the combinations as a GitHub Actions matrix and stop")
    parser.add_argument("pytest_args", nargs="*", help="arguments for pytest, after --")
    args = parser.parse_args(argv)

    listed = tested_versions()
    missing = missing_versions(listed["litellm"])
    if missing:
        parser.error(f"[tool.skell-e-router.tested-versions] in pyproject.toml misses {' and '.join(missing)}. "
                     "Add it there.")
    litellm_versions = list(dict.fromkeys([*(args.litellm or listed["litellm"]), *args.also]))
    genai_versions = list(dict.fromkeys(args.google_genai or listed["google-genai"]))
    combinations = [Combination(litellm, genai) for litellm in litellm_versions for genai in genai_versions]

    if args.list_json:
        print(json.dumps({"include": [combination._asdict() for combination in combinations]}))
        return 0
    if args.venv_dir is None:
        parser.error("pass --venv-dir. On Stan's PC use D:\\agent-builds\\skell-e-router\\<task>-<date>.")

    results = {}
    for combination in combinations:
        python = environment(args.venv_dir, combination)
        for model_list, local_only in MODEL_LISTS.items():
            print(f"\n=== {combination}, {model_list} model list ===", flush=True)
            results[combination, model_list] = show(
                [python, "-m", "pytest", "-q", "-rfEs", "-p", "no:cacheprovider", "tests", *args.pytest_args],
                cwd=REPO, env={**os.environ, "SKELL_E_ROUTER_LITELLM_VERSIONS_RUN": "1",
                               "LITELLM_LOCAL_MODEL_COST_MAP": local_only,
                               "SKELL_E_ROUTER_EXPECT_MODEL_LIST": model_list})

    print("\n=== Result ===")
    for (combination, model_list), code in results.items():
        print(f"{combination}, {model_list} model list: {'passed' if code == 0 else f'FAILED, pytest exit code {code}'}")
    if args.litellm or args.google_genai:
        print("This run was limited by --litellm or --google-genai. It does not cover the whole list.")
    return 0 if all(code == 0 for code in results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
