"""Run the test suite on every LiteLLM, google-genai and Anthropic SDK version the router supports.

A green suite on one LiteLLM says nothing about another. The router calls and
overrides LiteLLM internals, and those change between releases: 3.59.0 passed
on LiteLLM 1.100.1 and failed every OpenAI Responses call on 1.106.6, the
version skell-e-web runs in production. google-genai 3.0 changed its default
API version the same way, and so did Anthropic SDK 2.0.

The versions are listed once, in pyproject.toml under
[tool.skell-e-router.tested-versions], oldest first. Every LiteLLM runs with
every google-genai, on the last Anthropic SDK in the list. The other Anthropic
SDKs run once each, with the last LiteLLM and google-genai: LiteLLM and
google-genai do not use that SDK, so a full product would only repeat runs. The
script stops if the list misses the minimum LiteLLM or Anthropic SDK in
pyproject.toml. When a skell-e-web checkout is next to this repo, it also stops
if the list misses the LiteLLM pin in that repo's backend/requirements.txt, or
if it cannot read one exact pin there.

Each combination runs twice, once per model list LiteLLM can be on. LiteLLM reads
the list at import: "remote" is the current one it downloads, "local" is the
copy inside the package, used when LITELLM_LOCAL_MODEL_COST_MAP=True (Solar
Sailer sets it) or the download fails. The local copy does not know models
released after that LiteLLM, and LiteLLM drops what its list says a model
cannot take. A run that lands on the other list than the one asked for stops.

Usage, from the repo root or a worktree:
  python scripts/test_litellm_versions.py --venv-dir D:\\agent-builds\\skell-e-router\\<task>-<date>
  python scripts/test_litellm_versions.py --venv-dir <dir> --also 1.115.0 -- -k responses
  python scripts/test_litellm_versions.py --venv-dir <dir> --litellm 1.106.6 --google-genai 3.12.0 --anthropic 2.25.0

.github/workflows/tests.yml runs the last form once per combination, taken from --list-json.

One environment per combination is built under --venv-dir and reused on later runs.
Exit code 0 only if every run passed at least one test and failed none.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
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
    anthropic: str

    def __str__(self) -> str:
        return f"LiteLLM {self.litellm} with google-genai {self.google_genai} and anthropic {self.anthropic}"


def combinations(litellm: list[str], google_genai: list[str], anthropic: list[str],
                 also: list[str]) -> list[Combination]:
    """Every LiteLLM with every google-genai, then each older Anthropic SDK once.

    ``also`` holds extra LiteLLM versions. The older SDKs stay on the last one in
    ``litellm``, so an extra version adds runs and never replaces one.
    """
    return [*(Combination(lite, genai, anthropic[-1])
              for lite in dict.fromkeys([*litellm, *also]) for genai in google_genai),
            *(Combination(litellm[-1], google_genai[-1], older) for older in anthropic[:-1])]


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


def minimum_version(library: str) -> str:
    dependencies = "\n".join(pyproject()["project"]["dependencies"])
    return re.search(rf"^{library}(?:\[[^\]]*\])?>=([\w.]+)", dependencies, re.MULTILINE).group(1)


def main_checkout() -> Path:
    """The repo's main checkout, also when this file runs from a worktree."""
    common = run(["git", "-C", REPO, "rev-parse", "--path-format=absolute", "--git-common-dir"],
                 capture_output=True, text=True).stdout.strip()
    return Path(common).parent if common else REPO


def skell_e_web_version() -> str | None:
    """The LiteLLM skell-e-web pins. None only when there is no checkout to read, as on GitHub.

    A checkout whose pin cannot be read stops the script. Skipping it would pass
    a release check that never looked at production's version.
    """
    checkout = main_checkout().parent / "skell-e-web"
    if not checkout.is_dir():
        return None
    requirements = checkout / "backend" / "requirements.txt"
    text = requirements.read_text(encoding="utf-8-sig") if requirements.is_file() else ""
    lines = [re.sub(r"(^|\s)#.*", "", line).strip() for line in text.splitlines()]
    found = [line for line in lines if re.match(r"litellm(?![\w.-])", line, re.IGNORECASE)]
    # The whole version, so a suffix such as rc1 or .post2 is compared too.
    pins = [re.fullmatch(r"litellm\s*(?:\[[^\]]*\])?\s*==\s*([\w.!+-]+)", line, re.IGNORECASE) for line in found]
    if len(pins) != 1 or pins[0] is None:
        raise SystemExit(f"Need one exact LiteLLM pin, litellm==VERSION, in {requirements}. Found: {found or 'none'}. "
                         "Without it nothing compares production's version with the list in pyproject.toml.")
    return pins[0].group(1)


def missing_versions(listed: dict[str, list[str]]) -> list[str]:
    """Why this list cannot vouch for the versions that ship. Empty when it can."""
    problems = []
    for library in ("litellm", "anthropic"):
        minimum = minimum_version(library)
        if minimum not in listed[library]:
            problems.append(f"the {library} minimum in pyproject.toml, {minimum}")
    web = skell_e_web_version()
    if web and web not in listed["litellm"]:
        problems.append(f"skell-e-web's production pin, {web}")
    return problems


def environment(venv_dir: Path, combination: Combination) -> Path:
    """Python of an environment holding this checkout and exactly these versions."""
    home = venv_dir / "-".join(["litellm", combination.litellm, "genai", combination.google_genai,
                                "anthropic", combination.anthropic])
    python = home / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.is_file():
        run([sys.executable, "-m", "venv", home], check=True)
    # Every run: points the environment at this checkout and adds new dependencies.
    if show([python, "-m", "pip", "install", "--quiet", "--disable-pip-version-check", "-e", REPO,
             f"litellm[mcp]=={combination.litellm}", f"google-genai=={combination.google_genai}",
             f"anthropic=={combination.anthropic}", *TEST_TOOLS]):
        raise SystemExit(f"Could not install {combination} into {home}.")
    # The tests block the network. LiteLLM 1.100.1 downloads this tokenizer on first use.
    installed = run([python, "-W", "ignore", "-c",
                     "import litellm, tiktoken; tiktoken.get_encoding('o200k_base'); "
                     "from importlib.metadata import version; "
                     "print(version('litellm'), version('google-genai'), version('anthropic'))"],
                    stdout=subprocess.PIPE, text=True, check=True).stdout.split()[-3:]
    if installed != list(combination):
        raise SystemExit(f"Wanted {combination} in {home}, found {' and '.join(installed)}.")
    return python


def run_suite(python: Path, model_list: str, pytest_args: list[str]) -> str:
    """Run the suite on one model list and say how it ended: "passed, ..." or "FAILED, ...".

    pytest also exits 0 when it only lists tests. So tests/conftest.py writes the
    number of tests that passed to a file, and a run without any is a failure.
    """
    with tempfile.TemporaryDirectory() as folder:
        passed = Path(folder) / "passed"
        code = show([python, "-m", "pytest", "-q", "-rfEs", "-p", "no:cacheprovider", "tests", *pytest_args],
                    cwd=REPO, env={**os.environ, "SKELL_E_ROUTER_LITELLM_VERSIONS_RUN": "1",
                                   "SKELL_E_ROUTER_PASSED_COUNT_FILE": str(passed),
                                   "LITELLM_LOCAL_MODEL_COST_MAP": MODEL_LISTS[model_list],
                                   "SKELL_E_ROUTER_EXPECT_MODEL_LIST": model_list})
        count = int(passed.read_text(encoding="utf-8")) if passed.is_file() else 0
    if code:
        return f"FAILED, pytest exit code {code}"
    return f"passed, {count} tests" if count else "FAILED, no test passed"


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
    parser.add_argument("--anthropic", action="append", metavar="VERSION",
                        help="run only this Anthropic SDK version; repeat for several")
    parser.add_argument("--list-json", action="store_true",
                        help="print the combinations as a GitHub Actions matrix and stop")
    parser.add_argument("pytest_args", nargs="*", help="arguments for pytest, after --")
    args = parser.parse_args(argv)

    listed = tested_versions()
    for library in ("litellm", "google-genai", "anthropic"):
        if not isinstance(listed.get(library), list) or not listed[library]:
            parser.error(f"[tool.skell-e-router.tested-versions] in pyproject.toml needs a list of at least "
                         f"one {library} version.")
    missing = missing_versions(listed)
    if missing:
        parser.error(f"[tool.skell-e-router.tested-versions] in pyproject.toml misses {' and '.join(missing)}. "
                     "Add it there.")
    litellm_versions = list(dict.fromkeys(args.litellm or listed["litellm"]))
    genai_versions = list(dict.fromkeys(args.google_genai or listed["google-genai"]))
    anthropic_versions = list(dict.fromkeys(args.anthropic or listed["anthropic"]))
    selected = combinations(litellm_versions, genai_versions, anthropic_versions, args.also)

    if args.list_json:
        print(json.dumps({"include": [combination._asdict() for combination in selected]}))
        return 0
    if args.venv_dir is None:
        parser.error("pass --venv-dir. On Stan's PC use D:\\agent-builds\\skell-e-router\\<task>-<date>.")

    results = {}
    for combination in selected:
        python = environment(args.venv_dir, combination)
        for model_list in MODEL_LISTS:
            print(f"\n=== {combination}, {model_list} model list ===", flush=True)
            results[combination, model_list] = run_suite(python, model_list, args.pytest_args)

    print("\n=== Result ===")
    for (combination, model_list), result in results.items():
        print(f"{combination}, {model_list} model list: {result}")
    if args.litellm or args.google_genai or args.anthropic or args.pytest_args:
        print("This run was limited by its arguments. It does not cover the whole list and suite.")
    return 0 if all(result.startswith("passed") for result in results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
