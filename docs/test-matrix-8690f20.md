For developers. Round 1 of the public router CI review, `b77824b..8690f20d37f2ff2b5d7d3b6eddde274d94fe49fe`.

# Router test matrix

**Not clear.** The current six GitHub jobs test both model lists. The local release check can miss the version in production, and the runner can report success without running tests. No router code or package version changed.

## Findings for the builder

### TP1, medium. The production check can silently disappear

At `scripts/test_litellm_versions.py:94-110`, a missing checkout and a requirements file with an unrecognized pin both return `None`. A release maintainer can follow the README and still miss a production upgrade. I substituted requirements text in memory. With `litellm==1.108.1`, the list command stopped with exit 2. Both `litellm == 1.108.1` and `litellm[mcp]==1.108.1` are valid pins, yet the command returned the old six pairs and exit 0. An empty file did the same.

Keep the no-checkout path for GitHub. When the sibling checkout exists, require a readable exact pin and handle spaces and extras. Maintainers would need to resolve missing or ambiguous pins before release. The current pin, 1.106.6, matches. A separate override is unnecessary.

### TP2, medium. An empty Google version list passes locally

At `scripts/test_litellm_versions.py:155-160,180`, I supplied `google-genai = []` in memory. The list command emitted an empty include array. The regular command created zero environments and exited 0. The test for a nonempty list never gets a chance to run. This proves a local false pass. I did not submit an empty matrix to GitHub.

Reject empty version lists before either command returns a result. Anyone editing the list would have to keep at least one version of each library.

### TP3, low. Listing tests counts as passing them

At `scripts/test_litellm_versions.py:169-180`, the runner treats every pytest exit 0 as a pass. I reused the installed 1.100.1 and 2.23.0 pair in place of the install step and ran real pytest processes with `-k litellm_versions_script`. Both lists passed 15 tests. Adding `--collect-only` ran zero tests, yet both summaries still said passed and the runner exited 0. This also existed before the branch. The workflow does not supply this option.

Have matrix runs fail or report collection separately when pytest only collects tests, including through `PYTEST_ADDOPTS`. Contributors can still list tests with plain pytest.

### TP4, low. Plain pytest on Python 3.10 loses the runner tests

The README specifies 3.11 for the matrix. Ordinary tests also load the script at `tests/test_litellm_versions_script.py:23`. I loaded it with Python 3.10.21 and got `ModuleNotFoundError` at line 39. [Python added tomllib in 3.11](https://docs.python.org/3/library/tomllib.html). The router still declares support for 3.10.

Use a test-only TOML backport on 3.10 or explicitly skip these tooling tests there. The choice costs one test dependency or some local coverage. GitHub runs 3.11.

## What I verified

- The public workflow uses `pull_request` and branch pushes, GitHub-hosted runners and full commit IDs for both actions. Checkout disables credential persistence. All seven jobs logged only contents and metadata read access. The file references no secrets. [GitHub limits fork pull requests to a read-only token and withholds repository secrets](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#workflows-in-forked-repositories). I checked the configuration and logs without submitting a fork.
- In the [green push](https://github.com/stanprokopenko/skell-e-router/actions/runs/51237594356), all jobs checked out the reviewed head. Each of the six pairs logged a separate remote and local pytest run. Each passed 2,069 tests and skipped three Windows tests. The script checks installed versions before pytest. The session hook checks the loaded list and waits for the remote refresh to finish.
- I simulated a single failing pytest process at 1.106.6 with 3.12.0, first on the packaged list and then on the downloaded list. Both trials attempted all 12 runs and returned 1. The all-pass control returned 0.
- The [red push](https://github.com/stanprokopenko/skell-e-router/actions/runs/51182454152) tested `af5e688` from [closed PR 3](https://github.com/stanprokopenko/skell-e-router/pull/3). That commit changed only the Responses handler, removing keyword forwarding and some input checks. All six jobs logged an unexpected `drop_params` argument and exited 1. The workflow file is identical to the reviewed one. That earlier script ran once per pair, so the red run proves regression detection only. The separate trials above check both lists.
