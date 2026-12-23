For developers. Final review of `ci/test-matrix`, covering `b4f2b99..23399265fef2e6ba88ab7fb682aebd9d7fd0be00`.

# Router test matrix

**Clear to merge at 2339926.** I reproduced the manual test case and verified that the fix preserves the earlier checks. No open findings.

## Manual audio tests

I ran both test files from the audio handoff with LiteLLM 1.100.1, google-genai 2.23.0, the packaged model list and `SKELL_E_ROUTER_LITELLM_VERSIONS_RUN=1`. All 152 tests passed. The flag hid the closing note. The file named `1` kept its contents and modification time, and no other file appeared in the working directory. This closes TP5.

## Empty runs and stale counts

The script supplies a fresh `SKELL_E_ROUTER_PASSED_COUNT_FILE` for each pytest process. I reused the installed pair for these checks and ran the real pytest processes.

- The control passed 45 runner tests on each model list. With `--collect-only`, pytest exited 0 but the script exited 1 on all three trials. The inherited setting was absent, empty or pointed to a file containing 888. Both lists reported zero passes each time. The old file stayed unchanged, and all eight temporary directories disappeared.
- I also changed the setting after the script prepared the child environment. Removing it, clearing it or redirecting it to an old count all failed the run. In the redirected case pytest wrote zero to the alternate file. The script never read that file.
- Eight simulated matrices used 96 distinct paths and removed them all. A missing count, a zero count or a nonzero pytest exit with a positive count failed the matrix on either list. Both controls passed. TP3 stays fixed.

## Other checks

The actual production pin is 1.106.6. Both commands recognized pins with spaces and extras and rejected unlisted pins, missing requirements, ranges, wildcards and duplicate pins. All 16 checks for missing, empty or incorrectly typed version lists stopped before installation. TP1 and TP2 stay fixed.

On Python 3.10.21 with LiteLLM 1.114.2, 44 runner tests passed and the test requiring Python 3.11 skipped. TP4 stays fixed. This focused check does not cover the separate Python 3.10 issues already in `docs/TASKS.md`.

I checked the commit in all seven [GitHub job logs](https://github.com/stanprokopenko/skell-e-router/actions/runs/51243681838). Each of the six version pairs ran both lists. All 12 counts matched pytest, with 2,099 passes and three Windows-only skips per run.
