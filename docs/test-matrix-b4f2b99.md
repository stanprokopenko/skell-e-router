For developers. Round 2 covers `8690f20..b4f2b9940f0b51ccaecbbc167937d565522ca76d`.

# Router test matrix

**Not clear.** All four original fixes held. The new counter introduces one file overwrite in the documented manual test command. The GitHub jobs use fresh files and passed.

## TP5, medium. The old test flag can overwrite a local file

The [audio handoff](handoffs/2026-12-22-audio-per-call-capability.md#commands-and-resources) tells developers to set `SKELL_E_ROUTER_LITELLM_VERSIONS_RUN=1` for a manual run. Previously that flag hid the single-run summary. Now `tests/conftest.py:58-60` treats its value as a path and writes the number of passing tests there. Anyone following those instructions can overwrite a file named `1` in the working directory.

I created a disposable file named `1` containing `review sentinel` and ran the two audio test files with the documented settings on the packaged model list. Pytest exited 0 with 152 passes. The file now contained only `152`.

Give the pass-count path its own environment variable. Keep the old flag for suppressing the summary. Test that an existing `1` survives a manual run and that matrix runs still reject a missing count. This costs a small change to the runner and hook. The old command can stay as written.

## Checks on the four fixes in cefdda0

- **TP1 passed.** The real sibling checkout reports 1.106.6. In a temporary checkout, spaces and extras worked for a listed pin and both commands rejected the same forms for an unlisted pin. A missing requirements file, empty file, version range, duplicate pins, wildcard or conditional pin stopped the check. An absent checkout allowed the six pairs.
- **TP2 passed.** I removed each library key in turn and tried an empty list, a string and a table. All 16 combinations of library, input and command exited 2 before installation.
- **TP3 passed.** I reused the installed 1.100.1 and 2.23.0 pair for real pytest runs on both lists. Each passed 44 runner tests. Repeating with `--collect-only` wrote two zero counts and the runner exited 1. An inherited file containing `9999` stayed untouched. All four count paths were unique and their directories disappeared after use.
- **TP4 passed.** On Python 3.10.21 with LiteLLM 1.114.2, 43 runner tests passed and the one requiring `tomllib` skipped. This was a focused test. The broader Python 3.10 issues are recorded in `docs/TASKS.md`.

## Isolation and GitHub evidence

I kept the real temporary directory logic and simulated child exits and count writes. Two batches of 12 concurrent calls plus three sequential matrices used 60 distinct paths, all absent before writing and removed afterward. Missing and zero counts failed. A positive count with a nonzero exit failed. Omitting just the last pair's remote or local count returned 1 with 11 passes. The control returned 0 with 12 passes.

Both the [fix push](https://github.com/stanprokopenko/skell-e-router/actions/runs/51240456843) and the [reviewed head](https://github.com/stanprokopenko/skell-e-router/actions/runs/51241775409) passed. I checked the head SHA in all seven job logs. All six version pairs ran both model lists. In each of the 12 runs, the new counter matched pytest's 2,098 passes. Pytest skipped three Windows tests per run.
