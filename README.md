# MLEvolve Harness

Run an ML research campaign across Claude Code, Codex, and the terminal.
The campaign planner reviews the baseline and results, selects hypotheses,
and starts independent experiments as capacity becomes available. MLEvolve
explores candidates for each hypothesis. A separate model writes the code,
with routes and fallback models selected by implementation difficulty.

The SQLite coordinator persists decisions and metrics across client sessions.
Campaigns can run local commands, sandboxed MLEvolve searches, and registered
Slurm jobs. The same MCP tools expose progress, results, pause, resume and
steering to both clients.

## Install and try the demo

Use Linux with Python 3.11 or 3.12. MLEvolve candidate execution also requires
bubblewrap and user namespaces. The scheduling demo uses only local CPU
commands and works without a model login or an upstream checkout.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/campaign.py start demo first-demo "Compare the alternatives"
.venv/bin/python scripts/campaign.py status first-demo
```

The demo schedules two experiments and uses the first result to start a
dependent third experiment while the slow experiment is still running.
The best verified demo score is 0.71.

## Use Claude Code or Codex

Register the same local MCP server in each client. Run these commands from
the checkout directory.

```sh
claude mcp add --scope user --transport stdio mlevolve-campaign -- "$PWD/.venv/bin/python" "$PWD/scripts/campaign.py" mcp
codex mcp add mlevolve-campaign -- "$PWD/.venv/bin/python" "$PWD/scripts/campaign.py" mcp
```

The repository includes a skill for each client. With Claude Code open in
this checkout, try `/mlevolve-campaign Show me the results of first-demo`.
With Codex, try `$mlevolve-campaign` with the same request. Each client can
also call the MCP tools without the skill.

Use the same coordinator host and state path in both clients. The default
SQLite database is under `/var/tmp/mlevolve-campaign-<uid>`, and attempt
artifacts default to `outputs/campaign-jobs`. Use `--state`, `--artifacts`
and `--registry` before the subcommand to choose different paths.
For remote Slurm workers, keep the database local to the coordinator and
put artifacts on a filesystem visible to the workers. The detached service
continues after the clients close. After a host restart, use `resume` or
run `serve` through a process supervisor with the same paths.

## Try a search with the real engine

The bridge is tested against the pinned upstream revision below. The mock
provider reproduces candidate generation without consuming model quota.

```sh
mkdir -p .deps
git clone https://github.com/InternScience/MLEvolve.git .deps/MLEvolve
git -C .deps/MLEvolve checkout --detach f4a37b96c948bfed6564e62f3229e0b38e908d33
.venv/bin/python scripts/make_example_bundle.py outputs/example
.venv/bin/python scripts/run_bundle.py --config infra/mlevolve_example.yaml \
  --bundle outputs/example --run-id example --runs-root outputs/searches --steps 3
```

Set `MLEVOLVE_UPSTREAM` if the pinned engine is installed elsewhere.
Generated programs receive the bundle's `search/` directory as read-only input
and run inside bubblewrap. A separate evaluator process reads prediction
artifacts and calculates the metric without exposing evaluator labels to
candidate programs.

With a Claude Code sign-in, you can also start the registered
`synthetic-search` campaign after generating the bundle. This mode uses real
model quota. Ask either client to improve the synthetic ensemble.

## Register a project

The registry at `infra/campaign_projects.json` defines the baseline, metric,
metric direction, total experiment budget and parallel capacity for each
project. Copy it to `infra/campaign.local.json` and use `--registry` to keep
project-specific paths and policies local. File paths in registry entries
are relative to that registry.

- An experiment with `kind: mlevolve` declares a search profile, bundle,
  maximum steps, timeout, and optional parallel node count. The bundle
  contains `manifest.json` and `search/description.md`, plus search input
  files. The profile configures a trusted evaluator that accepts
  `--eval-dir`, `--submission`, and `--out`. Its JSON result includes
  `ok`, `metric`, `maximize`, and `errors`. The synthetic example
  includes a reference implementation.
- A `command` or `slurm` experiment uses a registered argument array,
  working directory, and timeout. The command writes a JSON object with
  `metric` and optional `diagnostics` to the path substituted for the
  exact argument `{result}`. It can also use `{artifacts}`, `{seed}`
  and `{python}`. Slurm experiments additionally declare resource flags.
- An experiment can declare prerequisite IDs in `requires`. Use
  `{dep.<id>}` as a command argument to read the prerequisite's artifacts.
  Slurm recovery finds existing attempts by their stable job names before
  allowing further work.

A project assigns separate executors for `strategy`, `planner`, and
`reviewer`, plus ordered implementation routes for `simple`,
`intermediate`, and `complex` tasks. Set `pool` and `concurrency` to
share capacity across executors using the same subscription. Choose a
registered model at campaign start, or steer an active campaign to
change routing for future work.

The Claude backend uses a locally authenticated Claude Code CLI. The
Codex backend uses a locally authenticated native Linux Codex binary
in bubblewrap. For a wrapper installation, set `MLEVOLVE_CODEX_BINARY`
to the actual binary. The adapter uses file-based Codex sign-in
(`auth.json`), isolated from the project and staged in a private working
directory for each call. A local OpenAI-compatible service such as a Qwen
server can be registered with backend `openai-local` and a loopback
endpoint such as `http://127.0.0.1:8000/v1`.

## Verification

```sh
.venv/bin/python -m unittest discover -s tests/infra -v
```

Tests cover client handoff over MCP, out-of-order experiment completion,
reconciliation after an unconfirmed Slurm submission, and delegated
MLEvolve candidate generation with a simulated provider. See [NOTICE](NOTICE)
for the upstream engine revision and license.
