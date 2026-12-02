# Contributing to the Griptape Nodes Diffusion Library

We welcome contributions to the Diffusion Library! This library provides composable, latent-level diffusion nodes for [Griptape Nodes](https://github.com/griptape-ai/griptape-nodes), built on Hugging Face 🧨 Diffusers.

## Development Setup

This is a standalone repository — all development happens here.

1. **Clone the repository:**

    ```shell
    git clone https://github.com/griptape-ai/griptape-nodes-library-diffusers.git
    cd griptape-nodes-library-diffusers
    ```

1. **Install `uv`:** Follow the official instructions at [Astral's uv installation guide](https://docs.astral.sh/uv/getting-started/installation/).

1. **Install dependencies:**

    ```shell
    uv sync --all-groups --all-extras
    ```

    This creates a `.venv/` and installs runtime and dev dependencies as defined in `pyproject.toml`.

## Project Layout

Top-level layout of this repository:

- `modular_diffusion_nodes_library/` — the main node package, organized into submodules:
    - `nodes/` — node implementations (Pipeline, Create, Processing, Transform, Conditioning, Encode/Decode, IO, etc.)
    - `latent_pipeline_drivers/` — per-model latent pipeline drivers (Flux, Flux Fill, LTX, LTX2, Qwen, Z-Image, etc.)
    - `artifact_utils/` — shared artifact types (`LatentArtifact`, `InpaintMaskArtifact`, …)
    - `pipeline_persistence/` — saving and loading pipelines (Config Only recipes and Full Pipeline baked folders)
    - `parameters/` — reusable parameter components used by nodes
    - `standard_parameters/` — Pipeline builder parameters
    - `runtime_parameters/` — runtime-resolved parameter helpers for each provider
    - `mixins/` — shared node mixins
    - `utils/` — general utilities (pipeline, torch, memory helpers)
    - `misc/` — miscellaneous helpers
- `workflows/` — workflow templates shipped with the library (plus `assets/`)
- `docs/` — documentation shown in the editor's Docs panel (`index.md`, `nodes/`, `workflows/`, `tools/`, `assets/`)
- `dev/docs/` — contributor documentation
- `tests/` — unit and workflow tests
- `griptape-nodes-library.json` — library manifest (node registry, settings, dependencies, workflows)
- `pyproject.toml` / `pytest.ini` — project and test configuration

## Contributing Code

1. **Make your changes** — follow the existing code structure and style.

1. **Run tests:**

    ```shell
    make test
    ```

    Or run a specific test suite:

    ```shell
    make test/unit
    make test/workflows
    ```

### Workflow Test Commands (Nox)

Each workflow template is parametrized against every configuration declared in
`tests/workflows/workflow_configs.py`, producing one test per workflow × config (e.g.
`Text2Image-z-image`, `Text2Image-flux1-schnell`). Run these commands from the repository root:

```shell
# All workflow tests (every workflow × every config)
uv run --group dev nox -s workflow_tests
uv run --group dev nox -s workflow_tests_strict
uv run --group dev nox -s workflow_tests -- --no-cleanup

# A single workflow, all its configs
uv run --group dev nox -s workflow_tests -- -k Text2Image

# A single specific config (use the generated id)
uv run --group dev nox -s workflow_tests -- -k "Text2Image-flux1-schnell"

# One workflow template by file name or path (all its configs)
uv run --group dev nox -s workflow_single -- Text2Image.py
uv run --group dev nox -s workflow_single -- workflows/templates/Text2Image.py

# See exactly what would run vs. deselect, without executing
uv run --group dev nox -s workflow_collect
uv run --group dev nox -s workflow_collect -- -k Text2Image
uv run --group dev nox -s workflow_collect_config
```

Notes:

- `workflow_collect` runs pytest in collect-only mode and still applies preflight deselection.
- `workflow_collect_config` shows the selected workflow/config tree instead of missing-dependency details.
- `workflow_tests` runs the full workflow test set with automatic per-run folder cleanup.
- `workflow_tests_strict` fails fast when any required model repo is not present in local cache.
- Add `-- --no-cleanup` to preserve per-run folders for debugging.
- `workflow_single` runs only one parametrized workflow test, selected by template filename or path.

Finding generated images/videos:

- Each workflow test runs in its own per-test folder under a fresh OS temp directory (or the path passed via `-- --workflow-runs-dir <path>`), named `<timestamp>_<WorkflowName>`.
- Generated media is written to `outputs/images/` (or `outputs/videos/`) inside that per-test folder.
- Without `--no-cleanup`, the whole per-test folder (including its outputs) is deleted right after the test finishes — pass `-- --no-cleanup` to keep it around for inspection.

Strict vs default behavior:

- Default mode (`workflow_tests`) deselects workflows that miss required cached repos and runs the rest.
- Strict mode (`workflow_tests_strict`) aborts immediately with a missing-repos summary.

Passing extra pytest arguments:

- Use `--` after the Nox session name to forward flags to pytest.
- Example: `uv run --group dev nox -s workflow_tests -- -k Text2Image --maxfail=1`
- Example: `uv run --group dev nox -s workflow_tests_strict -- --collect-only`

#### Required sibling checkout

Workflow tests register exactly two libraries: this one and the standard library. The standard
library must be checked out next to this repository so that
`../griptape-nodes-library-standard/griptape_nodes_library.json` exists:

```shell
git clone https://github.com/griptape-ai/griptape-nodes-library-standard.git ../griptape-nodes-library-standard
```

If either manifest is missing, the workflow tests fail at setup with the missing path. The
engine's registered-libraries config is not consulted.

## Naming nodes

Node names start with a verb (`Load LoRA`, `Upsample Latent`), say "Latent" in the singular unless the node takes two or more (`Add Latents`), and stay short. Detail goes in the node's description and tags, not in brackets in the name. Rename a node by its display name only, never its class name, so saved workflows keep loading. The full rules are in [`.claude/rules/node-naming.md`](.claude/rules/node-naming.md).

A new node declares its own `lifecycle_stage` (`ALPHA`, or `LABS` for a preconfigured workflow) rather than inheriting the library's `STABLE`, and gets lowercase `tags` for search. See [`.claude/rules/new-node-metadata.md`](.claude/rules/new-node-metadata.md).

## Code quality

1. **Check code quality:**

    ```shell
    make check  # Check linting, formatting, and type errors
    make fix    # Auto-fix issues where possible
    ```

1. **Submit a pull request** against the `main` branch of this repository. Describe your changes clearly in the PR description.

## Changelog

[`CHANGELOG.md`](CHANGELOG.md) follows [Keep a Changelog 2.0.0](https://keepachangelog.com/en/2.0.0/), with one section per `library_version`.

A PR with a user-facing change does not edit `CHANGELOG.md`. It adds one file to [`changelog.d/`](changelog.d/README.md), named `<type>-<slug>.md` for one of `added`, `changed`, `deprecated`, `removed`, `fixed`, or `security`. The whole file is the bullet, with no heading above it. One entry per file keeps PRs from conflicting. `make changelog` prints the `[Unreleased]` section with every entry file folded in.

Write for the person updating the library: which node changed, what they will notice, and why. Link the GitHub issue on the entry's last line when there is one. Start breaking changes, anything that makes a saved workflow stop working or give a different result, with `**Breaking:**`. Refactors, tests, CI, and docs-only changes get no entry. The full style guide is in [CLAUDE.md](CLAUDE.md#changelog).

`make check/changelog`, part of `make check` and CI, validates the structure of `CHANGELOG.md` and of every entry file. It never requires a PR to add an entry. That call stays with people.

## Making a Release (Maintainers)

1. Bump the version in `pyproject.toml` and in the `metadata.library_version` field of `griptape-nodes-library.json`.

1. Fold the `changelog.d/` entries into a `CHANGELOG.md` section for the new version:

    ```shell
    uv run --no-project python scripts/changelog.py roll X.Y.Z --allow-empty
    ```

    `make version/patch`, `make version/minor`, `make version/major`, `make version/set v=X.Y.Z`, and the Version Bump workflows do this for you, set `library_version`, and commit both, but leave `pyproject.toml` as it was.

1. Commit and push:

    ```shell
    git add pyproject.toml griptape-nodes-library.json CHANGELOG.md changelog.d
    git commit -m "chore: bump griptape-nodes-library-diffusers to vX.Y.Z"
    git push origin main
    ```

1. Go to the [Actions](https://github.com/griptape-ai/griptape-nodes-library-diffusers/actions) tab on GitHub and run the **Publish Version** workflow manually to:

    - Create the version tag (e.g. `vX.Y.Z`)
    - Update the `stable` tag
    - Create a GitHub release with auto-generated notes

## Questions or Issues?

For questions, bugs, or feature requests, please [open an issue](https://github.com/griptape-ai/griptape-nodes-library-diffusers/issues) in this repository.

Thank you for contributing!
