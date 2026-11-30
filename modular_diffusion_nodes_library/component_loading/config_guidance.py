"""Explains the config file a single-file component needs, in plain language."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import quote

from modular_diffusion_nodes_library.component_loading.component_slots import (
    component_config_filename,
    slot_component_kind,
)

if TYPE_CHECKING:
    from modular_diffusion_nodes_library.component_loading.config_resolver import ResolvedConfig

#: Warnings meant for the user, not only the log. Build Pipeline copies what it records during a build into its logs.
config_notice_logger = logging.getLogger("modular_diffusers_nodes_library.config_notices")


#: Kinds with no config file for the user to choose: a tokenizer cannot load from a single file, a scheduler is only a
#: config, and a GGUF text encoder carries its own (transformers builds the config from the file).
_KINDS_WITHOUT_BADGE = frozenset({"tokenizer", "scheduler", "text_encoder"})


def component_config_badge_message(slot: str, base_repo_id: str | None, base_revision: str | None = None) -> str | None:
    """Explain which config file a single-file component needs to load.

    Returns None for a slot that gets no badge.
    """
    kind = slot_component_kind(slot)
    if kind in _KINDS_WITHOUT_BADGE:
        return None

    config_name = component_config_filename(slot)
    what_it_is = (
        "**What is a config file?**\n"
        f"A small file, `{config_name}`, that tells the node how to read your single file. "
        "It must come from the same model as your file. It is not the model itself.\n\n"
    )
    gated_note = "If the model is gated, log in to Hugging Face and accept its license on the model page first.\n\n"
    leave_empty = "Leave **Config (Optional)** empty only if you have downloaded the full model before."

    if base_repo_id is None:
        return f"{what_it_is}**How to get one?**\n{_config_download_steps(slot)}\n\n{gated_note}{leave_empty}"

    revision = quote(base_revision or "main", safe="")
    config_path = quote(f"{slot}/{config_name}", safe="/")
    config_url = f"https://huggingface.co/{quote(base_repo_id, safe='/')}/blob/{revision}/{config_path}"
    return (
        f"{what_it_is}"
        "**How to get it?**\n"
        f"Open [`{config_name}`]({config_url}) in **{base_repo_id}**. This link opens "
        "the file page; it does not download the model.\n"
        "On that page, click **Download** to save only the config file. Then, in **Load Component**, choose the "
        "downloaded file under **Config**.\n\n"
        f"{gated_note}"
        "If the link says the file was not found, open the model's **Files and versions** tab and look for "
        f"`{config_name}` in the matching folder.\n"
        "If your file came from another model, open that model's matching config page instead.\n\n"
        f"{leave_empty}"
    )


def _config_download_steps(slot: str) -> str:
    config_name = component_config_filename(slot)
    return (
        f"1. Open the model page you got your single file from, click **Files and versions**, and open "
        f"`{config_name}` in the `{slot}` folder.\n"
        "2. Click **Download** to save only the config file, then in **Load Component** choose it under "
        "**Config (Optional)**."
    )


def short_path(path: str | Path) -> str:
    """Label a path by its folder and name (``ltx23/model.gguf``). The full path goes in the log."""
    parts = Path(path).parts
    return "/".join(parts[-2:])


def config_setting_hint(*, slot: str, example_repos: list[str]) -> str:
    """How to point a single file at its model's config, as a clause starting "set"."""
    repos = ", ".join(f"'{repo}'" for repo in example_repos) or "'owner/model'"
    config_name = component_config_filename(slot)
    return (
        f"set 'Config' on the Load Component node to the repo id of a downloaded model the file was made from, "
        f"using the same version as the file (e.g. {repos}; its '{slot}/{config_name}' is then used). "
        f"Or download just that {config_name} from the repo's Files tab on huggingface.co and set 'Config' "
        f"to the path you saved it at."
    )


def missing_config_message(*, pipeline_slot: str, tried_repos: list[str]) -> str:
    """Tell the user that a single file has no config, and how to supply one."""
    if tried_repos:
        searched = f"Checked locally downloaded models: {', '.join(tried_repos)}; none had a matching config."
    else:
        searched = "No matching config was available locally."
    return (
        f"No config file was found for the {pipeline_slot}. A single file like a .gguf only holds the model's "
        f"weights, so it needs the config of the model it was made from. {searched}\n\n"
        "**How to get one?**\n"
        f"{_config_download_steps(pipeline_slot)}"
    )


def config_mismatch_message(
    *,
    component: str,
    file_path: str,
    slot: str,
    config: ResolvedConfig,
    suggested_repos: list[str],
    key_comparison: str | None,
) -> str:
    """Tell the user that a single file did not load with the config it was given, and what to do.

    ``key_comparison`` is a one-sentence count of the model parameters the file did not fill, when that could be told.
    """
    hint = config_setting_hint(slot=slot, example_repos=suggested_repos)
    config_label = config.source
    if config.repo_id is None:
        config_label = f"{config.source} ({short_path(config.path)})"
    message = (
        f"Could not load the {component} from '{short_path(file_path)}'.\n"
        f"**Why:** the file does not fit the config used, which came from {config_label}. "
        f"They are probably from different versions of the model. "
        f"To fix it, {hint}"
    )
    if key_comparison is not None:
        message += f" \n{key_comparison}"
    return message


def config_switched_notice(*, component: str, file_path: str, base_repo_id: str, used: ResolvedConfig) -> str:
    """Tell the user that a single file loaded with another config than the Build Pipeline model's, and why."""
    used_label = used.repo_id or short_path(used.path)
    return (
        f"Loaded the {component} from '{short_path(file_path)}' with the config from '{used_label}' instead of the "
        f"Build Pipeline's model '{base_repo_id}', whose config does not match the file or is not downloaded. "
        f"To keep this choice without this warning, set 'Config' on the Load Component node to '{used_label}'."
    )


def unused_weights_notice(
    *, component: str, file_path: str, slot: str, config: ResolvedConfig, unused_count: int, suggested_repos: list[str]
) -> str:
    """Tell the user that part of a single file was left out of the model it loaded into, and what to do."""
    hint = config_setting_hint(slot=slot, example_repos=suggested_repos)
    return (
        f"Part of the {component} file '{short_path(file_path)}' was not used ({unused_count} weights), because the "
        f"file does not fully match the config from {config.source}. The output may be poor or unpredictable. "
        f"To fix it, {hint}"
    )


def unreadable_file_message(*, component: str, file_path: str) -> str:
    """Tell the user that a single file could not be read at all, and what to do."""
    return (
        f"Could not read the {component} file '{short_path(file_path)}'. It may be incomplete or damaged. "
        f"Download it again or pick a different file, then run again."
    )


def unsupported_file_format_message(*, component: str, file_path: str, reason: str) -> str:
    """Tell the user that the loader rejected a single file's format or quantization."""
    return (
        f"Could not load the {component} file '{short_path(file_path)}' because its contents are invalid for this "
        f"loader or use an unsupported format or quantization. Loader details: {reason}"
    )


def missing_package_message(*, component: str, file_path: str) -> str:
    """Tell the user that loading a single file needs a package this library's environment lacks."""
    return (
        f"Could not load the {component} from '{short_path(file_path)}' because a package needed to read this "
        f"kind of file is missing or out of date. Update this library in Griptape Nodes, restart the engine, "
        f"and run again."
    )
