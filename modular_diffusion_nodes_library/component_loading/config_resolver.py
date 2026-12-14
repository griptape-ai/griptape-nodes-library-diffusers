"""Locate a config file for a diffusers component.

Config policy for single-file weights
=====================================

One policy for loading any single-file model. A single file holds weights but no config, so the config
comes from somewhere else. There are two primary sources, with other models offered by the selected pipeline
available as a final fallback:

- **The file's sniffed variant** (``infer_diffusers_model_type``). It tells variants apart only when
  their architecture differs: Flux dev / schnell / fill, Wan 1.3B / 14B, SD3.5 medium / large.
  Otherwise it returns a fixed family label: every LTX-2.x file is ``ltx2-dev``, every Z-Image file is
  ``z-image-turbo``, a transformer-only LTX-Video file is ``ltx-video`` (0.9.0), and a VAE-only file
  or an unknown model is ``v1`` (SD 1.5).
- **The Build Pipeline's model.** It is right whenever the file is the same variant: a GGUF or fp8
  copy, a fine-tune or merge, or a release newer than diffusers knows.

The policy:

1. **A user-set Config wins.** A local path, or an HF repo that is already downloaded. Nothing else is
   tried, and if it cannot be found that is an error.
2. **Candidates**, in order: the Build Pipeline's model, then the default repo
   (``DIFFUSERS_DEFAULT_PIPELINE_PATHS``) of the file's variant, then other repos offered by the selected
   pipeline type. Only configs already downloaded count, and the variant is always one the pipeline registers,
   never ``v1`` or another pipeline's.
3. **Pick one config.** Take the first candidate whose weight names and shapes match the file exactly.
   If none does, prefer the first candidate that can supply all model weights; otherwise use the first
   candidate. Warn when the pick is not the Build Pipeline's model.
4. **Always try to run with that config.** If it leaves part of the file unused, load anyway and warn
   that the output may be poor or unpredictable. If it cannot load the file at all, fail.
5. **Say what happened and what to do.** Every warning and error names the file and the config
   involved, says what it means for the output, and gives one concrete action, in the editor's terms
   (Build Pipeline, Load Component, Config). The templates are in ``config_guidance``.

``resolve_config_path`` implements steps 1 to 3. Step 4 is in ``ModelComponentArtifact._materialize_single_file``.

The subfolder is derived from ``pipeline_slot`` / ``artifact_component`` candidates,
so this function works for any component regardless of ``SINGLE_FILE_LOADABLE_CLASSES`` registration.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from modular_diffusion_nodes_library.component_loading.component_slots import component_config_filename
from modular_diffusion_nodes_library.component_loading.config_guidance import missing_config_message

if TYPE_CHECKING:
    from collections.abc import Callable

logger = logging.getLogger("modular_diffusers_nodes_library")

HF_REPO_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9._-]+$")


def _subfolder_candidates(pipeline_slot: str, artifact_component: str) -> list[str]:
    """Return subfolder candidates to probe, in preference order.

    1. ``pipeline_slot`` (e.g. ``"vae"``, ``"text_encoder_2"``)
    2. ``artifact_component`` when it differs (e.g. ``"text_encoder"``)
    3. ``""`` — config.json at the repo root.
    """
    candidates = [pipeline_slot]
    if artifact_component != pipeline_slot:
        candidates.append(artifact_component)
    candidates.append("")
    return candidates


def resolve_hf_repo_config_subfolder(
    repo_id: str,
    pipeline_slot: str,
    artifact_component: str,
    revision: str | None = None,
    *,
    config_filename: str = "config.json",
) -> str | None:
    """Return the subfolder within ``repo_id`` whose ``config_filename`` is in the
    warm HuggingFace cache, or ``None`` if no candidate is cached.

    Returns ``""`` when the file is at the repo root.
    Candidates are tried in the order produced by ``_subfolder_candidates``.
    """
    from huggingface_hub import try_to_load_from_cache

    for subfolder in _subfolder_candidates(pipeline_slot, artifact_component):
        filename = config_filename if not subfolder else f"{subfolder}/{config_filename}"
        if isinstance(try_to_load_from_cache(repo_id, filename=filename, revision=revision), str):
            return subfolder
    return None


def is_hf_config_cached(
    repo_id: str,
    subfolder: str,
    config_filename: str,
    revision: str | None = None,
) -> bool:
    """Return True when ``config_filename`` is present in the warm HF cache at ``subfolder``."""
    from huggingface_hub import try_to_load_from_cache

    filename = f"{subfolder}/{config_filename}" if subfolder else config_filename
    return isinstance(try_to_load_from_cache(repo_id, filename=filename, revision=revision), str)


def try_load_json_dict(path: Path) -> dict[str, Any] | None:
    """Load and return a JSON file as a dict, or ``None`` on any failure."""
    if not path.is_file():
        return None
    try:
        with path.open() as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError):
        return None
    if isinstance(data, dict):
        return data
    return None


def loadable_class_name(component_cls: type) -> str | None:
    """Return the ``SINGLE_FILE_LOADABLE_CLASSES`` key that ``component_cls``
    is a subclass of, or ``None`` if none matches. A subclass of a registered
    loadable (e.g. a project-local subclass of ``FluxTransformer2DModel``)
    resolves to its registered ancestor.
    """
    import diffusers  # type: ignore[reportMissingImports]
    from diffusers.loaders.single_file_model import SINGLE_FILE_LOADABLE_CLASSES  # type: ignore[reportMissingImports]

    for name in SINGLE_FILE_LOADABLE_CLASSES:
        loadable_cls = getattr(diffusers, name, None)
        if loadable_cls is not None and issubclass(component_cls, loadable_cls):
            return name
    return None


class ConfigLoadError(ValueError):
    """A single file failed to load for a reason the user can fix. The message already says why and how."""


@dataclass(frozen=True)
class KeyFit:
    """How a single file's weights line up with the model one config describes."""

    #: Model parameters the file does not fill, or fills with a weight of another shape. The load fails.
    missing: int
    #: File weights for no part of the model. The load drops them and succeeds.
    unused: int

    @property
    def is_exact(self) -> bool:
        return self.missing == 0 and self.unused == 0


@dataclass(frozen=True)
class ResolvedConfig:
    """A config found for a single file, and where it came from."""

    path: Path
    source: str
    repo_id: str | None = None
    fit: KeyFit | None = None


def _cached_config_dir(repo_id: str, pipeline_slot: str, artifact_component: str, revision: str | None) -> Path | None:
    """Return the folder holding this component's downloaded config in ``repo_id``, if any."""
    from huggingface_hub import try_to_load_from_cache

    config_name = component_config_filename(pipeline_slot)
    subfolder = resolve_hf_repo_config_subfolder(
        repo_id, pipeline_slot, artifact_component, revision=revision, config_filename=config_name
    )
    if subfolder is None:
        return None

    filename = config_name
    if subfolder:
        filename = f"{subfolder}/{config_name}"
    cached = try_to_load_from_cache(repo_id, filename=filename, revision=revision)
    if not isinstance(cached, str):
        return None
    return Path(cached).parent


def read_cached_config(
    repo_id: str, pipeline_slot: str, artifact_component: str, revision: str | None
) -> dict[str, Any] | None:
    """Return the config dict a repo's warm cache holds for this component, or ``None``. Never downloads.

    The one reader of a repo's cached config. Every caller that needs a single file's base config goes through it,
    so they all look in the same places in the same order.
    """
    cached_dir = _cached_config_dir(repo_id, pipeline_slot, artifact_component, revision)
    if cached_dir is None:
        return None
    return try_load_json_dict(cached_dir / component_config_filename(pipeline_slot))


def resolve_config_path(
    model_type: str | None,
    config_source: str | None,
    *,
    pipeline_slot: str = "",
    artifact_component: str = "",
    base_repo_id: str | None = None,
    base_revision: str | None = None,
    config_repos: tuple[str, ...] = (),
    key_fit: Callable[[Path], KeyFit | None] | None = None,
) -> ResolvedConfig:
    """Return a config suitable for ``from_single_file(config=...)``, with where it came from.

    Parameters
    ----------
    model_type:
        The ``model_type`` of the file's variant, one the pipeline registers, or ``None`` if it registers none.
    config_source:
        A local path to a JSON file or directory, an HF repo_id, or ``None``
        to search the base repo, the canonical repo, and other repos offered by the selected pipeline.
    pipeline_slot:
        The slot name in the target pipeline (e.g. ``"vae"``, ``"text_encoder_2"``).
        Used as the first subfolder candidate when probing HF repos.
    artifact_component:
        The component name the artifact declared itself as (e.g. ``"text_encoder"``
        when ``pipeline_slot`` is ``"text_encoder_2"``). Used as a secondary
        subfolder candidate.
    base_repo_id, base_revision:
        The repo the pipeline is built from. Tried before the canonical repo, because it is the model the
        user picked and the canonical repo may be a different release of the family.
    config_repos:
        Other model repos offered by the selected pipeline type. Tried after the base and canonical repos.
    key_fit:
        How the file's weights fit a config. Each candidate is checked at most once. The first exact fit is returned;
        if none exists, the first config with no missing model weights is returned. If neither can be identified, the
        first downloaded config is used.
    """
    if config_source is not None:
        configs = [_resolve_user_config(config_source, pipeline_slot, artifact_component)]
    else:
        configs = _downloaded_configs(
            model_type, pipeline_slot, artifact_component, base_repo_id, base_revision, config_repos
        )
    if key_fit is None:
        return configs[0]

    # Stop at the first exact fit, so later candidates are never checked.
    checked_configs: list[ResolvedConfig] = []
    for config in configs:
        checked_config = replace(config, fit=key_fit(config.path))
        if checked_config.fit is not None and checked_config.fit.is_exact:
            return checked_config
        checked_configs.append(checked_config)

    for checked_config in checked_configs:
        if checked_config.fit is not None and checked_config.fit.missing == 0:
            return checked_config
    return checked_configs[0]


def _resolve_user_config(config_source: str, pipeline_slot: str, artifact_component: str) -> ResolvedConfig:
    """Return the config the user set. An explicit value must resolve."""
    config_path = Path(config_source)
    if config_path.exists():
        if config_path.is_file() or (config_path / "config.json").is_file():
            logger.info("Resolved config: source=USER_PATH path=%s", config_path)
            return ResolvedConfig(path=config_path, source="the 'Config' you set")
        msg = (
            f"Attempted to resolve config path. "
            f"Failed with config_source='{config_source}' because it is a directory "
            f"that does not contain a 'config.json'."
        )
        raise ConfigLoadError(msg)

    if HF_REPO_ID_PATTERN.match(config_source):
        cached_dir = _cached_config_dir(config_source, pipeline_slot, artifact_component, revision=None)
        if cached_dir is not None:
            logger.info("Resolved config: source=USER_REPO repo=%s path=%s", config_source, cached_dir)
            return ResolvedConfig(
                path=cached_dir, source=f"the 'Config' you set ('{config_source}')", repo_id=config_source
            )
        msg = (
            f"Attempted to resolve config path. "
            f"Failed with config_source='{config_source}' because no config for '{pipeline_slot}' "
            f"is in the local HuggingFace cache for that repo."
        )
        raise ConfigLoadError(msg)

    msg = (
        f"Attempted to resolve config path. "
        f"Failed with config_source='{config_source}' because it is neither an existing "
        f"local path nor a valid HuggingFace repo id."
    )
    raise ConfigLoadError(msg)


def default_repo_for_model_type(model_type: str | None) -> str | None:
    """Return the repo diffusers uses for ``model_type`` when it has to guess a config, if it has one."""
    from diffusers.loaders.single_file_utils import (
        DIFFUSERS_DEFAULT_PIPELINE_PATHS,  # type: ignore[reportMissingImports]
    )

    entry = DIFFUSERS_DEFAULT_PIPELINE_PATHS.get(model_type or "")
    if entry is None:
        return None
    return entry["pretrained_model_name_or_path"]


def _downloaded_configs(
    model_type: str | None,
    pipeline_slot: str,
    artifact_component: str,
    base_repo_id: str | None,
    base_revision: str | None,
    config_repos: tuple[str, ...],
) -> list[ResolvedConfig]:
    """Return downloaded configs in preference order. Raises if there are none."""
    candidate_repos: list[tuple[str, str | None, str]] = []
    if base_repo_id is not None and HF_REPO_ID_PATTERN.match(base_repo_id):
        candidate_repos.append((base_repo_id, base_revision, f"the Build Pipeline's model '{base_repo_id}'"))
    default_repo_id = default_repo_for_model_type(model_type)
    if default_repo_id is not None and default_repo_id != base_repo_id:
        candidate_repos.append((default_repo_id, None, f"the default repo '{default_repo_id}' for '{model_type}'"))

    candidate_repo_ids = {repo_id for repo_id, _, _ in candidate_repos}
    for repo_id in config_repos:
        if not HF_REPO_ID_PATTERN.match(repo_id) or repo_id in candidate_repo_ids:
            continue
        candidate_repos.append((repo_id, None, f"a model offered by the Build Pipeline ('{repo_id}')"))
        candidate_repo_ids.add(repo_id)

    configs: list[ResolvedConfig] = []
    for repo_id, revision, source in candidate_repos:
        cached_dir = _cached_config_dir(repo_id, pipeline_slot, artifact_component, revision)
        if cached_dir is not None:
            logger.info("Config candidate: repo=%s path=%s", repo_id, cached_dir)
            configs.append(ResolvedConfig(path=cached_dir, source=source, repo_id=repo_id))

    if not configs:
        tried_repos = [repo for repo, _, _ in candidate_repos]
        msg = missing_config_message(pipeline_slot=pipeline_slot, tried_repos=tried_repos)
        raise ConfigLoadError(msg)
    return configs
