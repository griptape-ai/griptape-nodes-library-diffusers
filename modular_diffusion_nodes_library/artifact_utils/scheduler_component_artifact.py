from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, override

from modular_diffusion_nodes_library.artifact_utils.component_artifact import (
    ComponentArtifact,
    ComponentSourceType,
    HFRepoRef,
    MaterializeContext,
)
from modular_diffusion_nodes_library.artifact_utils.recipe_codec import (
    optional_dict,
    optional_string,
    recipe_safe,
    require_string,
    resolve_recipe_value,
)
from modular_diffusion_nodes_library.component_loading.component_slots import SCHEDULER_CONFIG_FILENAME


@dataclass(frozen=True)
class SchedulerComponentArtifact(ComponentArtifact):
    """Descriptor for a scheduler component (config-only, no weights).

    The scheduler class is chosen explicitly; its configuration is loaded from a
    local ``scheduler_config.json`` (a file or its containing folder) or from a
    HuggingFace repo's ``scheduler`` subfolder, then applied via
    ``ChosenClass.from_config(...)``. The config's recorded ``_class_name`` does
    not dictate the instantiated class — the chosen class always wins.
    """

    scheduler_class: str = ""
    config_source: str | None = None  # LOCAL_DIR: path to scheduler_config.json or its folder
    repo_ref: HFRepoRef | None = None  # HF_REPO
    text_config: dict[str, Any] | None = None  # RAW_CONFIG: inline dict supplied directly

    def to_recipe_dict(self) -> dict[str, Any]:
        recipe = {
            **self._base_recipe_dict(),
            "scheduler_class": self.scheduler_class,
        }
        config_source = self._config_source_for_recipe()
        if config_source is not None:
            recipe["config_source"] = recipe_safe(config_source)
        if self.repo_ref is not None:
            recipe["repo_ref"] = self.repo_ref.to_recipe_dict()
        if self.text_config is not None:
            recipe["text_config"] = recipe_safe(self.text_config)
        return recipe

    def _config_source_for_recipe(self) -> str | None:
        if self.config_source is None:
            return None
        config_path = Path(self.config_source)
        if not config_path.is_dir():
            return self.config_source
        config_file = config_path / SCHEDULER_CONFIG_FILENAME
        return str(config_file) if config_file.is_file() else self.config_source

    @override
    def _identity_payload(self) -> dict[str, Any]:
        return {
            **super()._identity_payload(),
            "scheduler_class": self.scheduler_class,
            "config_source": self._config_source_for_recipe(),
            "repo_ref": self.repo_ref.to_recipe_dict() if self.repo_ref else None,
            "text_config": self.text_config,
        }

    @classmethod
    def _from_recipe_dict(cls, data: dict[str, Any]) -> SchedulerComponentArtifact:
        return cls(
            **cls._common_kwargs(data),
            scheduler_class=require_string(data.get("scheduler_class"), "Scheduler component class"),
            config_source=optional_string(resolve_recipe_value(data.get("config_source")), "Scheduler config source"),
            repo_ref=HFRepoRef.from_recipe_dict(data.get("repo_ref")),
            text_config=optional_dict(resolve_recipe_value(data.get("text_config")), "Scheduler text config"),
        )

    @override
    def materialize(
        self,
        *,
        pipeline_cls: type,
        slot: str | None = None,
        context: MaterializeContext | None = None,  # noqa: ARG002
    ) -> Any:
        scheduler_cls = self._resolve_scheduler_class()
        config = self._load_config_dict()
        return scheduler_cls.from_config(config)

    def read_config(self) -> dict[str, Any]:
        """Load the scheduler config dict from the source. Raises if it cannot be read.

        Reads the config without resolving the scheduler class, so the orchestrator can call this
        without diffusers. Raises ``FileNotFoundError`` / ``OSError`` when the source has no
        ``scheduler_config.json`` and ``json.JSONDecodeError`` if it is malformed.
        """
        return self._load_config_dict()

    def read_config_class_name(self) -> str | None:
        """Return the ``_class_name`` recorded in the source config, or ``None``.

        Best-effort and side-effect-free — used by the loader node to compare the
        config's family against the chosen scheduler class. Never raises.
        """
        try:
            config = self.read_config()
        except (ValueError, FileNotFoundError, OSError, json.JSONDecodeError):
            return None
        name = config.get("_class_name")
        return name if isinstance(name, str) else None

    def _resolve_scheduler_class(self) -> type:
        import diffusers  # type: ignore[reportMissingImports]

        scheduler_cls = getattr(diffusers, self.scheduler_class, None)
        if not (isinstance(scheduler_cls, type) and issubclass(scheduler_cls, diffusers.SchedulerMixin)):  # type: ignore[reportPrivateImportUsage]
            msg = f"Failed to resolve scheduler class '{self.scheduler_class}' as a diffusers scheduler class."
            raise ValueError(msg)
        return scheduler_cls

    def _load_config_dict(self) -> dict[str, Any]:
        if self.source_type == ComponentSourceType.LOCAL_DIR:
            return self._load_local_config()
        if self.source_type == ComponentSourceType.HF_REPO:
            return self._load_hf_config()
        if self.source_type == ComponentSourceType.RAW_CONFIG:
            return self._load_text_config()
        msg = f"Unsupported scheduler source type '{self.source_type}' for config loading."
        raise NotImplementedError(msg)

    def _load_text_config(self) -> dict[str, Any]:
        return self.text_config or {}

    def _load_local_config(self) -> dict[str, Any]:
        if not self.config_source:
            msg = "Local scheduler config loading requires config_source."
            raise ValueError(msg)

        path = Path(self.config_source)
        if path.is_file():
            config_file = path
        elif path.is_dir():
            config_file = path / SCHEDULER_CONFIG_FILENAME
        else:
            msg = f"Scheduler config source '{self.config_source}' is not an existing file or directory."
            raise FileNotFoundError(msg)

        if not config_file.is_file():
            msg = f"No '{SCHEDULER_CONFIG_FILENAME}' found at scheduler config source '{self.config_source}'."
            raise FileNotFoundError(msg)

        with config_file.open(encoding="utf-8") as f:
            return json.load(f)

    def _load_hf_config(self) -> dict[str, Any]:
        # Reads the cached `scheduler_config.json` directly rather than through the scheduler class's
        # `load_config`: every diffusers scheduler names that same file, and going through the class
        # would require diffusers on the orchestrator.
        from huggingface_hub import try_to_load_from_cache

        if self.repo_ref is None:
            msg = (
                "HuggingFace scheduler config loading requires repo_ref, but none was provided "
                f"for scheduler_class='{self.scheduler_class}'."
            )
            raise ValueError(msg)

        subfolder = self.repo_ref.subfolder or "scheduler"
        cached_path = try_to_load_from_cache(
            self.repo_ref.repo_id,
            filename=f"{subfolder}/scheduler_config.json",
            revision=self.repo_ref.revision,
        )
        if not isinstance(cached_path, str):
            msg = (
                f"No 'scheduler_config.json' in the HuggingFace cache for repo "
                f"'{self.repo_ref.repo_id}' at subfolder '{subfolder}'."
            )
            raise FileNotFoundError(msg)

        with Path(cached_path).open(encoding="utf-8") as f:
            return json.load(f)
