from __future__ import annotations

import functools
import hashlib
import json
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, fields
from enum import StrEnum
from pathlib import Path
from typing import Any, override

from griptape_nodes.retained_mode.events.event_converter import converter

from modular_diffusion_nodes_library.component_loading.component_slots import component_config_filename
from modular_diffusion_nodes_library.component_loading.config_guidance import (
    config_mismatch_message,
    config_notice_logger,
    config_switched_notice,
    missing_package_message,
    unreadable_file_message,
    unsupported_file_format_message,
    unused_weights_notice,
)
from modular_diffusion_nodes_library.component_loading.config_resolver import (
    ConfigLoadError,
    KeyFit,
    default_repo_for_model_type,
    loadable_class_name,
    resolve_config_path,
    resolve_hf_repo_config_subfolder,
    try_load_json_dict,
)
from modular_diffusion_nodes_library.component_loading.gguf_bf16 import restore_bf16_gguf_tensors
from modular_diffusion_nodes_library.component_loading.load_time_quantization import load_time_quantization_kwargs
from modular_diffusion_nodes_library.component_loading.pipeline_type_registry import (
    get_component_class,
    get_loadable_component_class,
)
from modular_diffusion_nodes_library.misc.single_file_key_fixes import (
    adjust_single_file_config_model_type,
    single_file_converter_fixes,
)
from modular_diffusion_nodes_library.pipeline_persistence.recipe_codec import (
    COMPONENT_DESERIALIZERS,
    optional_string,
    recipe_safe,
    require,
    resolve_recipe_value,
)

logger = logging.getLogger("modular_diffusers_nodes_library")


#: Names the concrete subclass in the wire form. Present in the wire form only.
_COMPONENT_TAG = "__component_artifact__"

#: Every subclass by name, so `structure_component_artifact` can rebuild the one a wire form names.
#: Populated by `__init_subclass__`, so a subclass in a sibling module registers itself on import.
_COMPONENT_CLASSES: dict[str, type[ComponentArtifact]] = {}


def is_encoded_component_artifact(value: Any) -> bool:
    """Whether `value` is a component artifact that crossed a process boundary and needs rebuilding."""
    return isinstance(value, dict) and _COMPONENT_TAG in value


def structure_component_artifact(data: dict[str, Any]) -> ComponentArtifact:
    """Rebuild the concrete `ComponentArtifact` subclass named by `data`'s tag.

    Naming the class rather than letting the converter choose between the subclasses is what makes
    this work: they are indistinguishable by shape, since every field of every one of them has a
    default and two of them share `config_source` and `repo_ref`.

    Raises:
        ValueError: if the tag names a class absent from the registry. Registration is an import side
            effect, so the likely cause is that this process never imported the module declaring that
            subclass, rather than a version skew between the two ends.
    """
    tag = data.get(_COMPONENT_TAG)
    artifact_cls = _COMPONENT_CLASSES.get(tag) if isinstance(tag, str) else None
    if artifact_cls is None:
        msg = (
            f"Attempted to rebuild a component artifact. Failed with tag='{tag}' because no component "
            f"artifact class declares it. Known tags: {sorted(_COMPONENT_CLASSES)}."
        )
        raise ValueError(msg)
    return converter.structure({k: v for k, v in data.items() if k != _COMPONENT_TAG}, artifact_cls)


@dataclass(frozen=True)
class HFRepoRef:
    repo_id: str
    revision: str | None = None
    subfolder: str | None = None

    def to_recipe_dict(self) -> dict[str, str]:
        recipe = {"repo_id": self.repo_id}
        if self.revision is not None:
            recipe["revision"] = self.revision
        if self.subfolder is not None:
            recipe["subfolder"] = self.subfolder
        return recipe

    @classmethod
    def from_recipe_dict(cls, value: Any) -> HFRepoRef | None:
        if value is None:
            return None
        data = require(value, dict, "Component override repository reference")
        return cls(
            repo_id=require(data.get("repo_id"), str, "Component override repository ID"),
            revision=optional_string(data.get("revision"), "Component override repository revision"),
            subfolder=optional_string(data.get("subfolder"), "Component override repository subfolder"),
        )


def base_repo_ref(build_data: dict[str, Any]) -> HFRepoRef | None:
    """The repo a pipeline is built from, or ``None``. The one reader of it in ``build_data``."""
    base_repo_id = build_data.get("base_repo_id") or build_data.get("repo_id")
    if not base_repo_id:
        return None
    return HFRepoRef(repo_id=base_repo_id, revision=build_data.get("base_revision") or build_data.get("revision"))


@dataclass(frozen=True)
class MaterializeContext:
    """Where a component's config can come from, when it is loaded from a single file."""

    #: The repo the pipeline is built from. A single file without a ``config_source`` takes its config from it.
    base_repo: HFRepoRef | None = None
    #: Other repos offered by this pipeline type, which may hold a config when the file's model type is unknown.
    config_repos: tuple[str, ...] = ()
    #: The ``model_type`` strings this pipeline type registers, default variant first.
    model_types: tuple[str, ...] = ()
    #: The ``quantization_mode`` to apply while a component loads, or None for none.
    quantization_mode: str | None = None
    #: The slots ``quantization_mode`` covers. A component in any other slot is loaded as it is.
    quantizable_slots: frozenset[str] = frozenset()


class ComponentSourceType(StrEnum):
    HF_REPO = "hf_repo"
    SINGLE_FILE = "single_file"
    LOCAL_DIR = "local_dir"
    RAW_CONFIG = "raw_config"


@dataclass(frozen=True)
class ComponentArtifact(ABC):
    """Descriptor for a single pipeline component.

    Produced by component loader nodes, consumed by the Build Pipeline node
    at build time. Does not hold the loaded component itself.

    Subclasses specialize by component kind (model weights, tokenizer,
    text encoder, ...).
    """

    source_type: ComponentSourceType
    component: str  # slot name, e.g. "transformer", "vae", "tokenizer"
    torch_dtype: str = "bfloat16"

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        _COMPONENT_CLASSES[cls.__name__] = cls
        COMPONENT_DESERIALIZERS[cls.__name__] = cls._from_recipe_dict

    def _cattrs_unstructure(self) -> dict[str, Any]:
        """The wire form: the concrete subclass's name plus every field it declares.

        The engine's documented seam for a class that knows its own wire form. Tagging here rather
        than registering a converter hook means the tag is present however the value gets encoded,
        including when the engine serializes this as a bare parameter value having called nothing in
        this library first.
        """
        return {
            _COMPONENT_TAG: type(self).__name__,
            **{field.name: converter.unstructure(getattr(self, field.name)) for field in fields(self)},
        }

    @property
    def is_quantized(self) -> bool:
        """True if the underlying weights use an embedded quantization format."""
        return False

    @property
    def load_id(self) -> str:
        """Stable identity for pipeline cache invalidation."""
        payload = json.dumps(self._identity_payload(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def _identity_payload(self) -> dict[str, Any]:
        return {
            "artifact_type": type(self).__name__,
            "source_type": self.source_type.value,
            "component": self.component,
            "torch_dtype": self.torch_dtype,
        }

    def borrows_base_config(self) -> bool:
        """True if config-only checks may use the base repo's config when this artifact carries none.

        Only an artifact that loads with a config it does not carry itself should say so.
        """
        return False

    @abstractmethod
    def materialize(
        self, *, pipeline_cls: type, slot: str | None = None, context: MaterializeContext | None = None
    ) -> Any:
        raise NotImplementedError

    @abstractmethod
    def to_recipe_dict(self) -> dict[str, Any]:
        """Render this component override as a recipe-safe dict."""
        raise NotImplementedError

    @classmethod
    def from_recipe_dict(cls, data: dict[str, Any]) -> ComponentArtifact:
        """Reconstruct a component override, dispatching on its recorded type."""
        return resolve_recipe_value(data)

    @classmethod
    def _from_recipe_dict(cls, data: dict[str, Any]) -> ComponentArtifact:
        raise NotImplementedError

    def _base_recipe_dict(self) -> dict[str, Any]:
        return {
            "type": "component_override",
            "artifact_type": type(self).__name__,
            "source_type": self.source_type.value,
            "component": self.component,
            "torch_dtype": self.torch_dtype,
        }

    @classmethod
    def _common_kwargs(cls, data: dict[str, Any]) -> dict[str, Any]:
        return {
            "source_type": ComponentSourceType(require(data.get("source_type"), str, "Component override source type")),
            "component": require(data.get("component"), str, "Component override component"),
            "torch_dtype": require(data.get("torch_dtype"), str, "Component override torch dtype"),
        }


@dataclass(frozen=True)
class ModelComponentArtifact(ComponentArtifact):
    """Descriptor for a Transformer, UNet, or VAE component loaded via diffusers."""

    # HF_REPO
    repo_ref: HFRepoRef | None = None

    # SINGLE_FILE / LOCAL_DIR
    file_path: str | None = None
    config_source: str | None = None  # local path OR HF repo_id

    def to_recipe_dict(self) -> dict[str, Any]:
        recipe = self._base_recipe_dict()
        if self.repo_ref is not None:
            recipe["repo_ref"] = self.repo_ref.to_recipe_dict()
        if self.file_path is not None:
            recipe["file_path"] = recipe_safe(self.file_path)
        config_source = self._config_source_for_recipe()
        if config_source is not None:
            recipe["config_source"] = recipe_safe(config_source)
        return recipe

    @override
    def _identity_payload(self) -> dict[str, Any]:
        return {
            **super()._identity_payload(),
            "repo_ref": self.repo_ref.to_recipe_dict() if self.repo_ref else None,
            "file_path": self.file_path,
            "config_source": self._config_source_for_recipe(),
        }

    def _config_source_for_recipe(self) -> str | None:
        if self.config_source is None:
            return None
        config_path = Path(self.config_source)
        if not config_path.is_dir():
            return self.config_source
        config_file = config_path / component_config_filename(self.component)
        return str(config_file) if config_file.is_file() else self.config_source

    @classmethod
    def _from_recipe_dict(cls, data: dict[str, Any]) -> ModelComponentArtifact:
        return cls(
            **cls._common_kwargs(data),
            repo_ref=HFRepoRef.from_recipe_dict(data.get("repo_ref")),
            file_path=optional_string(resolve_recipe_value(data.get("file_path")), "Component override file path"),
            config_source=optional_string(
                resolve_recipe_value(data.get("config_source")), "Component override config source"
            ),
        )

    @property
    @override
    def is_quantized(self) -> bool:
        """True if the weights use an embedded quantization format (e.g. GGUF)."""
        return self.file_path is not None and self.file_path.lower().endswith(".gguf")

    @override
    def borrows_base_config(self) -> bool:
        """A single file with no config source loads with its model type's canonical config.

        Config-only checks use the base repo's config for the slot in its place. The two match when the
        checkpoint is a variant of the selected model.
        """
        return self.source_type == ComponentSourceType.SINGLE_FILE and self.config_source is None

    @override
    def materialize(
        self, *, pipeline_cls: type, slot: str | None = None, context: MaterializeContext | None = None
    ) -> Any:
        """Load this component from its descriptor.

        ``pipeline_cls`` is the diffusers pipeline class (e.g. ``FluxPipeline``)
        used to derive the concrete component class and to validate that the weights
        are compatible with the target pipeline.

        ``slot`` is the actual pipeline slot being filled (e.g. ``"text_encoder_2"``).
        When provided it takes precedence over ``self.component`` for class lookup,
        so an artifact created for one slot can be correctly loaded into another
        (e.g. a generic text-encoder artifact wired to the ``text_encoder_2`` port).

        ``context`` carries the repos a single file's config can come from.
        """
        if context is None:
            context = MaterializeContext()
        effective_slot = slot if slot is not None else self.component
        component_cls = get_loadable_component_class(pipeline_cls, effective_slot)
        try:
            if self.source_type == ComponentSourceType.HF_REPO:
                return self._materialize_hf_repo(
                    pipeline_cls=pipeline_cls, effective_slot=effective_slot, context=context
                )
            if self.source_type == ComponentSourceType.SINGLE_FILE:
                return self._materialize_single_file(
                    pipeline_cls=pipeline_cls, effective_slot=effective_slot, context=context
                )
            if self.source_type == ComponentSourceType.LOCAL_DIR:
                return self._materialize_local_dir(
                    pipeline_cls=pipeline_cls, effective_slot=effective_slot, context=context
                )

            msg = (
                f"Attempted to materialize {self.component}. "
                f"Failed because source type '{self.source_type}' is not supported."
            )
            raise NotImplementedError(msg)
        except ConfigLoadError:
            # Already says why and how to fix it; wrapping it again only buries that.
            raise
        except Exception as e:
            source_info = self._describe_source()
            msg = (
                f"Failed to load {self.component} as {component_cls.__name__} from {source_info}. Original error: {e!s}"
            )
            raise RuntimeError(msg) from e

    def _load_time_quantization_kwargs(
        self, context: MaterializeContext, slot: str, component_cls: type
    ) -> dict[str, Any]:
        """`quantization_config` for the loader, or `{}` when this component is not quantized as it loads.

        A component whose weights are already quantized (GGUF) is left alone, as is any slot the pipeline
        type does not declare quantizable.
        """
        if context.quantization_mode is None or slot not in context.quantizable_slots or self.is_quantized:
            return {}
        return load_time_quantization_kwargs(context.quantization_mode, component_cls)

    def _describe_source(self) -> str:
        """Return a human-readable description of this component's source."""
        if self.source_type == ComponentSourceType.HF_REPO and self.repo_ref:
            parts = [f"HF repo '{self.repo_ref.repo_id}'"]
            if self.repo_ref.subfolder:
                parts.append(f"subfolder '{self.repo_ref.subfolder}'")
            if self.repo_ref.revision:
                parts.append(f"revision '{self.repo_ref.revision}'")
            return ", ".join(parts)
        if self.source_type == ComponentSourceType.SINGLE_FILE and self.file_path:
            return f"single file '{self.file_path}'"
        if self.source_type == ComponentSourceType.LOCAL_DIR and self.file_path:
            return f"local directory '{self.file_path}'"
        return f"{self.source_type} (details unavailable)"

    def try_read_config(self, *, slot: str | None = None) -> dict[str, Any] | None:
        """Read this artifact's config file without materializing weights.

        Reads only what is already on disk. Deriving a config path from a component class, which is what
        a single-file checkpoint's HF-repo `config_source` would need, requires diffusers -- and the only
        caller is the builder's compatibility check, which runs on the orchestrator.

        A single file with no ``config_source`` has no config of its own to read, so this returns ``None``.
        ``materialize`` picks one at build time, and reading the base repo's here would only compare it with itself.
        If that pick differs from the Build Pipeline's model, ``materialize`` logs a notice instead.
        """
        from huggingface_hub import try_to_load_from_cache

        effective_slot = self.component
        if slot is not None:
            effective_slot = slot
        config_name = component_config_filename(effective_slot)
        if self.source_type == ComponentSourceType.HF_REPO:
            if self.repo_ref is None:
                return None
            subfolder = self.repo_ref.subfolder or ""
            if not subfolder:
                subfolder = (
                    resolve_hf_repo_config_subfolder(
                        self.repo_ref.repo_id,
                        effective_slot,
                        self.component,
                        revision=self.repo_ref.revision,
                        config_filename=config_name,
                    )
                    or ""
                )
            filename = f"{subfolder}/{config_name}" if subfolder else config_name
            cached = try_to_load_from_cache(self.repo_ref.repo_id, filename, revision=self.repo_ref.revision)
            if not isinstance(cached, str):
                return None
            return try_load_json_dict(Path(cached))

        if self.source_type == ComponentSourceType.LOCAL_DIR:
            if self.file_path is None:
                return None
            return try_load_json_dict(Path(self.file_path) / config_name)

        if self.source_type == ComponentSourceType.SINGLE_FILE:
            return self._try_read_single_file_config(slot=effective_slot)

        return None

    def _infer_single_file_model_type(
        self, *, pipeline_cls: type, model_types: tuple[str, ...], checkpoint: Any
    ) -> str | None:
        """Return the pipeline's own ``model_type`` to look up the file's config under, or None if it registers none.

        The guess from the key names picks the variant when it is one of this pipeline's types. Otherwise
        the pipeline's first type is used.
        """
        from diffusers.loaders.single_file_utils import (  # type: ignore[reportMissingImports]
            infer_diffusers_model_type,
        )

        inferred_model_type = infer_diffusers_model_type(checkpoint)
        model_type = None
        if inferred_model_type in model_types:
            model_type = inferred_model_type
        elif model_types:
            model_type = model_types[0]
        model_type = adjust_single_file_config_model_type(pipeline_cls, checkpoint, model_type)
        logger.info(
            "Inferred model_type='%s' (effective='%s') for %s from single file '%s'.",
            inferred_model_type,
            model_type,
            self.component,
            self.file_path,
        )
        return model_type

    def _try_read_single_file_config(self, *, slot: str | None = None) -> dict[str, Any] | None:
        """Read config for a single-file artifact from an explicit config source, if provided.

        A `config_source` naming an HF repo rather than a local path reads as no config: resolving it
        needs the component class, and `materialize` resolves it for real at build time anyway.
        """
        if self.config_source is None:
            return None

        effective_slot = self.component
        if slot is not None:
            effective_slot = slot
        config_name = component_config_filename(effective_slot)
        config_path = Path(self.config_source)
        if config_path.is_file():
            return try_load_json_dict(config_path)
        if config_path.is_dir():
            return try_load_json_dict(config_path / config_name)
        return None

    def _materialize_hf_repo(self, *, pipeline_cls: type, effective_slot: str, context: MaterializeContext) -> Any:
        import torch  # type: ignore[reportMissingImports]

        if not self.repo_ref:
            msg = (
                f"Attempted to materialize {self.component}. "
                f"Failed because repo_ref is required for HF_REPO source type."
            )
            raise ValueError(msg)

        component_cls = get_loadable_component_class(pipeline_cls, effective_slot)

        subfolder = self.repo_ref.subfolder or ""
        if not subfolder:
            subfolder = (
                resolve_hf_repo_config_subfolder(
                    self.repo_ref.repo_id,
                    effective_slot,
                    self.component,
                    revision=self.repo_ref.revision,
                )
                or ""
            )

        kwargs: dict[str, Any] = {
            "pretrained_model_name_or_path": self.repo_ref.repo_id,
            "local_files_only": True,
        }
        if self.repo_ref.revision:
            kwargs["revision"] = self.repo_ref.revision
        if subfolder:
            kwargs["subfolder"] = subfolder
        kwargs["torch_dtype"] = getattr(torch, self.torch_dtype)
        kwargs.update(self._load_time_quantization_kwargs(context, effective_slot, component_cls))

        logger.info(
            "Materializing %s (%s) from HF_REPO repo='%s' subfolder='%s' revision='%s'.",
            self.component,
            component_cls.__name__,
            self.repo_ref.repo_id,
            subfolder,
            self.repo_ref.revision,
        )
        return component_cls.from_pretrained(**kwargs)

    def _materialize_single_file(self, *, pipeline_cls: type, effective_slot: str, context: MaterializeContext) -> Any:
        import torch  # type: ignore[reportMissingImports]
        from diffusers import GGUFQuantizationConfig  # type: ignore[reportMissingImports]
        from diffusers.loaders.single_file_utils import (  # type: ignore[reportMissingImports]
            SingleFileComponentError,
            load_single_file_checkpoint,
        )

        if not self.file_path:
            msg = (
                f"Attempted to materialize {self.component}. "
                f"Failed because file_path is required for SINGLE_FILE source type."
            )
            raise ValueError(msg)

        component_cls = get_component_class(pipeline_cls, effective_slot)

        # Cannot use diffusers' from_single_file path.
        loadable_name = loadable_class_name(component_cls)
        if loadable_name is None:
            msg = (
                f"Attempted to materialize {self.component}. "
                f"Failed with component_cls='{component_cls.__name__}' pipeline_cls='{pipeline_cls.__name__}' because "
                f"none of its base classes are registered in SINGLE_FILE_LOADABLE_CLASSES."
            )
            raise ValueError(msg)

        try:
            checkpoint = load_single_file_checkpoint(self.file_path)
        except ImportError as e:
            raise ConfigLoadError(missing_package_message(component=self.component, file_path=self.file_path)) from e
        except OSError as e:
            raise ConfigLoadError(unreadable_file_message(component=self.component, file_path=self.file_path)) from e
        except ValueError as e:
            raise ConfigLoadError(
                unsupported_file_format_message(component=self.component, file_path=self.file_path, reason=str(e))
            ) from e
        model_type = self._infer_single_file_model_type(
            pipeline_cls=pipeline_cls,
            model_types=context.model_types,
            checkpoint=checkpoint,
        )

        base_repo_id = None
        base_revision = None
        if context.base_repo is not None:
            base_repo_id = context.base_repo.repo_id
            base_revision = context.base_repo.revision

        kwargs: dict[str, Any] = {
            "pretrained_model_link_or_path_or_dict": checkpoint,
            "torch_dtype": getattr(torch, self.torch_dtype),
            "local_files_only": True,
        }
        quantization_kwargs = self._load_time_quantization_kwargs(context, effective_slot, component_cls)
        if self.is_quantized:
            kwargs["quantization_config"] = GGUFQuantizationConfig(compute_dtype=getattr(torch, self.torch_dtype))
        elif quantization_kwargs and hasattr(component_cls, "from_single_file"):
            kwargs.update(quantization_kwargs)
        elif quantization_kwargs:
            logger.warning(
                "%s: %s has no from_single_file, so it is loaded without quantization at load; "
                "the post-load pass quantizes it instead.",
                self.component,
                component_cls.__name__,
            )

        config = resolve_config_path(
            model_type,
            self.config_source,
            pipeline_slot=effective_slot,
            artifact_component=self.component,
            base_repo_id=base_repo_id,
            base_revision=base_revision,
            config_repos=context.config_repos,
            key_fit=functools.partial(
                self._key_fit, component_cls=component_cls, loadable_name=loadable_name, checkpoint=checkpoint
            ),
        )
        fit = config.fit
        # The config was looked up under `model_type`, so the repo to suggest is the one for that type.
        candidate_repos = [default_repo_for_model_type(model_type)]
        candidate_repos += context.config_repos
        suggested_repos = list(dict.fromkeys(r for r in candidate_repos if r and r != config.repo_id))
        try:
            if hasattr(component_cls, "from_single_file"):
                with single_file_converter_fixes(loadable_name):
                    component = component_cls.from_single_file(config=str(config.path), **kwargs)
            else:
                component = self._load_component_from_single_file(
                    component_cls=component_cls,
                    loadable_name=loadable_name,
                    checkpoint=checkpoint,
                    config_path=config.path,
                    torch_dtype=getattr(torch, self.torch_dtype),
                )
        except ImportError as e:
            raise ConfigLoadError(missing_package_message(component=self.component, file_path=self.file_path)) from e
        except (SingleFileComponentError, ValueError, KeyError, IndexError, OSError, RuntimeError) as e:
            # What diffusers raises when the file does not fit the config. The user sees `msg`; the log has this.
            logger.warning(
                "%s: weights '%s' with config '%s' (pipeline_cls=%s, model_type='%s'). diffusers reported: %s",
                component_cls.__name__,
                self.file_path,
                config.path,
                pipeline_cls.__name__,
                model_type,
                e,
            )
            key_comparison = None
            if fit is not None and not fit.is_exact:
                key_comparison = (
                    f"{fit.missing} model parameters were not filled and {fit.unused} file weights were not used."
                )
            msg = config_mismatch_message(
                component=self.component,
                file_path=self.file_path,
                slot=effective_slot,
                config=config,
                suggested_repos=suggested_repos,
                key_comparison=key_comparison,
            )
            raise ConfigLoadError(msg) from e

        if base_repo_id is not None and self.config_source is None and config.repo_id != base_repo_id:
            config_notice_logger.warning(
                config_switched_notice(
                    component=self.component, file_path=self.file_path, base_repo_id=base_repo_id, used=config
                )
            )
        if fit is not None and fit.unused:
            config_notice_logger.warning(
                unused_weights_notice(
                    component=self.component,
                    file_path=self.file_path,
                    slot=effective_slot,
                    config=config,
                    unused_count=fit.unused,
                    suggested_repos=suggested_repos,
                )
            )
        kwargs.pop("pretrained_model_link_or_path_or_dict", None)
        del checkpoint
        if self.is_quantized:
            restored = restore_bf16_gguf_tensors(component)
            if restored:
                logger.info("Restored %d BF16-stored GGUF tensors in %s", restored, component_cls.__name__)
        return component

    @staticmethod
    def _load_component_from_single_file(
        *, component_cls: type, loadable_name: str, checkpoint: Any, config_path: Path, torch_dtype: Any
    ) -> Any:
        """Load a registered Diffusers component whose class has no ``from_single_file`` method."""
        from diffusers.loaders.single_file_model import (  # type: ignore[reportMissingImports]
            SINGLE_FILE_LOADABLE_CLASSES,
        )

        config = component_cls.load_config(str(config_path))  # type: ignore[attr-defined]
        component = component_cls.from_config(config)  # type: ignore[attr-defined]
        component.to(dtype=torch_dtype)
        with single_file_converter_fixes(loadable_name):
            convert_checkpoint = SINGLE_FILE_LOADABLE_CLASSES[loadable_name]["checkpoint_mapping_fn"]
            converted_checkpoint = convert_checkpoint(checkpoint=checkpoint, config=config)
        try:
            component.load_state_dict(converted_checkpoint, strict=True)
        except RuntimeError as e:
            msg = (
                f"Attempted to load {loadable_name} from a single file. "
                f"Failed because converted checkpoint weights do not match the config at '{config_path}': {e}"
            )
            raise ValueError(msg) from e
        return component

    @staticmethod
    def _key_fit(config_path: Path, *, component_cls: type, loadable_name: str, checkpoint: Any) -> KeyFit | None:
        """Compare a single file's weights with the model ``config_path`` describes, or None if that cannot be told.

        Builds the model on the meta device and runs diffusers' converter on shape-only stand-ins of the weights, so it
        reads no weight data. Must not raise: the load that follows decides.
        """
        try:
            import torch  # type: ignore[reportMissingImports]
            from accelerate import init_empty_weights  # type: ignore[reportMissingImports]
            from diffusers.loaders.single_file_model import (  # type: ignore[reportMissingImports]
                SINGLE_FILE_LOADABLE_CLASSES,
            )

            config = component_cls.load_config(str(config_path))  # type: ignore[attr-defined]
            with init_empty_weights():
                model = component_cls.from_config(config)  # type: ignore[attr-defined]
            # A GGUF weight's own shape is its packed bytes; `quant_shape` is the shape it dequantizes to.
            converted = {
                key: torch.empty(getattr(value, "quant_shape", value.shape), device="meta")
                for key, value in checkpoint.items()
                if isinstance(value, torch.Tensor)
            }
            expected = model.state_dict()
            # Mirrors `from_single_file`, which loads a file whose keys are exactly the model's without converting.
            if set(converted) != set(expected):
                with single_file_converter_fixes(loadable_name):
                    mapping_fn = SINGLE_FILE_LOADABLE_CLASSES[loadable_name]["checkpoint_mapping_fn"]
                    converted = mapping_fn(checkpoint=converted, config=config)
            parameters = dict(model.named_parameters())
        except (ImportError, OSError, TypeError, ValueError, LookupError, RuntimeError) as e:
            # A missing package (ImportError), an unreadable config (OSError), a config `from_config` rejects
            # (TypeError, ValueError), a converter rejecting the file (LookupError for a key or layer it lacks), and
            # a converter reading tensor values, which stand-ins do not have (RuntimeError, incl. NotImplementedError).
            logger.warning(
                "Could not compare the weights of '%s' with config '%s'. Failed with %s: %s",
                component_cls.__name__,
                config_path,
                type(e).__name__,
                e,
            )
            return None

        missing = sorted(
            key
            for key, parameter in parameters.items()
            if key not in converted or converted[key].shape != parameter.shape
        )
        # A converter that passes keys through without filtering them to this component leaves unrelated weights
        # in `converted`, so they count as unused and can show "unused weights" warning, this is accepted behavior.
        unused = sorted(set(converted) - set(expected))
        logger.info(
            "%s with config '%s': %d model parameters not filled, e.g. %s; %d file weights unused, e.g. %s",
            component_cls.__name__,
            config_path,
            len(missing),
            missing[:5],
            len(unused),
            unused[:5],
        )
        return KeyFit(missing=len(missing), unused=len(unused))

    def _materialize_local_dir(self, *, pipeline_cls: type, effective_slot: str, context: MaterializeContext) -> Any:
        import torch  # type: ignore[reportMissingImports]

        if not self.file_path:
            msg = (
                f"Attempted to materialize {self.component}. "
                f"Failed because file_path is required for LOCAL_DIR source type."
            )
            raise ValueError(msg)

        folder = Path(self.file_path)
        if not folder.is_dir():
            msg = (
                f"Attempted to materialize {self.component}. "
                f"Failed with file_path='{self.file_path}' because it is not an existing directory."
            )
            raise FileNotFoundError(msg)

        if not (folder / "config.json").is_file():
            msg = (
                f"Attempted to materialize {self.component}. "
                f"Failed with file_path='{self.file_path}' because it does not contain a 'config.json'. "
                f"Pick a diffusers-format component folder (e.g. '.../FLUX.1-dev/transformer/')."
            )
            raise FileNotFoundError(msg)

        component_cls = get_loadable_component_class(pipeline_cls, effective_slot)

        logger.info(
            "Materializing %s (%s) from LOCAL_DIR path='%s'.",
            self.component,
            component_cls.__name__,
            self.file_path,
        )
        kwargs: dict[str, Any] = {"torch_dtype": getattr(torch, self.torch_dtype), "local_files_only": True}
        kwargs.update(self._load_time_quantization_kwargs(context, effective_slot, component_cls))
        return component_cls.from_pretrained(self.file_path, **kwargs)
