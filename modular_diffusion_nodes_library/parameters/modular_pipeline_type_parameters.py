from __future__ import annotations

import importlib
import inspect
import logging
import re
from abc import ABC, abstractmethod
from collections.abc import Callable, Collection
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from griptape_nodes.exe_types.node_types import BaseNode
from griptape_nodes.exe_types.param_components.huggingface.huggingface_model_parameter import HuggingFaceModelParameter

from modular_diffusion_nodes_library.artifact_utils.component_artifact import (
    ComponentArtifact,
    MaterializeContext,
    base_repo_ref,
)
from modular_diffusion_nodes_library.component_loading.component_slots import ALLOWED_COMPONENT_SLOTS
from modular_diffusion_nodes_library.component_loading.load_time_quantization import (
    LOAD_TIME_QUANTIZATION_MODES,
    load_time_device_map,
    load_time_quantization_config,
)
from modular_diffusion_nodes_library.component_loading.pipeline_type_registry import (
    get_loadable_component_class,
    model_types_for_pipeline,
)
from modular_diffusion_nodes_library.utils.pipeline_utils import move_components_to_mapped_devices

if TYPE_CHECKING:
    from diffusers.modular_pipelines.modular_pipeline import ModularPipeline  # type: ignore[reportMissingImports]
    from diffusers.pipelines.pipeline_utils import DiffusionPipeline  # type: ignore[reportMissingImports]

logger = logging.getLogger("modular_diffusers_nodes_library")

# Copied from diffusers_nodes_library/common/parameters/diffusion/pipeline_type_parameters


def _required_init_components(pipeline_cls: type) -> set[str]:
    """Init params with no default (excluding self). These MUST be supplied
    to build the pipeline, whether via from_pretrained or direct construction.
    """
    parameters = inspect.signature(pipeline_cls.__init__).parameters
    return {name for name, param in parameters.items() if name != "self" and param.default is inspect.Parameter.empty}


class ModelParamsError(RuntimeError):
    """Raised when there is an issue resolving model parameters (e.g. no HF
    model selected).
    """


class ModularDiffusionPipelineTypePipelineParameters(ABC):
    # Where the pipeline class lives, as "module:attribute", rather than the class itself.
    # Holding the class would import diffusers when this module is imported, and the orchestrator
    # imports every parameter module to build node classes without ever running a pipeline.
    _pipeline_cls_path: ClassVar[str]
    # Model repos offered by this pipeline type's "model" parameter.
    _repo_ids: ClassVar[list[str]]
    # Component slots this pipeline exposes for override, in ALLOWED_COMPONENT_SLOTS order. Declared
    # rather than read off the pipeline's __init__ signature: reading it imports the pipeline class,
    # and the orchestrator builds these parameters for every Build Pipeline node it shows without the
    # execution environment installed. No default, so a new pipeline type that forgets to declare
    # fails loudly instead of quietly offering no override ports.
    _component_slots: ClassVar[list[str]]
    # Component slots the pipeline class declares but this pipeline type never loads, so the
    # pre-build memory estimate must not count their weights. Needed when one pipeline class
    # serves several workflows that load different weights (MiniMax-H3 fl2va vs ref2va).
    _unloaded_component_slots: ClassVar[frozenset[str]] = frozenset()
    # Pipeline attributes that can be quantized as they load, so each component is quantized while it
    # is read instead of the whole pipeline being held at full size first. Empty means `quantization_mode`
    # is applied only after the pipeline is loaded. Every other component is quantized after the pipeline
    # is loaded. Names are pipeline attributes, which may include components that have no override port.
    _load_time_quantizable_slots: ClassVar[frozenset[str]] = frozenset()
    # Denoiser config key to compare text-conditioning width against (None = skip).
    text_conditioning_target_dim_key: str | None = None
    # Denoiser config key to compare the audio VAE's latent channels against (None = skip).
    audio_latent_target_dim_key: str | None = None
    # Text-encoder hidden states the pipeline reads; the encoder needs at least the highest (empty = skip).
    text_encoder_hidden_state_indices: ClassVar[tuple[int, ...]] = ()
    # Channel multiplier from packing latents into spatial patches (1 = no packing).
    latent_packing_ratio: int = 1

    def __init__(self, node: BaseNode, *, list_all_models: bool = False):
        self._node = node
        self._list_all_models = list_all_models

    def _resolve_repo(self, hf_param: HuggingFaceModelParameter) -> tuple[str, str]:
        """Return ``(repo_id, revision)`` for ``hf_param``, or raise
        ``ModelParamsError`` if the user hasn't picked a value yet.
        """
        param_name = hf_param._parameter_name  # noqa: SLF001
        value = self._node.get_parameter_value(param_name)
        if value is None:
            msg = f"Required input '{param_name}' on node '{self._node.name}' has no value selected."
            raise ModelParamsError(msg)
        if not hf_param.list_repo_revisions():
            msg = (
                f"Required input '{param_name}' on node '{self._node.name}' has no models available "
                f"(nothing cached locally that matches this parameter's filter)."
            )
            raise ModelParamsError(msg)
        try:
            return hf_param.get_repo_revision()
        except RuntimeError as e:
            msg = f"Failed to resolve repo for parameter '{param_name}' on node '{self._node.name}': {e}"
            raise ModelParamsError(msg) from e

    @abstractmethod
    def add_input_parameters(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def remove_input_parameters(self) -> None:
        raise NotImplementedError

    @classmethod
    def offers_model(cls, model: str) -> bool:
        """Whether `model`, a choice from this pipeline type's dropdown, names one of its repos.

        A choice is `owner/repo`, optionally followed by ` (<40-hex revision>)` or `/<variant>`.
        """
        repo_choice = re.sub(r" \([0-9a-f]{40}\)$", "", model)
        return any(repo_choice == repo_id or repo_choice.startswith(f"{repo_id}/") for repo_id in cls._repo_ids)

    @property
    def model_pickers(self) -> list[HuggingFaceModelParameter]:
        return [value for value in vars(self).values() if isinstance(value, HuggingFaceModelParameter)]

    def get_config_kwargs(self) -> dict:
        return self.config_kwargs(self._node.get_parameter_value("model"))

    def get_selected_model_repo_id(self) -> str | None:
        """Return the selected repo id even when no revision is cached locally."""
        selected_model = self._node.get_parameter_value("model")
        if not isinstance(selected_model, str) or not selected_model:
            return None

        # Every subclass assigns `_model_repo_parameter` (the "model" dropdown) in __init__.
        return self._model_repo_parameter.repo_id_for_choice(selected_model)  # type: ignore[reportAttributeAccessIssue]

    @staticmethod
    def _modular_pipeline_cls() -> type[ModularPipeline]:
        """Imported on demand for the same reason as `pipeline_cls`."""
        module = importlib.import_module("diffusers.modular_pipelines.modular_pipeline")
        return module.ModularPipeline

    @classmethod
    def config_kwargs(cls, model_value: str) -> dict:
        return {"model": model_value}

    @classmethod
    def pipeline_cls(cls) -> type[DiffusionPipeline] | type[ModularPipeline]:
        """The pipeline class, imported on first call."""
        module_name, _, attribute = cls._pipeline_cls_path.partition(":")
        return getattr(importlib.import_module(module_name), attribute)

    @classmethod
    def pipeline_name(cls) -> str:
        """Read off the configured path, so naming a pipeline never imports diffusers."""
        return cls._pipeline_cls_path.rpartition(":")[2]

    @classmethod
    def builds_modular_pipeline(cls) -> bool:
        """Read off the configured path, so asking never imports diffusers."""
        return cls._pipeline_cls_path.startswith("diffusers.modular_pipelines.")

    @staticmethod
    def _extract_text_conditioning_width(config: dict[str, Any] | None) -> int | None:
        """Extract a text-conditioning width from a text-encoder config.

        Multimodal encoders (e.g. Mistral3) nest the language dims under ``text_config``.
        """
        if config is None:
            return None

        text_config = config.get("text_config")
        if isinstance(text_config, dict):
            nested = ModularDiffusionPipelineTypePipelineParameters._extract_text_conditioning_width(text_config)
            if nested is not None:
                return nested

        value = config.get("d_model")
        if isinstance(value, int):
            return value

        value = config.get("hidden_size")
        if isinstance(value, int):
            return value

        return None

    @classmethod
    def text_conditioning_width(
        cls,
        resolve_config: Callable[[str], dict[str, Any] | None],
    ) -> int | None:
        """Return the effective text-conditioning width for this pipeline, or ``None`` to skip."""
        return None

    @classmethod
    def get_component_slots(cls) -> list[str]:
        """Component slot names available for override on this pipeline type.

        `tests/test_component_slots.py` checks every declaration against the pinned diffusers, so a
        signature change upstream surfaces as a failing test rather than wrong ports in the builder.
        That test needs diffusers, so it runs under `make test/exec` and not in `make check`.
        """
        return list(cls._component_slots)

    @classmethod
    def get_unloaded_component_slots(cls) -> frozenset[str]:
        """Component slots this pipeline type never loads; excluded from pre-build memory estimates."""
        return cls._unloaded_component_slots

    @classmethod
    def _materialize_context(cls, build_data: dict[str, Any]) -> MaterializeContext:
        """Where a single-file override of this pipeline type can take its config from."""
        return MaterializeContext(
            base_repo=base_repo_ref(build_data),
            config_repos=tuple(cls._repo_ids),
            model_types=model_types_for_pipeline(cls.pipeline_name()),
            quantization_mode=build_data.get("_load_time_quantization_mode"),
            quantizable_slots=cls._load_time_quantizable_slots,
        )

    @classmethod
    def _materialize_overrides(cls, build_data: dict[str, Any], *, pipeline_cls: type) -> dict[str, Any]:
        """Extract and materialize component overrides from build_data."""
        raw: dict[str, ComponentArtifact] = build_data.get("_component_overrides", {})
        context = cls._materialize_context(build_data)
        return {
            slot: artifact.materialize(pipeline_cls=pipeline_cls, slot=slot, context=context)
            for slot, artifact in raw.items()
        }

    @classmethod
    def get_load_time_quantizable_slots(cls) -> frozenset[str]:
        """Component slots that ``quantization_mode`` quantizes as they load."""
        return cls._load_time_quantizable_slots

    @classmethod
    def handles_quantization_at_load(cls, quantization_mode: str) -> bool:
        """True if ``quantization_mode`` is applied while the pipeline loads rather than after."""
        return bool(cls._load_time_quantizable_slots) and quantization_mode in LOAD_TIME_QUANTIZATION_MODES

    @classmethod
    def _load_time_quantization_kwargs(
        cls, build_data: dict[str, Any], overrides: dict[str, Any], *, pipeline_cls: type
    ) -> dict[str, Any]:
        """`from_pretrained` kwargs that quantize each component as it loads, or `{}` for none.

        A slot supplied as an override is left out: `_materialize_overrides` quantizes it as it builds it, and
        diffusers does not load a component it is handed. Each slot gets its own config, because a
        transformers model and a diffusers model take the same backend's config from different libraries.
        """
        quantization_mode = build_data.get("_load_time_quantization_mode")
        if quantization_mode is None:
            return {}
        slots = sorted(cls._load_time_quantizable_slots - overrides.keys())
        if not slots:
            return {}

        from diffusers import PipelineQuantizationConfig  # type: ignore[reportMissingImports]

        quant_mapping = {
            slot: load_time_quantization_config(quantization_mode, get_loadable_component_class(pipeline_cls, slot))
            for slot in slots
        }
        kwargs: dict[str, Any] = {"quantization_config": PipelineQuantizationConfig(quant_mapping=quant_mapping)}
        device_map = load_time_device_map(quantization_mode)
        if device_map is not None and cls.requires_device_map():
            # "cuda" would put every component, the unquantized VAE included, on one GPU. "balanced" still
            # places each quantized weight on a GPU before it is packed, and spreads the pipeline as it did before.
            device_map = "balanced"
        if device_map is not None:
            kwargs["device_map"] = device_map
        return kwargs

    @classmethod
    def supports_build_from_overrides_only(cls) -> bool:
        """Return False if this pipeline deliberately opts out of being built from component overrides alone."""
        return True

    @classmethod
    def get_auto_supplied_components(cls) -> set[str]:
        """Return the set of required __init__ components this class supplies itself.

        Subclasses that override ``_build_pipeline_from_overrides_only`` to inject
        components not in ``ALLOWED_COMPONENT_SLOTS`` (e.g. a default-constructed
        guider) must list those component names here so
        ``verify_overridable_covers_required`` accepts the class.
        """
        return set()

    @classmethod
    def verify_overridable_covers_required(cls) -> None:
        """Raise if any required init arg of the pipeline class is not covered."""
        pipeline_cls = cls.pipeline_cls()
        required = _required_init_components(pipeline_cls)
        missing = required - set(ALLOWED_COMPONENT_SLOTS) - cls.get_auto_supplied_components()
        if missing:
            msg = (
                f"Attempted to register pipeline class '{pipeline_cls.__name__}'. "
                f"Failed because these required __init__ components are not in "
                f"ALLOWED_COMPONENT_SLOTS and not declared in "
                f"{cls.__name__}.get_auto_supplied_components(): {sorted(missing)}. "
                f"Add them to modular_diffusion_nodes_library/component_loading/component_slots.py "
                f"(both ALLOWED_COMPONENT_SLOTS and SLOT_DISPLAY_NAMES) so a user can supply "
                f"them via an override port, list them in get_auto_supplied_components() if "
                f"{cls.__name__} injects them itself, or override "
                f"supports_build_from_overrides_only() to return False."
            )
            raise RuntimeError(msg)

    @abstractmethod
    def validate_before_node_run(self) -> list[Exception] | None:
        raise NotImplementedError

    @abstractmethod
    def get_build_data(self) -> dict[str, Any]:
        raise NotImplementedError

    @classmethod
    def build_data(cls, repo_id: str, revision: str) -> dict[str, Any]:
        """Build the repository-specific data stored on the pipeline artifact."""
        return {"base_repo_id": repo_id, "base_revision": revision}

    @classmethod
    def is_prequantized_build_data(cls, build_data: dict[str, Any]) -> bool:
        """Return whether build data points at a repository with already-quantized weights."""
        repo_id = build_data.get("base_repo_id") or build_data.get("repo_id")
        return isinstance(repo_id, str) and cls.is_prequantized_repo(repo_id)

    @classmethod
    def is_prequantized_repo(cls, repo_id: str) -> bool:
        return False

    @classmethod
    def _build_pipeline_from_overrides_only(
        cls, build_data: dict[str, Any], overrides: dict[str, Any]
    ) -> ModularPipeline | DiffusionPipeline | Any | None:
        """Build pipeline directly from materialized component overrides."""
        pipeline_cls = cls.pipeline_cls()
        return pipeline_cls(**overrides)

    @classmethod
    def build_pipeline_from_build_data(
        cls, build_data: dict[str, Any]
    ) -> ModularPipeline | DiffusionPipeline | Any | None:
        """Build pipeline from build_data. Routes to baked, overrides-only, or repo path."""
        pipeline_cls = cls.pipeline_cls()
        if "_baked_path" in build_data:
            return cls._build_pipeline_from_baked(build_data, pipeline_cls=pipeline_cls)

        overrides = cls._materialize_overrides(build_data, pipeline_cls=pipeline_cls)

        if build_data.get("_all_overrides"):
            return cls._build_pipeline_from_overrides_only(build_data, overrides)
        pipe = cls._build_pipeline_from_repo(build_data, overrides)
        if cls.uses_device_map(
            quantization_mode=build_data.get("_load_time_quantization_mode"), overridden_slots=overrides.keys()
        ):
            move_components_to_mapped_devices(pipe, list(overrides))
        return pipe

    @classmethod
    def _build_pipeline_from_baked(cls, build_data: dict[str, Any], *, pipeline_cls: type) -> DiffusionPipeline:
        """Rebuild from a local baked (save_pretrained'd) folder.

        Default: from_pretrained the folder directly. Override for pipeline types with
        special load requirements. Modular pipelines are refused, because Full Pipeline
        doesn't support them yet.
        """
        import torch  # type: ignore[reportMissingImports]
        from diffusers.modular_pipelines.modular_pipeline import ModularPipeline  # type: ignore[reportMissingImports]

        if issubclass(pipeline_cls, ModularPipeline):
            msg = (
                f"Attempted to load a Full Pipeline folder for {pipeline_cls.__name__}. Failed because "
                "Full Pipeline doesn't support modular pipelines yet."
            )
            raise ValueError(msg)

        baked_path = build_data["_baked_path"]
        quanto_slots = sorted(path.parent.name for path in Path(baked_path).glob("*/quantization_map.json"))
        if quanto_slots:
            msg = (
                f"Attempted to load a Full Pipeline folder for {pipeline_cls.__name__}. Failed with folder "
                f"'{baked_path}' because slots {quanto_slots} were saved with optimum-quanto, which this library "
                "no longer reads. Rebuild the pipeline from its source, with a Quantization Mode, and save it again."
            )
            raise ValueError(msg)

        dtype = getattr(torch, build_data.get("_baked_dtype") or "bfloat16", torch.bfloat16)
        overrides = cls._materialize_overrides(build_data, pipeline_cls=pipeline_cls)
        load_kwargs = {
            "torch_dtype": dtype,
            "local_files_only": True,
            **overrides,
        }
        if build_data["_baked_requires_device_map"] is True:
            load_kwargs["device_map"] = "balanced"
        return pipeline_cls.from_pretrained(baked_path, **load_kwargs)

    @classmethod
    @abstractmethod
    def _build_pipeline_from_repo(
        cls, build_data: dict[str, Any], overrides: dict[str, Any]
    ) -> ModularPipeline | DiffusionPipeline | Any | None:
        raise NotImplementedError

    def is_prequantized(self) -> bool:
        """Return True if the model is already quantized (e.g., bnb-4bit).

        Pre-quantized models should not have layerwise casting or additional
        quantization applied.
        """
        return False

    @classmethod
    def supports_layerwise_casting(cls) -> bool:
        """Return True if the pipeline's transformer supports layerwise casting.

        Some transformers (e.g., ZImage) check weight dtype before calling modules,
        which is incompatible with layerwise casting hooks that cast weights during
        the forward pass.
        """
        return True

    @classmethod
    def requires_device_map(cls) -> bool:
        """Return True if the pipeline requires device_map during loading.

        Some pipelines (e.g., GLM-Image) have components that must be loaded with
        accelerate's device_map to properly materialize weights. When True:
        - build_pipeline() should use device_map parameter
        - optimize_diffusion_pipeline() should skip .to(device) and CPU offload calls
        """
        return False

    @classmethod
    def uses_device_map(cls, *, quantization_mode: str | None, overridden_slots: Collection[str] = ()) -> bool:
        """Return True if a build loads with device_map, given the mode it quantizes with as it loads (or None).

        Quantizing as the weights stream in keeps the peak at the quantized size, which is all a device map
        was there for, so a pipeline loads without one when it quantizes a slot at load. int4 is the exception:
        it packs on the GPU, so the pipeline keeps its device map to spread across devices. A slot supplied as an
        override is not quantized by the pipeline, so when every quantizable slot is one, `from_pretrained`
        gets no quantization kwargs and the device map stays. This mirrors `_load_time_quantization_kwargs`.
        """
        if quantization_mode not in (None, "int4") and cls._load_time_quantizable_slots - set(overridden_slots):
            return False
        return cls.requires_device_map()
