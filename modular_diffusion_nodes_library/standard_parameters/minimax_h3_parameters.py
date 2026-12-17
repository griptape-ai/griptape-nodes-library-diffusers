from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from griptape_nodes.exe_types.node_types import BaseNode

from modular_diffusion_nodes_library.component_loading.modular_pipeline_loading import (
    add_overrides,
    finish_modular_pipeline,
    load_component,
    open_modular_pipeline,
    pending_component_locations,
    register_disk_backed_component,
    required_component_names,
)
from modular_diffusion_nodes_library.parameters.connectable_huggingface_repo_parameter import (
    ConnectableHuggingFaceRepoParameter,
)
from modular_diffusion_nodes_library.parameters.diffusers_modular_pipeline_parameters import (
    DiffusersModularPipelineParameters,
)
from modular_diffusion_nodes_library.utils.torch_utils import get_best_device

if TYPE_CHECKING:
    from diffusers.modular_pipelines.modular_pipeline import ModularPipeline

    from modular_diffusion_nodes_library.utils.disk_backed_offload import DiskBackedComponent

logger = logging.getLogger("modular_diffusers_nodes_library")

# The transformer is 61.7 GB in bfloat16 and the Qwen3-VL conditioner another 62.1 GB, so nothing
# fits alongside the accelerator's own working set. The margin is the model card's recommendation
# for a single 80 GB card.
AUTO_CPU_OFFLOAD_MEMORY_RESERVE_MARGIN = "12GB"


class MiniMaxH3PipelineParameters(DiffusersModularPipelineParameters):
    _pipeline_cls_path = "diffusers.modular_pipelines.minimax_h3.modular_pipeline:MiniMaxH3ModularPipeline"
    _repo_ids: ClassVar[list[str]] = ["MiniMaxAI/MiniMax-H3"]
    _component_slots: ClassVar[list[str]] = [
        "transformer",
        "vae",
        "text_encoder",
        "tokenizer",
        "scheduler",
        "audio_vae",
        "audio_scheduler",
    ]
    _workflow: ClassVar[str] = "fl2va"
    # fl2va loads `transformer`; `transformer_ref` is ref2va's partition.
    _unloaded_component_slots: ClassVar[frozenset[str]] = frozenset({"transformer_ref"})
    _disk_backed_component_names: ClassVar[frozenset[str]] = frozenset({"text_encoder"})
    supported_workflows: ClassVar[tuple[str, ...]] = ("t2va", "fl2va")
    text_conditioning_target_dim_key = "text_dim"
    audio_latent_target_dim_key = "audio_in_channels"

    @classmethod
    def text_conditioning_width(cls, resolve_config) -> int | None:
        return cls._extract_text_conditioning_width(resolve_config("text_encoder"))

    def __init__(self, node: BaseNode, *, list_all_models: bool = False):
        super().__init__(node)
        self._model_repo_parameter = ConnectableHuggingFaceRepoParameter(
            node,
            repo_ids=self._repo_ids,
            parameter_name="model",
            list_all_models=list_all_models,
        )

    def add_input_parameters(self) -> None:
        self._model_repo_parameter.add_input_parameters()

    def remove_input_parameters(self) -> None:
        self._model_repo_parameter.remove_input_parameters()

    def validate_before_node_run(self) -> list[Exception] | None:
        errors = []
        model_errors = self._model_repo_parameter.validate_before_node_run()
        if model_errors:
            errors.extend(model_errors)
        return errors or None

    def get_build_data(self) -> dict[str, Any]:
        repo_id, revision = self._resolve_repo(self._model_repo_parameter)
        return self.build_data(repo_id, revision)

    @classmethod
    def build_data(cls, repo_id: str, revision: str) -> dict[str, Any]:
        return {"base_repo_id": repo_id, "revision": revision}

    @classmethod
    def _build_modular_pipeline(cls, build_data: dict[str, Any], overrides: dict[str, Any]) -> ModularPipeline:
        import torch  # type: ignore[reportMissingImports]

        repo_id = build_data["base_repo_id"]
        revision = build_data.get("base_revision") or build_data.get("revision")
        dtype = torch.bfloat16

        pipe, manager = open_modular_pipeline(cls.pipeline_cls(), repo_id, revision)
        required = required_component_names(pipe, (cls._workflow,))
        pending = pending_component_locations(pipe, required, overrides, base_repo=repo_id, base_revision=revision)

        # Before anything loads weights: registering reads only the component's config, so a missing
        # text encoder fails here.
        disk_backed: dict[str, DiskBackedComponent] = {}
        for name in sorted(cls._disk_backed_component_names):
            if name not in required:
                # Without this, a mistyped name would load the component into RAM like any other.
                raise ValueError(
                    f"Attempted to build {cls.pipeline_name()}. Failed because disk-backed component "
                    f"'{name}' is not declared by workflow '{cls._workflow}'."
                )
            # An overridden component is not pending, so it stays in RAM like every other override.
            if name in pending:
                disk_backed[name] = register_disk_backed_component(pipe, name, pending.pop(name), dtype=dtype)

        add_overrides(pipe, cls.pipeline_cls(), overrides, dtype=dtype, context=cls._materialize_context(build_data))
        for name, location in pending.items():
            if name == "processor":
                # `_load_processor` takes one repository name, while Diffusers types a spec's repository
                # as a name or a list.
                if not isinstance(location.repo, str):
                    raise ValueError(
                        f"Attempted to load the MiniMax processor. Failed with invalid source {location.repo!r}."
                    )
                pipe.update_components(processor=cls._load_processor(location.repo, location.revision))
            else:
                load_component(pipe, name, location, dtype=dtype)

        finish_modular_pipeline(
            pipe,
            manager,
            required,
            repo_id=repo_id,
            device=get_best_device(),
            memory_reserve_margin=AUTO_CPU_OFFLOAD_MEMORY_RESERVE_MARGIN,
            disk_backed=disk_backed,
        )
        return pipe

    @staticmethod
    def _load_processor(source: str, revision: str | None) -> Any:
        """Resolve the processor's local folder so Transformers can load it offline."""
        from huggingface_hub import try_to_load_from_cache
        from transformers import Qwen3VLProcessor

        local_source = Path(source) / "processor"
        if local_source.is_dir():
            folder = local_source
        else:
            cached = try_to_load_from_cache(source, "processor/tokenizer_config.json", revision=revision)
            if not isinstance(cached, str):
                raise FileNotFoundError(
                    f"Attempted to load the MiniMax-H3 processor from '{source}' at revision '{revision}'. "
                    "Failed because processor/tokenizer_config.json is not in the local Hugging Face cache."
                )
            folder = Path(cached).parent
        return Qwen3VLProcessor.from_pretrained(folder, local_files_only=True)
