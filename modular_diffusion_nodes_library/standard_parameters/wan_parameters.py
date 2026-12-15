from __future__ import annotations

# Copied from diffusers_nodes_library/common/parameters/diffusion/wan/wan_parameters.py
import logging
from typing import TYPE_CHECKING, Any, ClassVar

from griptape_nodes.exe_types.node_types import BaseNode

from modular_diffusion_nodes_library.misc.fp32_shard_clone import fp32_shard_clone_hook
from modular_diffusion_nodes_library.parameters.connectable_huggingface_repo_parameter import (
    ConnectableHuggingFaceRepoParameter,
)
from modular_diffusion_nodes_library.parameters.modular_pipeline_type_parameters import (
    ModularDiffusionPipelineTypePipelineParameters,
)

if TYPE_CHECKING:
    import diffusers  # type: ignore[reportMissingImports]

logger = logging.getLogger("modular_diffusers_nodes_library")


class WanPipelineParameters(ModularDiffusionPipelineTypePipelineParameters):
    _pipeline_cls_path = "diffusers:WanPipeline"
    _repo_ids: ClassVar[list[str]] = [
        "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        "Wan-AI/Wan2.1-T2V-14B-Diffusers",
        "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
    ]
    _component_slots: ClassVar[list[str]] = [
        "transformer",
        "vae",
        "text_encoder",
        "tokenizer",
        "transformer_2",
        "scheduler",
    ]

    _load_time_quantizable_slots: ClassVar[frozenset[str]] = frozenset({"transformer", "transformer_2", "text_encoder"})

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
    def requires_device_map(cls) -> bool:
        # The 14B and A14B WAN T2V models (~28 GB in bfloat16) load the entire model
        # into CPU RAM before any CUDA placement, exhausting memory on many systems.
        # Using device_map lets accelerate stream each layer directly to the right
        # device during loading so we never materialize the full model on CPU.
        # The 1.3B model is small enough that this is harmless for it too.
        return True

    @classmethod
    def _build_pipeline_from_repo(cls, build_data: dict[str, Any], overrides: dict[str, Any]) -> diffusers.WanPipeline:  # type: ignore[reportAttributeAccessIssue]
        import diffusers  # type: ignore[reportMissingImports]
        import torch  # type: ignore[reportMissingImports]

        repo_id = build_data["base_repo_id"]
        pipeline_cls = diffusers.WanPipeline  # type: ignore[reportPrivateImportUsage]
        quantization_kwargs = cls._load_time_quantization_kwargs(build_data, overrides, pipeline_cls=pipeline_cls)
        load_kwargs: dict[str, Any] = {}
        if not quantization_kwargs:
            # int8/fp8 quantizing at load replaces the device map; int4 keeps it (see `_load_time_quantization_kwargs`).
            load_kwargs["device_map"] = "balanced"
        with fp32_shard_clone_hook():
            return pipeline_cls.from_pretrained(  # type: ignore[reportAttributeAccessIssue]
                pretrained_model_name_or_path=repo_id,
                revision=build_data["revision"],
                torch_dtype=torch.bfloat16,
                local_files_only=True,
                **load_kwargs,
                **overrides,
                **quantization_kwargs,
            )
