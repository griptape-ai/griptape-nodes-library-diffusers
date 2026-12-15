from __future__ import annotations

# Copied from diffusers_nodes_library/common/parameters/diffusion/flux2/flux2_klein_parameters.py
import logging
from typing import TYPE_CHECKING, Any, ClassVar

from griptape_nodes.exe_types.node_types import BaseNode

from modular_diffusion_nodes_library.parameters.connectable_huggingface_repo_parameter import (
    ConnectableHuggingFaceRepoParameter,
)
from modular_diffusion_nodes_library.parameters.modular_pipeline_type_parameters import (
    ModularDiffusionPipelineTypePipelineParameters,
)

if TYPE_CHECKING:
    import diffusers  # type: ignore[reportMissingImports]

logger = logging.getLogger("modular_diffusers_nodes_library")

QUANTIZED_FLUX_2_KLEIN_REPO_IDS = [
    ### Diffusers weights have not been shared for these models yet on HuggingFace
    # "black-forest-labs/FLUX.2-klein-4B-nvfp4",
    # "black-forest-labs/FLUX.2-klein-4B-fp8",
    # "black-forest-labs/FLUX.2-klein-9B-nvfp4",
    # "black-forest-labs/FLUX.2-klein-9B-fp8",
]

FLUX_2_KLEIN_REPO_IDS = [
    *QUANTIZED_FLUX_2_KLEIN_REPO_IDS,
    "black-forest-labs/FLUX.2-klein-4B",
    "black-forest-labs/FLUX.2-klein-9B",
    "black-forest-labs/FLUX.2-klein-base-4B",
    "black-forest-labs/FLUX.2-klein-base-9B",
]


class Flux2KleinPipelineParameters(ModularDiffusionPipelineTypePipelineParameters):
    _pipeline_cls_path = "diffusers:Flux2KleinPipeline"
    _repo_ids: ClassVar[list[str]] = FLUX_2_KLEIN_REPO_IDS
    _component_slots: ClassVar[list[str]] = [
        "transformer",
        "vae",
        "text_encoder",
        "tokenizer",
        "scheduler",
    ]
    _load_time_quantizable_slots: ClassVar[frozenset[str]] = frozenset({"transformer", "text_encoder"})
    latent_packing_ratio = 4
    text_conditioning_target_dim_key = "joint_attention_dim"
    # Flux.2-Klein conditions on a concat of 3 Qwen3 hidden-state layers, so
    # joint_attention_dim == 3 * text_encoder hidden_size.
    _text_encoder_hidden_state_layers = 3

    @classmethod
    def text_conditioning_width(cls, resolve_config) -> int | None:
        hidden = cls._extract_text_conditioning_width(resolve_config("text_encoder"))
        if hidden is None:
            return None
        return hidden * cls._text_encoder_hidden_state_layers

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
        base_repo_id, base_revision = self._resolve_repo(self._model_repo_parameter)
        return self.build_data(base_repo_id, base_revision)

    @classmethod
    def _build_pipeline_from_repo(
        cls, build_data: dict[str, Any], overrides: dict[str, Any]
    ) -> diffusers.Flux2KleinPipeline:  # type: ignore[reportAttributeAccessIssue]

        import diffusers  # type: ignore[reportMissingImports]
        import torch  # type: ignore[reportMissingImports]

        pipeline_cls = diffusers.Flux2KleinPipeline  # type: ignore[reportPrivateImportUsage]
        quantization_kwargs = cls._load_time_quantization_kwargs(build_data, overrides, pipeline_cls=pipeline_cls)
        return pipeline_cls.from_pretrained(  # type: ignore[reportAttributeAccessIssue]
            pretrained_model_name_or_path=build_data["base_repo_id"],
            revision=build_data["base_revision"],
            torch_dtype=torch.bfloat16,
            local_files_only=True,
            **overrides,
            **quantization_kwargs,
        )

    def is_prequantized(self) -> bool:
        repo_id, _ = self._model_repo_parameter.get_repo_revision()
        return self.is_prequantized_repo(repo_id)

    @classmethod
    def is_prequantized_repo(cls, repo_id: str) -> bool:
        return repo_id in QUANTIZED_FLUX_2_KLEIN_REPO_IDS
