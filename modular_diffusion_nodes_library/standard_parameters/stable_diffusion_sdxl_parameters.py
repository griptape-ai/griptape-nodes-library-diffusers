from __future__ import annotations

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


class StableDiffusionXLPipelineParameters(ModularDiffusionPipelineTypePipelineParameters):
    _pipeline_cls_path = "diffusers:StableDiffusionXLImg2ImgPipeline"
    _repo_ids: ClassVar[list[str]] = [
        "stabilityai/stable-diffusion-xl-base-1.0",
        "stabilityai/stable-diffusion-xl-refiner-1.0",
        "diffusers/stable-diffusion-xl-1.0-inpainting-0.1",
    ]
    _component_slots: ClassVar[list[str]] = [
        "unet",
        "vae",
        "text_encoder",
        "text_encoder_2",
        "tokenizer",
        "tokenizer_2",
        "scheduler",
    ]
    _load_time_quantizable_slots: ClassVar[frozenset[str]] = frozenset(
        {"unet", "text_encoder", "text_encoder_2", "image_encoder"}
    )

    text_conditioning_target_dim_key = "cross_attention_dim"

    @classmethod
    def text_conditioning_width(cls, resolve_config) -> int | None:
        text_encoder_width = cls._extract_text_conditioning_width(resolve_config("text_encoder"))
        text_encoder_2_width = cls._extract_text_conditioning_width(resolve_config("text_encoder_2"))
        if text_encoder_width is None or text_encoder_2_width is None:
            return None
        return text_encoder_width + text_encoder_2_width

    def __init__(self, node: BaseNode, *, list_all_models: bool = False):
        super().__init__(node)
        self._model_repo_parameter = ConnectableHuggingFaceRepoParameter(
            node,
            repo_ids=self._repo_ids,
            list_all_models=list_all_models,
        )

    def add_input_parameters(self) -> None:
        self._model_repo_parameter.add_input_parameters()

    def remove_input_parameters(self) -> None:
        self._model_repo_parameter.remove_input_parameters()

    @classmethod
    def pipeline_name(cls) -> str:
        return "StableDiffusionXLPipeline"

    def validate_before_node_run(self) -> list[Exception] | None:
        errors = self._model_repo_parameter.validate_before_node_run()
        return errors or None

    def get_build_data(self) -> dict[str, Any]:
        repo_id, revision = self._resolve_repo(self._model_repo_parameter)
        return self.build_data(repo_id, revision)

    @classmethod
    def build_data(cls, repo_id: str, revision: str) -> dict[str, Any]:
        return {"base_repo_id": repo_id, "revision": revision}

    @classmethod
    def _build_pipeline_from_repo(
        cls, build_data: dict[str, Any], overrides: dict[str, Any]
    ) -> diffusers.StableDiffusionXLImg2ImgPipeline:  # type: ignore[reportAttributeAccessIssue]
        import torch  # type: ignore[reportMissingImports]

        repo_id = build_data["base_repo_id"]
        pipeline_cls = cls.pipeline_cls()
        return pipeline_cls.from_pretrained(  # type: ignore[reportAttributeAccessIssue]
            pretrained_model_name_or_path=repo_id,
            revision=build_data["revision"],
            torch_dtype=torch.bfloat16,
            local_files_only=True,
            **overrides,
            **cls._load_time_quantization_kwargs(build_data, overrides, pipeline_cls=pipeline_cls),
        )
