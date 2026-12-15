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


class HunyuanVideo15ImageToVideoPipelineParameters(ModularDiffusionPipelineTypePipelineParameters):
    _pipeline_cls_path = "diffusers:HunyuanVideo15ImageToVideoPipeline"
    _repo_ids: ClassVar[list[str]] = [
        "hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_i2v",
        "hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_i2v_distilled",
        "hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-720p_i2v",
        "hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-720p_i2v_distilled",
        "hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_i2v_step_distilled",
    ]
    _component_slots: ClassVar[list[str]] = [
        "transformer",
        "vae",
        "text_encoder",
        "text_encoder_2",
        "tokenizer",
        "tokenizer_2",
        "scheduler",
    ]

    _load_time_quantizable_slots: ClassVar[frozenset[str]] = frozenset(
        {"transformer", "text_encoder", "text_encoder_2", "image_encoder"}
    )

    def __init__(self, node: BaseNode, *, list_all_models: bool = False):
        super().__init__(node)
        self._model_repo_parameter = ConnectableHuggingFaceRepoParameter(
            node,
            repo_ids=self._repo_ids,
            parameter_name="model",
            list_all_models=list_all_models,
        )

    @classmethod
    def supports_build_from_overrides_only(cls) -> bool:
        # HunyuanVideo15ImageToVideoPipeline requires `guider`, `image_encoder`, and
        # `feature_extractor` components that are not in ALLOWED_COMPONENT_SLOTS, so it
        # cannot be built from component overrides alone.
        return False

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
        # HunyuanVideo 1.5 I2V includes a Qwen2.5-VL-7B text encoder, a SiglipVisionModel
        # image encoder, plus the video transformer — total weights exceed 20 GB in
        # bfloat16. Using device_map lets accelerate stream each layer directly to the
        # right device during loading so we never materialise the full model on CPU RAM.
        return True

    @classmethod
    def _build_pipeline_from_repo(
        cls, build_data: dict[str, Any], overrides: dict[str, Any]
    ) -> diffusers.HunyuanVideo15ImageToVideoPipeline:  # type: ignore[reportAttributeAccessIssue]
        import diffusers  # type: ignore[reportMissingImports]
        import torch  # type: ignore[reportMissingImports]

        repo_id = build_data["base_repo_id"]
        pipeline_cls = diffusers.HunyuanVideo15ImageToVideoPipeline  # type: ignore[reportPrivateImportUsage]
        quantization_kwargs = cls._load_time_quantization_kwargs(build_data, overrides, pipeline_cls=pipeline_cls)
        load_kwargs: dict[str, Any] = {}
        if not quantization_kwargs:
            # int8/fp8 quantizing at load replaces the device map; int4 keeps it (see `_load_time_quantization_kwargs`).
            load_kwargs["device_map"] = "balanced"
        return pipeline_cls.from_pretrained(  # type: ignore[reportAttributeAccessIssue]
            pretrained_model_name_or_path=repo_id,
            revision=build_data["revision"],
            torch_dtype=torch.bfloat16,
            local_files_only=True,
            **load_kwargs,
            **overrides,
            **quantization_kwargs,
        )
