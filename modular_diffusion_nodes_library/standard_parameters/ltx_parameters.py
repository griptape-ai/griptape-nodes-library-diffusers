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
    import diffusers

logger = logging.getLogger("modular_diffusers_nodes_library")


LTX_REPO_IDS = [
    "Lightricks/LTX-Video-0.9.8-13B-distilled",
    "Lightricks/LTX-Video-0.9.7-distilled",
    "Lightricks/LTX-Video-0.9.7-dev",
    "Lightricks/LTX-Video",
]


class LTXPipelineParameters(ModularDiffusionPipelineTypePipelineParameters):
    _pipeline_cls_path = "diffusers:LTXPipeline"
    _repo_ids: ClassVar[list[str]] = LTX_REPO_IDS
    _component_slots: ClassVar[list[str]] = [
        "transformer",
        "vae",
        "text_encoder",
        "tokenizer",
        "scheduler",
    ]
    _load_time_quantizable_slots: ClassVar[frozenset[str]] = frozenset({"transformer", "text_encoder"})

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
    def _build_pipeline_from_repo(cls, build_data: dict[str, Any], overrides: dict[str, Any]) -> diffusers.LTXPipeline:  # type: ignore[reportAttributeAccessIssue]
        import torch  # type: ignore[reportMissingImports]

        pipeline_cls = cls.pipeline_cls()
        pipeline = pipeline_cls.from_pretrained(  # type: ignore[reportAttributeAccessIssue]
            build_data["base_repo_id"],
            revision=build_data["base_revision"],
            torch_dtype=torch.bfloat16,
            **overrides,
            **cls._load_time_quantization_kwargs(build_data, overrides, pipeline_cls=pipeline_cls),
        )
        pipeline.vae.use_framewise_decoding = True
        return pipeline  # type: ignore[reportReturnType]
