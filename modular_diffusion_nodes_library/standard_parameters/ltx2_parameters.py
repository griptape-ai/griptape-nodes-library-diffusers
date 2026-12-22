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
    from diffusers.pipelines.ltx2.pipeline_ltx2 import LTX2Pipeline  # type: ignore[reportMissingImports]

logger = logging.getLogger("diffusers_nodes_library")


class LTX2PipelineParameters(ModularDiffusionPipelineTypePipelineParameters):
    _pipeline_cls_path = "diffusers.pipelines.ltx2.pipeline_ltx2:LTX2Pipeline"
    _component_slots: ClassVar[list[str]] = [
        "transformer",
        "vae",
        "text_encoder",
        "tokenizer",
        "scheduler",
    ]
    _load_time_quantizable_slots: ClassVar[frozenset[str]] = frozenset(
        {"transformer", "text_encoder", "connectors", "prompt_enhancer", "duration_head"}
    )
    _repo_ids: ClassVar[list[str]] = [
        "dg845/LTX-2.3-Diffusers",
        "dg845/LTX-2.3-Distilled-Diffusers",
        "Lightricks/LTX-2",
    ]

    @classmethod
    def supports_build_from_overrides_only(cls) -> bool:
        "We don't have support for overriding vocoder and audio vae, so we don't support building from overrides only."
        return False

    def __init__(self, node: BaseNode, *, list_all_models: bool = False):  # noqa: ARG002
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
    def build_data(cls, repo_id: str, revision: str) -> dict[str, Any]:
        return {
            "base_repo_id": repo_id,
            "base_revision": revision,
            "is_distilled": "distilled" in repo_id.lower(),
        }

    @classmethod
    def _build_pipeline_from_repo(cls, build_data: dict[str, Any], overrides: dict[str, Any]) -> LTX2Pipeline:
        import torch  # type: ignore[reportMissingImports]
        from diffusers.pipelines.ltx2.pipeline_ltx2 import LTX2Pipeline  # type: ignore[reportMissingImports]

        pipe = LTX2Pipeline.from_pretrained(
            pretrained_model_name_or_path=build_data["base_repo_id"],
            revision=build_data["base_revision"],
            torch_dtype=torch.bfloat16,
            local_files_only=True,
            **overrides,
            **cls._load_time_quantization_kwargs(build_data, overrides, pipeline_cls=LTX2Pipeline),
        )
        if torch.backends.mps.is_available():
            # The RoPE modules compute frequencies in float64 by default, which MPS does not support.
            # Both the transformer and the text connectors build their own RoPE.
            for root in (pipe.transformer, pipe.connectors):
                for module in root.modules():
                    if hasattr(module, "double_precision"):
                        module.double_precision = False
        return pipe
