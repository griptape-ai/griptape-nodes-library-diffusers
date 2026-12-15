from __future__ import annotations

from typing import ClassVar

from modular_diffusion_nodes_library.standard_parameters.flux_parameters import FluxPipelineParameters


class FluxFillPipelineParameters(FluxPipelineParameters):
    """FluxFillPipeline variant — only differs in model repo and pipeline class."""

    _pipeline_cls_path = "diffusers:FluxFillPipeline"
    _repo_ids: ClassVar[list[str]] = ["black-forest-labs/FLUX.1-Fill-dev"]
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
        {"transformer", "text_encoder", "text_encoder_2"}
    )
