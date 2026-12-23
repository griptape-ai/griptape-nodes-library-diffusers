"""Pin what the Estimate Workflow Memory CLI reads from every shipped workflow.

That is every template in `workflows/templates` and every preconfigured workflow in
`preconfigured_workflows`, keyed `preconfigured/<name>`. Each has one row: the estimate targets its
graph wires up, none when no generation in it starts from a noise node, or the error it must stop
with. A workflow without a row fails, so adding or rewiring one cannot silently change what the CLI
supports.

Expected values describe the template's graph (builder settings and connections). They are not
taken from the pipeline value saved on its nodes, which records the last run and can be stale.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pytest

from modular_diffusion_nodes_library.tools import workflow_extraction
from tests.workflows.workflow_configs import get_workflow_paths

LIBRARY_ROOT = Path(__file__).parents[1]
TEMPLATE_PATHS = {Path(path).stem: Path(path) for path in get_workflow_paths()} | {
    f"preconfigured/{path.stem}": path
    for path in sorted((LIBRARY_ROOT / "preconfigured_workflows").glob("*.py"))
    if not path.name.startswith("__")
}


@dataclass(frozen=True, order=True)
class EstimateTarget:
    """One generation: the pipeline wired into it and the size of the noise node its latent starts from.

    `num_frames` is the value saved on the noise node; image pipelines ignore it.
    `runtime_lora_steps` holds the LoRA count of each Apply Runtime LoRA node on the pipeline's way in.
    """

    pipeline_name: str
    model: str
    width: int | None
    height: int | None
    num_frames: int | None
    controlnets: tuple[str, ...] = ()
    overrides: tuple[str, ...] = ()
    fused_loras: int = 0
    runtime_lora_steps: tuple[int, ...] = ()
    memory_optimization_strategy: str = "Automatic"
    cpu_offload_strategy: str = "None"
    quantization_mode: str = "None"


@dataclass(frozen=True)
class TemplateRow:
    """What a workflow yields. No targets and no error means no generation in it starts from a noise node."""

    targets: tuple[EstimateTarget, ...] = ()
    error: str | None = None


FLUX_CONTROLNET = "Shakker-Labs/FLUX.1-dev-ControlNet-Union-Pro-2.0"
WIRED_FROM_A_RUN_TIME_NODE = "'provider' is wired from node 'Get Dictionary Value by Key'"
FLUX_TEXT_ENCODERS = ("text_encoder", "text_encoder_2")
Z_IMAGE = EstimateTarget("ZImagePipeline", "Tongyi-MAI/Z-Image-Turbo", 1024, 1024, 41)
FLUX3 = EstimateTarget("Flux3DistilledModularPipeline", "black-forest-labs/flux-3-image-klein", 1024, 1024, 41)
LTX_DISTILLED = "dg845/LTX-2.3-Distilled-Diffusers"
WAN_ANIMATE = EstimateTarget(
    "WanAnimatePipeline",
    "Wan-AI/Wan2.2-Animate-14B-Diffusers",
    576,
    1024,
    121,
    memory_optimization_strategy="Manual",
)

TEMPLATE_ROWS: dict[str, TemplateRow] = {
    "CleanPlateInpainting": TemplateRow(),
    "ControlnetInpainting": TemplateRow(),
    "ControlnetText2Image": TemplateRow(
        targets=(
            EstimateTarget(
                "FluxPipeline",
                "black-forest-labs/FLUX.1-dev",
                1024,
                1024,
                41,
                controlnets=(FLUX_CONTROLNET, FLUX_CONTROLNET),
                overrides=FLUX_TEXT_ENCODERS,
            ),
        ),
    ),
    "CustomPipelineText2Image": TemplateRow(
        targets=(
            EstimateTarget(
                "Flux2KleinPipeline",
                "",
                1024,
                1024,
                41,
                overrides=("scheduler", "text_encoder", "tokenizer", "transformer", "vae"),
            ),
        ),
    ),
    "Faceswap-LTX2_5Ripple": TemplateRow(
        targets=(
            EstimateTarget(
                "LTX2Pipeline",
                "Lightricks/LTX-2.5-Diffusers",
                1024,
                576,
                57,
                overrides=("transformer",),
                runtime_lora_steps=(1,),
                memory_optimization_strategy="Manual",
                cpu_offload_strategy="Model",
                quantization_mode="int4",
            ),
        ),
    ),
    "FirstAndLastFrameImage2Video": TemplateRow(
        targets=(EstimateTarget("WanImageToVideoPipeline", "Wan-AI/Wan2.2-I2V-A14B-Diffusers", 1280, 720, 81),),
    ),
    "Flux2KleinGuidedInpainting": TemplateRow(),
    "Flux3LayoutControlImageBasedEditing": TemplateRow(targets=(FLUX3,)),
    "Flux3LayoutControlText2Image": TemplateRow(
        targets=(
            EstimateTarget(
                FLUX3.pipeline_name,
                FLUX3.model,
                1024,
                1024,
                41,
                memory_optimization_strategy="Manual",
            ),
        ),
    ),
    "FluxKontextImageEdit": TemplateRow(
        targets=(
            EstimateTarget(
                "FluxKontextPipeline",
                "black-forest-labs/FLUX.1-Kontext-dev",
                1024,
                1024,
                41,
                overrides=FLUX_TEXT_ENCODERS,
            ),
        ),
    ),
    "FluxKontextInpainting": TemplateRow(),
    "Image2Image": TemplateRow(),
    "Inpainting": TemplateRow(),
    "LTX2-HDR-Text2Video-Upsample-Two-Stage": TemplateRow(
        targets=(
            EstimateTarget("LTX2Pipeline", LTX_DISTILLED, 768, 512, 121),
            EstimateTarget("LTX2Pipeline", LTX_DISTILLED, 1536, 1024, 121, runtime_lora_steps=(1,)),
        ),
    ),
    "LTX2-IC-LoRA": TemplateRow(
        targets=(EstimateTarget("LTX2Pipeline", LTX_DISTILLED, 1536, 1024, 121, runtime_lora_steps=(1,)),),
    ),
    "LatentCompositionWithMaskedDenoising": TemplateRow(),
    "LoRAText2Image": TemplateRow(
        targets=(EstimateTarget(Z_IMAGE.pipeline_name, Z_IMAGE.model, 1024, 1024, 41, fused_loras=2),),
    ),
    "Minimax-H3-Ref2va": TemplateRow(
        targets=(EstimateTarget("MiniMaxH3Ref2VAModularPipeline", "MiniMaxAI/MiniMax-H3", 512, 512, 124),),
    ),
    "Multi-ViewPromptBatcher": TemplateRow(
        targets=(
            EstimateTarget(
                "QwenImageEditPipeline",
                "Qwen/Qwen-Image-Edit",
                1024,
                1024,
                41,
                memory_optimization_strategy="Manual",
                cpu_offload_strategy="Sequential",
            ),
        ),
    ),
    "MultistageText2Image": TemplateRow(targets=(Z_IMAGE,)),
    "QwenImage21Panorama": TemplateRow(
        targets=(EstimateTarget("QwenImage21Pipeline", "Qwen/Qwen-Image-2.1", 3072, 1536, 41),),
    ),
    "SavePipelineConfig": TemplateRow(
        error="its pipeline passes through node 'Load Pipeline' of unsupported type 'LoadPipelineNode'"
    ),
    "SuccessFailure": TemplateRow(
        targets=(
            Z_IMAGE,
            EstimateTarget(
                Z_IMAGE.pipeline_name,
                Z_IMAGE.model,
                1024,
                1024,
                41,
                memory_optimization_strategy="Manual",
                cpu_offload_strategy="Sequential",
                quantization_mode="int4",
            ),
        ),
    ),
    "Text2Image": TemplateRow(targets=(Z_IMAGE,)),
    "VideoInpaintingAndOutpaintingWANVace": TemplateRow(
        targets=(EstimateTarget("WanVACEPipeline", "Wan-AI/Wan2.1-VACE-1.3B-diffusers", 1280, 1280, 81),),
    ),
    "WanAnimate": TemplateRow(targets=(WAN_ANIMATE,)),
    "WanAnimate2": TemplateRow(
        targets=(
            EstimateTarget(
                "WanAnimate2Pipeline",
                "Wan-AI/Wan2.2-Animate-2-14B-Distilled-Diffusers",
                432,
                768,
                81,
                memory_optimization_strategy="Manual",
            ),
        ),
    ),
    "WanReplace": TemplateRow(targets=(WAN_ANIMATE,)),
    "WireRemoval-VideoInpainting": TemplateRow(
        targets=(EstimateTarget("WanVACEPipeline", "Wan-AI/Wan2.1-VACE-1.3B-diffusers", 1088, 1088, 49),),
    ),
    # Preconfigured workflows run inside an outer workflow, which passes their pipeline in through
    # Start Flow, so their pipeline is only known when they run.
    "preconfigured/Image2Image": TemplateRow(),
    "preconfigured/Inpainting": TemplateRow(),
    "preconfigured/Text2Image": TemplateRow(error=WIRED_FROM_A_RUN_TIME_NODE),
    "preconfigured/firstlastframetext2video": TemplateRow(error=WIRED_FROM_A_RUN_TIME_NODE),
    "preconfigured/text2video": TemplateRow(error=WIRED_FROM_A_RUN_TIME_NODE),
}


def _rows(kind: str) -> list[str]:
    kinds = {
        "targets": lambda row: bool(row.targets),
        "error": lambda row: row.error is not None,
        "rejected": lambda row: not row.targets and row.error is None,
    }
    return sorted(name for name, row in TEMPLATE_ROWS.items() if kinds[kind](row))


def _observed_target(target: workflow_extraction.WorkflowEstimateTarget) -> EstimateTarget:
    artifact = target.artifact
    build_data = artifact.build_data
    optimization = artifact.optimization_kwargs
    controlnets = getattr(artifact, "controlnet_models", [])
    return EstimateTarget(
        pipeline_name=artifact.pipeline_name,
        model=build_data.get("base_repo_id") or build_data.get("repo_id") or "",
        width=target.dimensions.width,
        height=target.dimensions.height,
        num_frames=target.dimensions.num_frames,
        controlnets=tuple(controlnets),
        overrides=tuple(sorted(build_data.get("_component_overrides", {}))),
        fused_loras=len(artifact.loras),
        runtime_lora_steps=tuple(len(step.metadata["loras"]) for step in artifact.runtime_adapter_steps()),
        memory_optimization_strategy=optimization["memory_optimization_strategy"],
        cpu_offload_strategy=optimization["cpu_offload_strategy"],
        quantization_mode=optimization["quantization_mode"],
    )


def test_every_template_has_a_row() -> None:
    assert set(TEMPLATE_ROWS) == set(TEMPLATE_PATHS)


@pytest.mark.parametrize("name", _rows("targets"))
def test_template_estimate_targets(name: str) -> None:
    extracted = workflow_extraction.extract_workflow(TEMPLATE_PATHS[name])

    observed = sorted(_observed_target(target) for target in extracted.targets)
    assert observed == sorted(TEMPLATE_ROWS[name].targets)


@pytest.mark.parametrize("name", _rows("rejected"))
def test_template_without_a_traceable_latent_is_rejected(name: str) -> None:
    with pytest.raises(workflow_extraction.WorkflowExtractionError, match="no Generate Latent or Estimate"):
        workflow_extraction.extract_workflow(TEMPLATE_PATHS[name])


@pytest.mark.parametrize("name", _rows("error"))
def test_workflow_that_cannot_be_estimated_says_why(name: str) -> None:
    error = TEMPLATE_ROWS[name].error
    assert error is not None

    with pytest.raises(workflow_extraction.WorkflowExtractionError, match=re.escape(error)):
        workflow_extraction.extract_workflow(TEMPLATE_PATHS[name])
