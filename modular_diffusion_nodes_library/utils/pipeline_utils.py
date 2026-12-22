from __future__ import annotations

import contextlib
import gc
import logging
from collections.abc import Collection, Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

from modular_diffusion_nodes_library.component_loading.load_time_quantization import quantize_loaded_component
from modular_diffusion_nodes_library.pipeline_persistence.baked_file_overrides import (
    is_gguf_quantizer_component,
    iter_pipe_components,
    quantization_method,
)
from modular_diffusion_nodes_library.utils.torch_utils import (
    get_best_device,
    get_free_cuda_memory,
    get_max_memory_footprint,
    get_total_memory_footprint,
    should_enable_attention_slicing,
    to_human_readable_size,
)

if TYPE_CHECKING:
    import torch  # type: ignore[reportMissingImports]
    from diffusers.modular_pipelines.modular_pipeline import ModularPipeline  # type: ignore[reportMissingImports]
    from diffusers.pipelines.pipeline_utils import DiffusionPipeline  # type: ignore[reportMissingImports]

logger = logging.getLogger("modular_diffusers_nodes_library")

# Best guess for memory optimization with 20% headroom
# https://huggingface.co/docs/accelerate/en/usage_guides/model_size_estimator#caveats-with-this-calculator
MEMORY_HEADROOM_FACTOR = 1.2


def _remove_pipeline_hooks(pipe: DiffusionPipeline) -> None:
    """Detach diffusers/accelerate hooks that can keep pipeline modules strongly referenced."""
    if not hasattr(pipe, "remove_all_hooks"):
        return

    with contextlib.suppress(AttributeError, NotImplementedError, RuntimeError, TypeError, ValueError):
        pipe.remove_all_hooks()  # type: ignore[reportAttributeAccessIssue]

    # Offload-related bookkeeping can hold references through hook objects.
    for attr_name in ("_all_hooks", "final_offload_hook", "_offload_gpu_id", "_offload_device", "hf_device_map"):
        if hasattr(pipe, attr_name):
            setattr(pipe, attr_name, None)


def detect_offload_method(pipe: DiffusionPipeline, components: dict[str, Any] | None = None) -> str | None:
    """Detect which CPU offload strategy is active on a pipeline.

    Returns 'sequential', 'model', or None.
    """
    if components is None:
        components = pipe.components
    for _name, component in components.items():
        if component is None or not hasattr(component, "_hf_hook"):
            continue
        hook_class_name = type(component._hf_hook).__name__
        if hook_class_name == "AlignDevicesHook":
            return "sequential"
        if hook_class_name == "CpuOffload":
            return "model"
    return None


def move_components_to_mapped_devices(pipe: Any, component_names: list[str]) -> None:
    """Move passed-in components to the device the pipeline's device_map assigned them.

    `from_pretrained(device_map="balanced")` assigns a passed-in component a device in
    `hf_device_map` but leaves it on the device it was loaded on.
    """
    import torch  # type: ignore[reportMissingImports]

    device_map = getattr(pipe, "hf_device_map", None)
    if not isinstance(device_map, dict):
        return
    # `optimize_diffusion_pipeline` resets this map and places the pipeline itself.
    if device_map_left_components_on_cpu(pipe):
        return

    for name in component_names:
        component = getattr(pipe, name, None)
        device = device_map.get(name)
        if device is None or not isinstance(component, torch.nn.Module):
            continue
        component.to(device)


def device_map_left_components_on_cpu(pipe: Any) -> bool:
    """Return True if a device_map pipeline has components the map kept off the accelerator.

    `device_map="balanced"` assigns a component the CPU when the GPU has no room for it, and a
    pipeline built from component overrides alone has no device map, so its components stay
    where they were loaded. Either way the weights sit on the CPU while the inputs go to the GPU.
    A pipeline without `enable_model_cpu_offload` (a ModularPipeline) has no other placement to
    fall back to, so it never counts.
    """
    if not hasattr(pipe, "enable_model_cpu_offload"):
        return False

    device_map = getattr(pipe, "hf_device_map", None)
    if not isinstance(device_map, dict):
        return True

    return any(str(device) in ("cpu", "disk") for device in device_map.values())


def has_bitsandbytes_component(pipe: Any) -> bool:
    """Return True if any component of `pipe` holds bitsandbytes-quantized weights."""
    return any(quantization_method(component) == "bitsandbytes" for _, component in iter_pipe_components(pipe))


def apply_vae_memory_options(vae: Any | None, *, slicing: bool, tiling: bool) -> None:
    if vae is None:
        return
    if slicing and hasattr(vae, "use_slicing") and hasattr(vae, "enable_slicing"):
        logger.info("Enabling vae slicing")
        vae.enable_slicing()
    if tiling and hasattr(vae, "use_tiling") and hasattr(vae, "enable_tiling"):
        logger.info("Enabling vae tiling")
        vae.enable_tiling()
    if tiling and hasattr(vae, "use_framewise_decoding"):
        logger.info("Enabling vae framewise decoding")
        vae.use_framewise_decoding = True
    if tiling and hasattr(vae, "use_framewise_encoding"):
        logger.info("Enabling vae framewise encoding")
        vae.use_framewise_encoding = True


def _create_quantized_pipe_variant(
    source_pipe: DiffusionPipeline,
    target_class: type[DiffusionPipeline],
) -> DiffusionPipeline:
    """Build a variant without casting quantized components to another dtype (from_pipe minus its dtype cast)."""
    from diffusers.models.modeling_utils import ModelMixin  # type: ignore[reportMissingImports]

    expected_modules, optional_parameters = target_class._get_signature_keys(target_class)
    component_types = target_class._get_signature_types()
    components = {
        name: component
        for name, component in source_pipe.components.items()
        if name in expected_modules
        and (not isinstance(component, ModelMixin) or type(component) in component_types[name])
    }

    # Preserve optional init args (including ones stashed under a private name) and the config the target doesn't consume.
    original_config = dict(source_pipe.config)
    parameters = {name: value for name, value in original_config.items() if name in optional_parameters}
    for name in optional_parameters - parameters.keys():
        if f"_{name}" in original_config:
            parameters[name] = original_config.pop(f"_{name}")

    new_pipe = target_class(**components, **parameters)
    new_pipe.register_to_config(
        **{
            f"{'' if name.startswith('_') else '_'}{name}": value
            for name, value in original_config.items()
            if name not in components and name not in parameters
        }
    )
    return new_pipe


def _apply_cpu_offload(pipe: DiffusionPipeline, offload_method: str | None, offload_device: Any = None) -> None:
    if offload_method is None:
        return
    offload_kwargs = {"device": offload_device} if offload_device is not None else {}
    if offload_method == "sequential" and hasattr(pipe, "enable_sequential_cpu_offload"):
        pipe.enable_sequential_cpu_offload(**offload_kwargs)
    elif offload_method == "model" and hasattr(pipe, "enable_model_cpu_offload"):
        pipe.enable_model_cpu_offload(**offload_kwargs)


@contextmanager
def suspend_cpu_offload(pipe: DiffusionPipeline) -> Iterator[None]:
    """Remove CPU offload hooks for the body, then re-apply the same offload.

    Layers added while sequential offload is active (LoRA) are created on meta with no storage.
    """
    offload_method = detect_offload_method(pipe)
    if offload_method is None:
        yield
        return

    offload_device = getattr(pipe, "_offload_device", None)
    if not hasattr(pipe, "remove_all_hooks"):
        msg = (
            "Attempted to suspend CPU offload. "
            f"Failed because offload is active ({offload_method}) and the pipeline has no remove_all_hooks."
        )
        raise ValueError(msg)

    pipe.remove_all_hooks()
    try:
        yield
    finally:
        _apply_cpu_offload(pipe, offload_method, offload_device)


def find_meta_weight_slots(pipe: DiffusionPipeline) -> list[str]:
    """Move each component to CPU and return the slots whose weights are still on meta."""
    meta_slots: list[str] = []
    for name, component in iter_pipe_components(pipe):
        if component is None or not hasattr(component, "to"):
            continue
        try:
            component.to("cpu")
        except NotImplementedError as exc:
            if "meta tensor" in str(exc).lower():
                meta_slots.append(name)
                continue
            raise
        if any(param.device.type == "meta" for param in component.parameters()):
            meta_slots.append(name)
    return meta_slots


@contextmanager
def prepare_pipeline_for_baked_save(pipe: DiffusionPipeline) -> Iterator[None]:
    """Temporarily materialize weights for ``save_pretrained``, then restore CPU offload.

    Sequential offload stores real weights on the hook and leaves parameters on ``meta``.
    ``remove_all_hooks`` copies them back. Only sequential/model offload is touched.

    A failed restore is logged, not raised, so a completed bake is still installed. The caller
    owns the cached pipeline and can tell by comparing ``detect_offload_method`` before and after.
    """
    offload_method = detect_offload_method(pipe)
    if offload_method is None:
        yield
        return

    offload_device = getattr(pipe, "_offload_device", None)
    if not hasattr(pipe, "remove_all_hooks"):
        msg = (
            "Attempted Full Pipeline save. Failed because CPU offload is active "
            f"({offload_method}) and the pipeline has no remove_all_hooks."
        )
        raise ValueError(msg)

    try:
        logger.info("Preparing pipeline for bake: removing %s CPU offload hooks", offload_method)
        # Layerwise casting is installed before CPU offload in optimize_diffusion_pipeline,
        # so the saved forward is the layerwise wrapper and this does not remove it.
        pipe.remove_all_hooks()

        meta_slots = find_meta_weight_slots(pipe)
        if meta_slots:
            slots = ", ".join(sorted(meta_slots))
            msg = (
                "Attempted Full Pipeline save. Failed because pipeline slots still have meta weights "
                f"({slots}). Sequential or model CPU offload can leave weights unmaterialized. "
                "Set CPU offload to None and rebuild the pipeline, or use Config Only."
            )
            raise ValueError(msg)
        yield
    finally:
        logger.info("Restoring %s CPU offload after bake", offload_method)
        try:
            _apply_cpu_offload(pipe, offload_method, offload_device)
        except Exception:
            # Weights are back on the module, but the offload hook is gone.
            logger.exception("Failed to restore %s CPU offload after bake.", offload_method)


def create_pipe_variant(
    source_pipe: DiffusionPipeline,
    target_class: type[DiffusionPipeline],
    torch_dtype: torch.dtype | None = None,
) -> DiffusionPipeline:
    """Create a pipeline variant via from_pipe, preserving offload strategy.

    Detects the offload method on source_pipe, creates the target pipeline
    via target_class.from_pipe(), and re-applies the same offload to it.
    The offload device is propagated from the source pipeline.
    """
    source_components = source_pipe.components
    offload_method = detect_offload_method(source_pipe, source_components)
    offload_device = getattr(source_pipe, "_offload_device", None)

    has_quantized_components = any(
        getattr(component, "is_quantized", False) for component in source_components.values() if component is not None
    )
    if has_quantized_components:
        new_pipe = _create_quantized_pipe_variant(source_pipe, target_class)
    else:
        new_pipe = target_class.from_pipe(source_pipe, torch_dtype=torch_dtype)
    _apply_cpu_offload(new_pipe, offload_method, offload_device)
    return new_pipe


def get_pipeline_component_names(pipe: DiffusionPipeline) -> list[str]:
    """Get component names dynamically from pipeline."""
    component_names = []

    for attr_name in dir(pipe):
        if not attr_name.startswith("_"):
            try:
                attr = getattr(pipe, attr_name)
                if hasattr(attr, "to") and callable(attr.to) and hasattr(attr, "parameters"):
                    component_names.append(attr_name)
            except Exception:
                logger.debug("Error accessing attribute %s of pipeline: %s", attr_name, pipe)
                continue

    if not component_names:
        logger.warning("Could not determine pipeline component names dynamically, using defaults.")
        component_names = ["vae", "text_encoder", "text_encoder_2", "transformer", "controlnet"]

    logger.debug("Detected pipeline components: %s", component_names)
    return component_names


def _check_cuda_memory_sufficient(
    pipe: DiffusionPipeline,
) -> bool:
    """Check if CUDA device has sufficient memory for the pipeline."""
    model_memory = MEMORY_HEADROOM_FACTOR * get_total_memory_footprint(pipe, get_pipeline_component_names(pipe))
    return model_memory <= get_free_cuda_memory()


def _check_mps_memory_sufficient(
    pipe: DiffusionPipeline,
) -> bool:
    """Check if MPS device has sufficient memory for the pipeline."""
    import torch  # type: ignore[reportMissingImports]

    model_memory = get_total_memory_footprint(pipe, get_pipeline_component_names(pipe))
    recommended_max_memory = torch.mps.recommended_max_memory()
    free_memory = recommended_max_memory - torch.mps.current_allocated_memory()
    return model_memory <= free_memory


def _log_memory_info(
    pipe: DiffusionPipeline,
    device: torch.device,
) -> None:
    """Log memory information for the device."""
    import torch  # type: ignore[reportMissingImports]

    model_memory = MEMORY_HEADROOM_FACTOR * get_total_memory_footprint(pipe, get_pipeline_component_names(pipe))

    if device.type == "cuda":
        total_memory = torch.cuda.get_device_properties(device).total_memory
        free_memory = total_memory - torch.cuda.memory_allocated(device)
        logger.info("Total memory on %s: %s", device, to_human_readable_size(total_memory))
        logger.info("Free memory on %s: %s", device, to_human_readable_size(free_memory))
    elif device.type == "mps":
        recommended_max_memory = torch.mps.recommended_max_memory()
        free_memory = recommended_max_memory - torch.mps.current_allocated_memory()
        logger.info("Recommended max memory on %s: %s", device, to_human_readable_size(recommended_max_memory))
        logger.info("Free memory on %s: %s", device, to_human_readable_size(free_memory))

    logger.info("Require memory for diffusion pipeline: %s", to_human_readable_size(model_memory))


def _quantize_diffusion_pipeline(
    pipe: DiffusionPipeline,
    quantization_mode: str,
    device: torch.device,
    skip_components: Collection[str] = (),
) -> None:
    """Uses torchao to quantize the pipeline components, except those in `skip_components`."""
    logger.info("Applying quantization: %s", quantization_mode)
    _log_memory_info(pipe, device)

    component_names = get_pipeline_component_names(pipe)
    logger.debug("Quantizing components: %s", component_names)
    for name in component_names:
        if name in skip_components:
            logger.info(
                "Component %s is excluded from quantization (already quantized on disk or at load); skipping", name
            )
            continue
        component = getattr(pipe, name, None)
        if component is not None:
            logger.debug("Quantizing %s with %s", name, quantization_mode)
            quantize_loaded_component(component, quantization_mode)
            logger.debug("Quantizing completed for %s.", name)
    logger.info("Quantization complete.")


def _automatic_optimize_diffusion_pipeline(  # noqa: C901 PLR0911 PLR0912 PLR0915
    pipe: DiffusionPipeline,
    device: torch.device,
    *,
    is_prequantized: bool = False,
    supports_layerwise_casting: bool = True,
    requires_device_map: bool = False,
    manages_runtime_optimisation: bool = False,
) -> None:
    """Optimize pipeline memory footprint with incremental VRAM checking."""
    import torch  # type: ignore[reportMissingImports]

    if device.type == "cuda":
        _log_memory_info(pipe, device)

        if hasattr(pipe, "enable_attention_slicing") and should_enable_attention_slicing(device):
            logger.info("Enabling attention slicing")
            pipe.enable_attention_slicing()

        apply_vae_memory_options(getattr(pipe, "vae", None), slicing=True, tiling=True)

        # Pipelines loaded with device_map already have device placement handled.
        # Skip .to(device) and CPU offload strategies as they're incompatible.
        if requires_device_map or manages_runtime_optimisation:
            logger.info("Pipeline loaded with device_map, skipping device placement optimizations")
            return

        if _check_cuda_memory_sufficient(pipe):
            logger.info("Sufficient memory. Moving pipeline to %s", device)
            pipe.to(device)
            return

        if is_prequantized:
            logger.info("Pipeline is pre-quantized; skipping fp8 layerwise casting for transformer")
        elif not supports_layerwise_casting:
            logger.info("Pipeline does not support layerwise casting; skipping fp8 layerwise casting for transformer")
        elif not hasattr(pipe, "transformer"):
            logger.info("Pipeline has no transformer (e.g. UNet-based); skipping layerwise casting")
        else:
            logger.warning("Insufficient memory. Enabling fp8 layerwise caching for transformer")
            pipe.transformer.enable_layerwise_casting(
                storage_dtype=torch.float8_e4m3fn,
                compute_dtype=torch.bfloat16,
            )
            _log_memory_info(pipe, device)
            if _check_cuda_memory_sufficient(pipe):
                logger.info("Sufficient memory after fp8 optimization. Moving pipeline to %s", device)
                pipe.to(device)
                return

        logger.info("Insufficient memory. Trying model offloading techniques.")
        free_cuda_memory = torch.cuda.mem_get_info()[0]
        max_memory_footprint_with_headroom = MEMORY_HEADROOM_FACTOR * get_max_memory_footprint(
            pipe, get_pipeline_component_names(pipe)
        )
        logger.info("Free CUDA memory: %s", to_human_readable_size(free_cuda_memory))
        logger.info(
            "Pipeline estimated max memory footprint: %s",
            to_human_readable_size(max_memory_footprint_with_headroom),
        )
        if max_memory_footprint_with_headroom < free_cuda_memory and hasattr(pipe, "enable_model_cpu_offload"):
            logger.info("Enabling model cpu offload")
            pipe.enable_model_cpu_offload()
            _log_memory_info(pipe, device)
            if _check_cuda_memory_sufficient(pipe):
                logger.info("Sufficient memory after model cpu offload")
                return
        elif hasattr(pipe, "enable_sequential_cpu_offload"):
            _raise_if_gguf_with_sequential_offload(pipe)
            logger.info("Enabling sequential cpu offload")
            pipe.enable_sequential_cpu_offload()
            _log_memory_info(pipe, device)
            if _check_cuda_memory_sufficient(pipe):
                logger.info("Sufficient memory after sequential cpu offload")
                return

        # Final check after all optimizations
        if not _check_cuda_memory_sufficient(pipe):
            logger.warning("Memory may still be insufficient after all optimizations, but will try anyway")

        # Intentionally not calling pipe.to(device) here because sequential_cpu_offload
        # manages device placement automatically

    elif device.type == "mps":
        _log_memory_info(pipe, device)

        # Pipelines loaded with device_map already have device placement handled.
        if requires_device_map or manages_runtime_optimisation:
            logger.info("Pipeline loaded with device_map, skipping device placement optimizations")
            return

        if _check_mps_memory_sufficient(pipe):
            logger.info("Sufficient memory on %s for Pipeline.", device)
            logger.info("Moving pipeline to %s", device)
            pipe.to(device)
            return

        logger.warning("Insufficient memory on %s for Pipeline.", device)
        apply_vae_memory_options(getattr(pipe, "vae", None), slicing=True, tiling=False)

        # Final check after VAE slicing
        if not _check_mps_memory_sufficient(pipe):
            logger.warning("Memory may still be insufficient after optimizations, but will try anyway")

        # Intentionally not calling pipe.to(device) here when memory is insufficient
        # to avoid potential OOM errors
    return


def _raise_if_gguf_with_sequential_offload(pipe: DiffusionPipeline) -> None:
    """Sequential offload cannot move GGUF-quantized modules, so refuse before its hooks are installed."""
    gguf_slots = sorted(
        name for name, component in iter_pipe_components(pipe) if is_gguf_quantizer_component(component)
    )
    if not gguf_slots:
        return

    slots = ", ".join(gguf_slots)
    msg = (
        "Attempted to enable Sequential CPU offload. "
        f"Failed because GGUF weights are loaded in ({slots}) and sequential offload cannot move "
        "GGUF-quantized modules. Set CPU Offload to 'Model' or 'None' instead, or load those "
        "components as unquantized weights."
    )
    raise ValueError(msg)


def _manual_optimize_diffusion_pipeline(  # noqa: C901 PLR0912 PLR0913
    pipe: DiffusionPipeline,
    device: torch.device,
    *,
    attention_slicing: bool,
    vae_slicing: bool,
    vae_tiling: bool,
    transformer_layerwise_casting: bool,
    cpu_offload_strategy: str,
    quantization_mode: str,
    is_prequantized: bool = False,
    supports_layerwise_casting: bool = True,
    requires_device_map: bool = False,
    skip_quantization_components: Collection[str] = (),
    manages_runtime_optimisation: bool = False,
) -> None:
    import torch  # type: ignore[reportMissingImports]

    if quantization_mode != "None":
        if manages_runtime_optimisation:
            logger.info("Pipeline loader owns weights; skipping post-load quantisation")
        elif is_prequantized:
            logger.info("Pipeline is pre-quantized; skipping quantization step")
        else:
            _quantize_diffusion_pipeline(pipe, quantization_mode, device, skip_quantization_components)
    if attention_slicing and hasattr(pipe, "enable_attention_slicing"):
        logger.info("Enabling attention slicing")
        pipe.enable_attention_slicing()
    apply_vae_memory_options(getattr(pipe, "vae", None), slicing=vae_slicing, tiling=vae_tiling)
    if transformer_layerwise_casting and hasattr(pipe, "transformer"):
        if manages_runtime_optimisation:
            logger.info("Pipeline loader owns weights; skipping fp8 layerwise casting")
        elif is_prequantized:
            logger.info("Pipeline is pre-quantized; skipping fp8 layerwise casting for transformer")
        elif not supports_layerwise_casting:
            logger.info("Pipeline does not support layerwise casting; skipping fp8 layerwise casting for transformer")
        else:
            logger.info("Enabling fp8 layerwise casting for transformer")
            pipe.transformer.enable_layerwise_casting(
                storage_dtype=torch.float8_e4m3fn,
                compute_dtype=torch.bfloat16,
            )

    # Pipelines loaded with device_map already have device placement handled.
    # Skip .to(device) and CPU offload strategies as they're incompatible.
    if requires_device_map or manages_runtime_optimisation:
        logger.info("Pipeline loaded with device_map, skipping device placement optimizations")
        return

    if cpu_offload_strategy == "Sequential" and has_bitsandbytes_component(pipe):
        # bitsandbytes weights can't be moved by accelerate's sequential hooks, fallback to model offloading
        logger.warning("Pipeline has bitsandbytes weights, which can't use sequential cpu offload; using model offload")
        cpu_offload_strategy = "Model"

    if cpu_offload_strategy == "Sequential":
        if hasattr(pipe, "enable_sequential_cpu_offload"):
            _raise_if_gguf_with_sequential_offload(pipe)
            logger.info("Enabling sequential cpu offload")
            pipe.enable_sequential_cpu_offload()
        else:
            logger.warning("Pipeline does not support sequential cpu offload")
    elif cpu_offload_strategy == "Model":
        if hasattr(pipe, "enable_model_cpu_offload"):
            logger.info("Enabling model cpu offload")
            pipe.enable_model_cpu_offload()
        else:
            logger.warning("Pipeline does not support model cpu offload")
    elif cpu_offload_strategy == "None":
        pipe.to(device)


def optimize_diffusion_pipeline(  # noqa: PLR0913
    pipe: DiffusionPipeline,
    *,
    memory_optimization_strategy: str = "Manual",
    attention_slicing: bool = False,
    vae_slicing: bool = False,
    vae_tiling: bool = False,
    transformer_layerwise_casting: bool = False,
    cpu_offload_strategy: str = "None",
    quantization_mode: str = "None",
    is_prequantized: bool = False,
    supports_layerwise_casting: bool = True,
    requires_device_map: bool = False,
    skip_quantization_components: Collection[str] = (),
) -> None:
    """Optimize pipeline performance and memory."""
    import torch  # type: ignore[reportMissingImports]

    device = get_best_device()
    manages_runtime_optimisation = getattr(pipe, "_manages_runtime_optimisation", False) is True

    if requires_device_map and device.type != "cpu" and device_map_left_components_on_cpu(pipe):
        pipe.reset_device_map()  # type: ignore[reportAttributeAccessIssue]
        requires_device_map = False
        # The map only uses the CPU when the GPU can't hold every component, so `.to(device)` would OOM.
        if cpu_offload_strategy == "None":
            cpu_offload_strategy = "Model"

    if memory_optimization_strategy == "Automatic":
        _automatic_optimize_diffusion_pipeline(
            pipe,
            device,
            is_prequantized=is_prequantized,
            supports_layerwise_casting=supports_layerwise_casting,
            requires_device_map=requires_device_map,
            manages_runtime_optimisation=manages_runtime_optimisation,
        )
    else:
        _manual_optimize_diffusion_pipeline(
            pipe=pipe,
            device=device,
            attention_slicing=attention_slicing,
            vae_slicing=vae_slicing,
            vae_tiling=vae_tiling,
            transformer_layerwise_casting=transformer_layerwise_casting,
            cpu_offload_strategy=cpu_offload_strategy,
            quantization_mode=quantization_mode,
            is_prequantized=is_prequantized,
            supports_layerwise_casting=supports_layerwise_casting,
            requires_device_map=requires_device_map,
            skip_quantization_components=skip_quantization_components,
            manages_runtime_optimisation=manages_runtime_optimisation,
        )

    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        if hasattr(torch.backends.cuda, "sdp_kernel"):
            torch.backends.cuda.sdp_kernel(
                enable_flash=True,
                enable_math=False,
                enable_mem_efficient=False,
            )
    except Exception:
        logger.debug("sdp_kernel not supported, continuing without")


def _clear_diffusion_pipeline(
    pipe: DiffusionPipeline,
) -> None:
    """Clear a DiffusionPipeline from memory."""
    _remove_pipeline_hooks(pipe)

    for component_name in get_pipeline_component_names(pipe):
        if hasattr(pipe, component_name):
            component = getattr(pipe, component_name)
            if component is not None:
                with contextlib.suppress(NotImplementedError):
                    component.to("cpu")
                del component
                setattr(pipe, component_name, None)

    del pipe
    cleanup_memory_caches()


def _detach_manager_components(pipe: ModularPipeline, manager: Any) -> None:
    """Drop a pipe's components from its ComponentsManager without the CPU copy.

    Mirrors `ComponentsManager.remove` minus its `.to("cpu")`, so it reads the manager's bookkeeping directly.
    """
    for user_hook in manager.model_hooks or []:
        user_hook.remove()
    manager.model_hooks = None
    manager.disable_auto_cpu_offload()  # No hooks left, so this only clears the flag.

    held = {id(component) for component in pipe.components.values() if component is not None}
    for component_id in [cid for cid, component in manager.components.items() if id(component) in held]:
        del manager.components[component_id]
        manager.added_time.pop(component_id, None)
        for collection in manager.collections.values():
            collection.discard(component_id)


def _clear_modular_pipeline(
    pipe: ModularPipeline,
) -> None:
    """Clear a ModularPipeline and its manager-held components from memory."""
    manager = getattr(pipe, "_components_manager", None)  # diffusers exposes no public getter
    if manager is not None:
        _detach_manager_components(pipe, manager)

    pipe.unload_components([name for name, component in pipe.components.items() if component is not None])
    del pipe
    cleanup_memory_caches()


def clear_pipeline(pipe: DiffusionPipeline | ModularPipeline) -> None:
    """Clear a supported Diffusers pipeline type from memory."""
    from diffusers.modular_pipelines.modular_pipeline import ModularPipeline  # type: ignore[reportMissingImports]
    from diffusers.pipelines.pipeline_utils import DiffusionPipeline  # type: ignore[reportMissingImports]

    if isinstance(pipe, ModularPipeline):
        _clear_modular_pipeline(pipe)
    elif isinstance(pipe, DiffusionPipeline):
        _clear_diffusion_pipeline(pipe)
    else:
        msg = (
            f"Attempted to clear pipeline of type '{type(pipe).__name__}'. Failed because only "
            "DiffusionPipeline and ModularPipeline instances are supported."
        )
        raise TypeError(msg)


def cleanup_memory_caches() -> None:
    """Clear memory caches."""
    import torch  # type: ignore[reportMissingImports]

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
