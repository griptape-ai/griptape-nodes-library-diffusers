from __future__ import annotations

import logging
import os
import secrets
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any, TextIO, cast

from griptape_nodes.exe_types.core_types import Parameter, ParameterMode
from griptape_nodes.exe_types.node_types import SuccessFailureNode
from griptape_nodes.traits.options import Options
from griptape_nodes.utils import resolve_workspace_path

from modular_diffusion_nodes_library.artifact_utils.pipeline_artifact import (
    normalize_diffusion_pipeline_value,
    release_held_pipelines,
)
from modular_diffusion_nodes_library.mixins.success_failure_execution_mixin import SuccessFailureExecutionMixin
from modular_diffusion_nodes_library.parameters.file_path_parameter import FilePathParameter
from modular_diffusion_nodes_library.pipeline_persistence.pipeline_baking import (
    plan_runtime_lora_copies,
    save_baked_pipeline,
)
from modular_diffusion_nodes_library.pipeline_persistence.pipeline_recipe import serialize_pipeline_artifact
from modular_diffusion_nodes_library.utils.config_utils import get_workspace_path
from modular_diffusion_nodes_library.utils.path_macros import expand_path_macros
from modular_diffusion_nodes_library.utils.pipeline_utils import detect_offload_method

if TYPE_CHECKING:
    from diffusers.pipelines.pipeline_utils import DiffusionPipeline  # type: ignore[reportMissingImports]

logger = logging.getLogger("modular_diffusers_nodes_library")


class SaveMode(StrEnum):
    CONFIG_ONLY = "Config Only"
    FULL_PIPELINE = "Full Pipeline"


_RECIPE_DEFAULT_PATH = "{project_dir}/config.yaml"
_BAKED_DEFAULT_PATH = "{project_dir}/baked-pipeline"


def _reserve_temporary_recipe(destination: Path) -> tuple[Path, TextIO]:
    for _ in range(100):
        temporary_path = destination.with_name(f".{destination.name}.{secrets.token_hex(8)}.tmp")
        try:
            return temporary_path, temporary_path.open(mode="x", encoding="utf-8")
        except FileExistsError:
            continue
    raise FileExistsError(f"Could not reserve a temporary file for pipeline recipe: {destination}")


def _write_text_atomically(destination: Path, contents: str) -> None:
    temporary_path: Path | None = None
    try:
        temporary_path, temporary_file = _reserve_temporary_recipe(destination)
        with temporary_file:
            temporary_file.write(contents)
        os.replace(temporary_path, destination)
    except BaseException:
        if temporary_path is not None:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                logger.exception("Failed to clean up temporary pipeline recipe: %s", temporary_path)
        raise


class SavePipelineNode(SuccessFailureExecutionMixin, SuccessFailureNode):
    """Save a pipeline configuration recipe or a baked Diffusers repo."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.add_parameter(
            Parameter(
                name="pipeline",
                type="Pipeline Config",
                input_types=["Pipeline Config"],
                tooltip=(
                    "Pipeline to save. Config Only stores how to rebuild it; Full Pipeline stores the prepared weights."
                ),
                allowed_modes={ParameterMode.INPUT},
            )
        )
        mode_param = Parameter(
            name="save_mode",
            type="str",
            default_value=SaveMode.CONFIG_ONLY,
            traits={Options(choices=list(SaveMode))},
            tooltip="Config Only = lightweight rebuild recipe. Full Pipeline = folder with weights.",
            allowed_modes={ParameterMode.PROPERTY},
            ui_options={"display_name": "Save Mode"},
        )
        mode_param.set_badge(
            variant="help",
            title="Config Only vs Full Pipeline",
            message=(
                "**Config Only** — Saves a small YAML recipe that records how to rebuild the pipeline "
                "(model, fused and runtime LoRA paths, quantisation). Rebuilds, re-fuses, "
                "re-quantises, and re-attaches runtime LoRAs on load.\n\n"
                "**Full Pipeline** — Saves the weights into a folder, including fused LoRAs "
                "and quantised weights. Runtime LoRAs are copied into the folder and re-attached on load."
            ),
        )
        self.add_parameter(mode_param)

        self._file_path_param = FilePathParameter(
            self,
            file_types=[".yaml"],
            tooltip="Destination for the recipe YAML. Relative paths are resolved against the project directory.",
            display_name="File Path",
            allow_create=True,
            allowed_modes={ParameterMode.PROPERTY},
            default_value=_RECIPE_DEFAULT_PATH,
        )
        self._file_path_param.add_input_parameters()
        self._create_status_parameters()

    def after_value_set(self, parameter: Parameter, value: Any) -> None:
        self._file_path_param.on_after_value_set(parameter, value)

    def set_parameter_value(
        self,
        param_name: str,
        value: Any,
        *,
        initial_setup: bool = False,
        emit_change: bool = True,
        skip_before_value_set: bool = False,
    ) -> None:
        super().set_parameter_value(
            param_name,
            value,
            initial_setup=initial_setup,
            emit_change=emit_change,
            skip_before_value_set=skip_before_value_set,
        )
        if param_name == "save_mode" and isinstance(value, str):
            self._apply_save_mode(value, reset_path=not initial_setup)

    def _apply_save_mode(self, mode: str, *, reset_path: bool) -> None:
        """Reshape the destination picker to match the selected save mode."""
        param = self.get_parameter_by_name("file_path")
        if mode == SaveMode.FULL_PIPELINE:
            self._file_path_param.set_picker_mode(allow_files=False, allow_directories=True, file_types=None)
            if param is not None:
                param.ui_options = {**param.ui_options, "display_name": "Output Folder"}
            if reset_path:
                self.set_parameter_value("file_path", _BAKED_DEFAULT_PATH, emit_change=False)
            return
        self._file_path_param.set_picker_mode(allow_files=True, allow_directories=False, file_types=[".yaml"])
        if param is not None:
            param.ui_options = {**param.ui_options, "display_name": "File Path"}
        if reset_path:
            self.set_parameter_value("file_path", _RECIPE_DEFAULT_PATH, emit_change=False)

    def _release_pipeline_if_offload_was_lost(self, pipe: DiffusionPipeline, offload_before: str | None) -> None:
        """Release the cached pipelines when a bake left them without the CPU offload they had.

        Baking lifts CPU offload to materialize the weights and reinstalls it afterwards. If it did
        not come back, the cached pipeline would run without offload from then on, so release it
        and let the next build install offload again.
        """
        if detect_offload_method(pipe) == offload_before:
            return
        logger.warning(
            "%s: %s CPU offload was not restored after the bake. Releasing the cached pipeline so the "
            "next build installs it again.",
            self.name,
            offload_before,
        )
        try:
            # This releases every cached pipeline, not just this one. That is fine because only one is cached
            # at a time (each build evicts the others). If that changes, release only this pipeline instead.
            release_held_pipelines(self)
        except Exception:
            logger.exception("%s: Failed to release the cached pipeline after the bake.", self.name)

    def validate_before_node_run(self) -> list[Exception] | None:
        exceptions: list[Exception] = []
        pipeline = normalize_diffusion_pipeline_value(self.get_parameter_value("pipeline"))
        if pipeline is None:
            exceptions.append(ValueError(f"Parameter 'pipeline' on node '{self.name}' must be a Pipeline Config."))
        elif self.get_parameter_value("save_mode") == SaveMode.FULL_PIPELINE:
            try:
                pipeline.check_full_pipeline_bake_policy()
                plan_runtime_lora_copies(pipeline)
            except (FileNotFoundError, ValueError) as e:
                exceptions.append(e)

        file_path = self.get_parameter_value("file_path")
        if not isinstance(file_path, str) or not file_path.strip():
            exceptions.append(ValueError(f"Parameter 'file_path' on node '{self.name}' must be a non-empty string."))
        elif (
            self.get_parameter_value("save_mode") == SaveMode.CONFIG_ONLY and Path(file_path).suffix.lower() != ".yaml"
        ):
            exceptions.append(ValueError(f"Parameter 'file_path' on node '{self.name}' must point to a .yaml file."))

        if exceptions:
            self._set_status_results(
                was_successful=False,
                result_details="\n".join(str(exception) for exception in exceptions),
            )
            return exceptions
        return None

    def process(self) -> None:
        self._clear_execution_status()

        def save() -> Path:
            pipeline = normalize_diffusion_pipeline_value(
                self.get_parameter_value("pipeline"), node_name=self.name, raise_on_invalid=True
            )
            if pipeline is None:
                raise ValueError(f"Parameter 'pipeline' on node '{self.name}' must be a Pipeline Config.")

            file_path = self.get_parameter_value("file_path")
            if not isinstance(file_path, str) or not file_path.strip():
                raise ValueError(f"Parameter 'file_path' on node '{self.name}' must be a non-empty string.")

            expanded_path = expand_path_macros(file_path)
            workspace_path = get_workspace_path()
            resolved_path = resolve_workspace_path(Path(expanded_path), workspace_path)

            if self.get_parameter_value("save_mode") == SaveMode.FULL_PIPELINE:
                pipeline.check_full_pipeline_bake_policy()
                runtime_lora_copies = plan_runtime_lora_copies(pipeline)
                # The policy check above refused modular pipelines, so this is a standard one.
                pipe = cast("DiffusionPipeline", pipeline.get_or_build_pipeline(self))
                offload_before = detect_offload_method(pipe)
                try:
                    save_baked_pipeline(pipe, pipeline, resolved_path, runtime_lora_copies=runtime_lora_copies)
                finally:
                    self._release_pipeline_if_offload_was_lost(pipe, offload_before)
                return resolved_path

            if resolved_path.suffix.lower() != ".yaml":
                raise ValueError(f"Config Only destination must point to a .yaml file: {resolved_path}")
            resolved_path.parent.mkdir(parents=True, exist_ok=True)
            _write_text_atomically(resolved_path, serialize_pipeline_artifact(pipeline))
            return resolved_path

        if self.get_parameter_value("save_mode") == SaveMode.FULL_PIPELINE:
            success_msg = "Full pipeline saved successfully."
            failure_log = "Full pipeline save failed"
        else:
            success_msg = "Pipeline configuration saved successfully."
            failure_log = "Pipeline configuration save failed"

        resolved_path = self._run_with_status(save, success_msg=success_msg, failure_log=failure_log, logger=logger)
        if resolved_path is not None:
            self._set_status_results(was_successful=True, result_details=f"{success_msg}\n\nSaved to: {resolved_path}")
