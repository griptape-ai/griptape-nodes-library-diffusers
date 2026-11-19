import logging
import re
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, ClassVar

from griptape_nodes.exe_types.core_types import Parameter, ParameterMessage
from griptape_nodes.exe_types.node_types import AsyncResult, BaseNode, SuccessFailureNode
from griptape_nodes.exe_types.param_components.log_parameter import LogParameter

from modular_diffusion_nodes_library.artifact_utils.component_artifact import HFRepoRef, base_repo_ref
from modular_diffusion_nodes_library.artifact_utils.pipeline_artifact import (
    DEFAULT_BAKED_DTYPE,
    BasePipelineIdentity,
    DiffusionPipelineArtifact,
    normalize_diffusion_pipeline_value,
)
from modular_diffusion_nodes_library.component_loading.component_compatibility import (
    ComponentCompatibilityFinding,
    FindingCategory,
    evaluate_component_compatibility,
)
from modular_diffusion_nodes_library.component_loading.config_guidance import config_notice_logger
from modular_diffusion_nodes_library.mixins.parameter_connection_preservation_mixin import (
    ParameterConnectionPreservationMixin,
)
from modular_diffusion_nodes_library.mixins.success_failure_execution_mixin import SuccessFailureExecutionMixin
from modular_diffusion_nodes_library.parameters.huggingface_pipeline_parameter import HuggingFacePipelineParameter
from modular_diffusion_nodes_library.parameters.modular_pipeline_type_parameters import (
    ModelParamsError,
)
from modular_diffusion_nodes_library.parameters.pipeline_builder_parameters import (
    LatentDiffusionPipelineBuilderParameters,
)
from modular_diffusion_nodes_library.utils.lora_utils import LorasParameter
from modular_diffusion_nodes_library.utils.pipeline_utils import cleanup_memory_caches

logger = logging.getLogger("modular_diffusers_nodes_library")

_RENAMED_PIPELINE_TYPE = re.compile(r"pipeline_type(_\d+)+")

# This code was duplicated/copied from diffusers_nodes_library/common/nodes/diffusion_pipeline_builder_node.py.


class LatentDiffusionPipelineBuilderNode(
    ParameterConnectionPreservationMixin, SuccessFailureExecutionMixin, SuccessFailureNode
):
    STATIC_PARAMS: ClassVar = ["provider", "pipeline"]
    START_PARAMS: ClassVar = ["pipeline", "provider", "pipeline_type"]
    END_PARAMS: ClassVar = [
        *HuggingFacePipelineParameter.get_hf_pipeline_parameter_names(),
        "component_overrides",
        "loras",
        "Status",
        "logs",
    ]

    # Severity policy: component-compatibility findings in these categories block
    # the build (returned as validation errors); all others are surfaced as a
    # non-blocking warning.
    _BLOCKING_FINDING_CATEGORIES: ClassVar = frozenset(
        {FindingCategory.VAE_DENOISER_CHANNELS, FindingCategory.TEXT_ENCODER_DENOISER_DIM}
    )

    def __init__(self, **kwargs) -> None:
        self._initializing = True
        self._restoring_parameters = False
        super().__init__(**kwargs)
        self.params = LatentDiffusionPipelineBuilderParameters(self)
        self.huggingface_pipeline_params = HuggingFacePipelineParameter(self)
        self.log_params = LogParameter(self)

        self.params.add_output_parameters()
        self.params.add_input_parameters()
        self.huggingface_pipeline_params.add_input_parameters()

        self.loras_params = LorasParameter(self)
        self.loras_params.add_input_parameters()

        self._create_status_parameters()
        self.log_params.add_output_parameters()

        self._compatibility_error = ParameterMessage(
            name="component_compatibility_error",
            variant="error",
            title="Compatibility Errors",
            value="",
            hide=True,
        )
        self.add_node_element(self._compatibility_error)

        self._compatibility_warning = ParameterMessage(
            name="component_compatibility_warning",
            variant="warning",
            title="Compatibility Warnings",
            value="",
            hide=True,
        )
        self.add_node_element(self._compatibility_warning)

        self._initializing = False
        self.params.refresh_component_override_ports(initial_setup=True)
        self.set_pipeline_artifact()
        self._refresh_component_config_badges()
        self.reorder_parameters_by_groups()

    def set_pipeline_artifact(self) -> None:
        pipeline_artifact = self.build_pipeline_artifact()
        if pipeline_artifact is None:
            self.set_parameter_value("pipeline", None)
            self.parameter_output_values["pipeline"] = None
        else:
            self.log_params.append_to_logs(f"Pipeline configuration hash: {pipeline_artifact.config_hash}\n")
            self.set_parameter_value("pipeline", pipeline_artifact)
            self.parameter_output_values["pipeline"] = pipeline_artifact

    @property
    def optimization_kwargs(self) -> dict[str, Any]:
        """Get optimization settings for the pipeline."""
        return self.huggingface_pipeline_params.get_hf_pipeline_parameters()

    @property
    def _config_hash(self) -> str:
        """Generate a hash for the current configuration to use as cache key."""
        identity = BasePipelineIdentity(
            pipeline_name=self.params.pipeline_type_parameters.pipeline_type_pipeline_params.pipeline_name(),
            config_kwargs=self.params.get_config_kwargs(),
            loras=self.loras_params.get_loras(),
            optimization_kwargs=self.huggingface_pipeline_params.get_hf_pipeline_parameters(),
            torch_dtype=DEFAULT_BAKED_DTYPE,
        )
        return identity.cache_key()

    def _build_pipeline_from_component_overrides_only(self) -> bool:
        """Return True if every visible override port is connected.

        When True, the pipeline can be built directly from component overrides
        without requiring a HuggingFace model repo.
        """
        pipeline_type = self.params.pipeline_type_parameters.pipeline_type_pipeline_params
        if not pipeline_type.supports_build_from_overrides_only():
            return False
        slots = pipeline_type.get_component_slots()
        overrides = self.params.component_override_params.get_component_overrides()
        return bool(slots) and set(slots) <= set(overrides.keys())

    def _build_pipeline_artifact_strict(self) -> DiffusionPipelineArtifact:
        pipeline_params = self.params.pipeline_type_parameters.pipeline_type_pipeline_params
        component_overrides = self.params.component_override_params.get_component_overrides()
        override_is_quantized = self.params.component_override_params.has_quantized_overrides
        build_from_overrides_only = self._build_pipeline_from_component_overrides_only()
        quantize_at_load = False

        build_data_error: str | None = None
        if build_from_overrides_only:
            # No `_pipeline_cls` entry: reading it imports diffusers, and this runs on the orchestrator
            # where the execution environment is absent. `build_pipeline_from_build_data` already falls
            # back to the params class's own `pipeline_cls()`, in the process that builds.
            build_data = {
                "_component_overrides": component_overrides,
                "_all_overrides": True,
            }
        else:
            try:
                build_data = pipeline_params.get_build_data()
            except ModelParamsError as e:
                build_data = {}
                build_data_error = (
                    f"{self.name}: Failed to collect pipeline build data for "
                    f"pipeline '{pipeline_params.pipeline_name()}': {e}"
                )

            if component_overrides:
                build_data["_component_overrides"] = component_overrides

        # Automatic memory optimization ignores quantization_mode, so only Manual asks for it at load.
        optimization_kwargs = self.optimization_kwargs
        quantization_mode = optimization_kwargs.get("quantization_mode", "None")
        if (
            not build_from_overrides_only
            and not pipeline_params.is_prequantized_build_data(build_data)
            and optimization_kwargs["memory_optimization_strategy"] == "Manual"
            and pipeline_params.handles_quantization_at_load(quantization_mode)
        ):
            quantize_at_load = True
            build_data["_load_time_quantization_mode"] = quantization_mode

        if build_from_overrides_only:
            is_prequantized = False
            supports_layerwise_casting = not override_is_quantized
        else:
            is_prequantized = pipeline_params.is_prequantized()
            supports_layerwise_casting = (
                pipeline_params.supports_layerwise_casting() and not override_is_quantized and not quantize_at_load
            )

        return DiffusionPipelineArtifact(
            pipeline_name=pipeline_params.pipeline_name(),
            config_hash=self._config_hash,
            builder_module=pipeline_params.__class__.__module__,
            builder_class_name=pipeline_params.__class__.__name__,
            build_data=build_data,
            build_data_error=build_data_error,
            loras=self.loras_params.get_loras(),
            optimization_kwargs=self.optimization_kwargs,
            is_prequantized=is_prequantized,
            supports_layerwise_casting=supports_layerwise_casting,
            requires_device_map=pipeline_params.uses_device_map(
                quantization_mode=build_data.get("_load_time_quantization_mode"),
                overridden_slots=component_overrides.keys(),
            ),
        )

    def build_pipeline_artifact(self) -> DiffusionPipelineArtifact | None:
        try:
            return self._build_pipeline_artifact_strict()
        except Exception as e:  # noqa: BLE001
            logger.warning("%s: Failed to build pipeline artifact: %s: %s", self.name, type(e).__name__, e)
            return None

    def get_pipeline_artifact(self) -> DiffusionPipelineArtifact | None:
        pipeline_value = self.get_parameter_value("pipeline")
        if isinstance(pipeline_value, DiffusionPipelineArtifact):
            return pipeline_value

        return self.build_pipeline_artifact()

    def get_pipeline_artifact_or_raise(self) -> DiffusionPipelineArtifact:
        pipeline_value = self.get_parameter_value("pipeline")
        if isinstance(pipeline_value, DiffusionPipelineArtifact):
            return pipeline_value

        return self._build_pipeline_artifact_strict()

    def add_parameter(self, param: Parameter) -> None:
        """Add a parameter to the node.

        During initialization, parameters are added normally.
        After initialization (dynamic mode), parameters are marked as user-defined
        for serialization and duplicates are prevented — unless the parent group
        manages its own serialization (see ``_parent_manages_own_serialization``).
        """
        if self._initializing:
            super().add_parameter(param)
            return
        # Workflows saved while __init__ also made pipeline_type carry the engine's renamed copies of it,
        # pipeline_type_<n>, which a load would otherwise add back.
        if _RENAMED_PIPELINE_TYPE.fullmatch(param.name) and self.does_name_exist("pipeline_type"):
            return

        # Dynamic mode: prevent duplicates and mark as user-defined
        if not self.does_name_exist(param.name):
            if not self._parent_manages_own_serialization(param):
                param.user_defined = True

            # Restore cached parameter properties using mixin method
            self.restore_cached_parameter_properties(param)

            super().add_parameter(param)

    def _parent_manages_own_serialization(self, param: Parameter) -> bool:
        """Return True if param's parent group has user_defined=False.

        Such groups reconstruct their children on load, so serializing the children
        would create duplicates (e.g., component_transformer_1).
        """
        if param.parent_element_name is None:
            return False
        parent_group = self.get_group_by_name_or_element_id(param.parent_element_name)
        return parent_group is not None and not parent_group.user_defined

    @contextmanager
    def _parameter_restoration_scope(self, initial_setup: bool) -> Iterator[bool]:
        was_restoring = self._restoring_parameters
        self._restoring_parameters = initial_setup or was_restoring
        try:
            yield self._restoring_parameters
        finally:
            self._restoring_parameters = was_restoring

    def set_parameter_value(
        self,
        param_name: str,
        value: Any,
        *,
        initial_setup: bool = False,
        emit_change: bool = True,
        skip_before_value_set: bool = False,
    ) -> None:
        with self._parameter_restoration_scope(initial_setup) as effective_initial_setup:
            parameter = self.get_parameter_by_name(param_name)
            if parameter is None:
                return

            if parameter.name == "pipeline":
                value = normalize_diffusion_pipeline_value(value, node_name=self.name)

            # Reject an unknown choice before anything changes; the Options trait would otherwise
            # store its first choice while the provider's parameters are being swapped out.
            if not effective_initial_setup:
                self.params.raise_if_unsupported_value(parameter, value)

            self.params.before_value_set(parameter, value, initial_setup=effective_initial_setup)

            super().set_parameter_value(
                param_name,
                value,
                initial_setup=effective_initial_setup,
                emit_change=emit_change,
                skip_before_value_set=skip_before_value_set,
            )

            self.params.after_value_set(parameter, value, initial_setup=effective_initial_setup)
            self.huggingface_pipeline_params.after_value_set(parameter, value)
            if effective_initial_setup:
                return
            if parameter.name != "pipeline":
                self.set_pipeline_artifact()
            if parameter.name in {"provider", "pipeline_type", "model"}:
                self._refresh_component_config_badges()
            if parameter.name.startswith("component_"):
                self._run_compatibility_checks()

    def after_incoming_connection_removed(
        self,
        source_node: BaseNode,
        source_parameter: Parameter,
        target_parameter: Parameter,
    ) -> None:
        super().after_incoming_connection_removed(source_node, source_parameter, target_parameter)
        # Refresh compatibility findings here to avoid stale UI messages.
        if target_parameter.name.startswith("component_"):
            self._run_compatibility_checks()

    def _compute_compatibility_findings(
        self,
    ) -> tuple[list[ComponentCompatibilityFinding], list[ComponentCompatibilityFinding]]:
        findings = self._evaluate_component_compatibility()
        blocking = [f for f in findings if self._is_blocking_finding(f)]
        advisory = [f for f in findings if not self._is_blocking_finding(f)]
        return blocking, advisory

    def _run_compatibility_checks(
        self,
    ) -> tuple[list[ComponentCompatibilityFinding], list[ComponentCompatibilityFinding]]:
        blocking, advisory = self._compute_compatibility_findings()
        self._surface_component_findings(blocking, advisory)
        return blocking, advisory

    def _base_repo(self) -> HFRepoRef | None:
        pipeline_params = self.params.pipeline_type_parameters.pipeline_type_pipeline_params
        if pipeline_params is None or self._build_pipeline_from_component_overrides_only():
            return None

        pipeline_artifact = self.get_pipeline_artifact()
        base_repo = None
        if pipeline_artifact is not None:
            base_repo = base_repo_ref(pipeline_artifact.build_data)

        # The artifact has no repo when the model is not downloaded yet, so there is no cached revision.
        # The repo is still known.
        if base_repo is None:
            repo_id = pipeline_params.get_selected_model_repo_id()
            if repo_id is not None:
                base_repo = HFRepoRef(repo_id=repo_id)
        return base_repo

    def _refresh_component_config_badges(self) -> None:
        self.params.component_override_params.refresh_config_badges(self._base_repo())

    def _evaluate_component_compatibility(self) -> list[ComponentCompatibilityFinding]:
        overrides = self.params.component_override_params.get_component_overrides()
        if not overrides:
            return []

        pipeline_params = self.params.pipeline_type_parameters.pipeline_type_pipeline_params
        if pipeline_params is None:
            return []

        return evaluate_component_compatibility(
            overrides,
            self._base_repo(),
            pipeline_params_cls=type(pipeline_params),
        )

    @staticmethod
    def _set_compatibility_message(message: ParameterMessage, findings: list[ComponentCompatibilityFinding]) -> None:
        """Populate or hide a compatibility message element for a finding list."""
        if findings:
            message.value = "\n\n".join(str(finding) for finding in findings)
            message.hide = False
        else:
            message.value = ""
            message.hide = True

    def _surface_component_findings(
        self,
        blocking: list[ComponentCompatibilityFinding],
        advisory: list[ComponentCompatibilityFinding],
    ) -> None:
        """Show blocking and advisory compatibility findings in separate UI message elements."""
        self._set_compatibility_message(self._compatibility_error, blocking)
        self._set_compatibility_message(self._compatibility_warning, advisory)

    def _is_blocking_finding(self, finding: ComponentCompatibilityFinding) -> bool:
        """Return whether this builder should treat a finding as blocking."""
        return finding.category in self._BLOCKING_FINDING_CATEGORIES

    def validate_before_node_run(self) -> list[Exception] | None:
        if not self._build_pipeline_from_component_overrides_only():
            result = self.params.pipeline_type_parameters.pipeline_type_pipeline_params.validate_before_node_run()
            if result is not None:
                return result

        blocking, _ = self._compute_compatibility_findings()
        if blocking:
            return [ValueError(str(f)) for f in blocking]

        try:
            self.get_pipeline_artifact_or_raise()
        except Exception as e:
            return [ValueError(f"Failed to build pipeline artifact for node_name='{self.name}': {e}")]

        return None

    def preprocess(self) -> None:
        self.log_params.clear_logs()

    def process(self) -> AsyncResult:
        self.preprocess()
        self._clear_execution_status()
        self.log_params.append_to_logs("Building pipeline...\n")

        yield self._build_pipeline

        if self._execution_succeeded:
            self.log_params.append_to_logs("Pipeline building complete.\n")

    def _build_pipeline(self) -> Any:
        self.set_pipeline_artifact()
        pipeline_artifact = self.get_parameter_value("pipeline")

        def build() -> Any:
            with (
                self.log_params.append_profile_to_logs("Pipeline building/caching"),
                self.log_params.append_logs_to_logs(config_notice_logger),
            ):
                return pipeline_artifact.get_or_build_pipeline(self, log_params=self.log_params)

        def cleanup() -> None:
            self.log_params.append_to_logs("Pipeline building failed.\n")
            if pipeline_artifact.config_hash is not None:
                self.local_objects.drop(self.local_objects.key_for(pipeline_artifact.config_hash))
            cleanup_memory_caches()

        return self._run_with_status(
            build,
            success_msg="Pipeline built successfully.",
            failure_log="Diffusion Pipeline build failed",
            logger=logger,
            on_error=cleanup,
        )
