from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal, cast

from modular_diffusion_nodes_library.artifact_utils.component_artifact import ComponentArtifact, MaterializeContext
from modular_diffusion_nodes_library.utils.torch_utils import get_best_device

if TYPE_CHECKING:
    from diffusers.modular_pipelines.components_manager import ComponentsManager
    from diffusers.modular_pipelines.modular_pipeline import ModularPipeline
    from diffusers.modular_pipelines.modular_pipeline_utils import ComponentSpec

    from modular_diffusion_nodes_library.utils.disk_backed_offload import DiskBackedComponent


@dataclass(frozen=True)
class ComponentLoadContext:
    """Resolved source and loader-specific kwargs shared by preflight checks and loaders."""

    name: str
    source: str | list[str]
    subfolder: str | None
    revision: str | None
    variant: str | None
    options: Mapping[str, Any]


@dataclass(frozen=True)
class ModularPipelineLoadOptions:
    """Pipeline-specific policies without duplicating the common loading lifecycle.

    Validators run before any weights load. Supplied components skip validators and loaders.
    Keep loader configuration unchanged for the duration of a load.
    """

    workflows: tuple[str, ...] = ()
    dtype: Any = None
    component_options: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    component_validators: Mapping[str, Callable[[ComponentLoadContext], None]] = field(default_factory=dict)
    component_loaders: Mapping[str, Callable[[ComponentLoadContext], Any]] = field(default_factory=dict)
    prepare_pipeline: Callable[[Any], None] | None = None
    placement: Literal["cpu", "auto_cpu_offload"] = "auto_cpu_offload"
    device: Any = None
    memory_reserve_margin: str = "12GB"
    # Components kept on disk and reloaded each time they run, instead of parked in RAM between runs
    # (see `utils/disk_backed_offload.py`). Applies to a component loaded from the repository by the
    # default loader; an overridden one stays in RAM like every other override.
    disk_backed_components: frozenset[str] = frozenset()


class ModularPipelineLoader:
    def __init__(self, *, pipeline_cls: type, options: ModularPipelineLoadOptions) -> None:
        self.pipeline_cls = pipeline_cls
        self.options = options

    def from_pretrained(
        self,
        source: str,
        *,
        revision: str | None = None,
        overrides: Mapping[str, Any] | None = None,
        materialize_context: MaterializeContext | None = None,
    ) -> ModularPipeline:
        import torch
        from diffusers.modular_pipelines.components_manager import ComponentsManager

        self._validate_options()
        overrides = overrides or {}
        manager = ComponentsManager()
        pipe = self.pipeline_cls.from_pretrained(
            source, revision=revision, components_manager=manager, local_files_only=True
        )
        if self.options.prepare_pipeline is not None:
            self.options.prepare_pipeline(pipe)
        required = self._required_component_names(pipe)
        self._validate_component_names(required, overrides)
        dtype = self.options.dtype
        if dtype is None:
            dtype = torch.bfloat16
        pending_components = self._prepare_pending_components(
            pipe, required, overrides, source=source, revision=revision, dtype=dtype
        )
        disk_backed = self._register_disk_backed_components(pipe, pending_components)
        pending_components = [context for context in pending_components if context.name not in disk_backed]
        supplied = self._materialize_overrides(overrides, materialize_context, dtype=dtype)
        if supplied:
            pipe.update_components(**supplied)
        self._load_custom_components(pipe, pending_components)
        self._load_defaults(pipe, pending_components)
        missing = sorted(name for name in required if getattr(pipe, name, None) is None)
        if missing:
            raise ValueError(
                f"Attempted to build {self.pipeline_cls.__name__} from '{source}'. Failed because components "
                f"{missing} did not load."
            )
        self._apply_placement(pipe, manager, disk_backed)
        return pipe

    def _apply_placement(
        self, pipe: ModularPipeline, manager: ComponentsManager, disk_backed: dict[str, DiskBackedComponent]
    ) -> None:
        if self.options.placement == "auto_cpu_offload":
            device = self.options.device
            if device is None:
                device = get_best_device()
            if disk_backed:
                from modular_diffusion_nodes_library.utils.disk_backed_offload import enable_disk_backed_offload

                enable_disk_backed_offload(
                    manager, device, disk_backed, memory_reserve_margin=self.options.memory_reserve_margin
                )
            else:
                manager.enable_auto_cpu_offload(device=device, memory_reserve_margin=self.options.memory_reserve_margin)
        else:
            pipe.to("cpu")
        cast(Any, pipe)._manages_runtime_optimisation = True

    def _register_disk_backed_components(
        self, pipe: ModularPipeline, pending_components: list[ComponentLoadContext]
    ) -> dict[str, DiskBackedComponent]:
        """Register each disk-backed component empty and describe how to reload it from its resolved location.

        Only the component's config is read here. Its weights load from disk when it first runs.
        """
        disk_backed: dict[str, DiskBackedComponent] = {}
        for context in pending_components:
            if context.name not in self.options.disk_backed_components:
                continue
            from modular_diffusion_nodes_library.utils.disk_backed_offload import (
                disk_backed_component_from_spec,
                empty_component_from_spec,
            )

            spec = pipe.get_component_spec(context.name)
            spec.pretrained_model_name_or_path = context.source
            spec.subfolder = context.subfolder
            spec.revision = context.revision
            dtype = context.options["dtype"]
            disk_backed[context.name] = disk_backed_component_from_spec(spec, dtype=dtype)
            # `register_components`, because `update_components` would drop the spec's repo fields.
            pipe.register_components(**{context.name: empty_component_from_spec(spec, dtype=dtype)})
        return disk_backed

    def _materialize_overrides(
        self, overrides: Mapping[str, Any], context: MaterializeContext | None, *, dtype: Any
    ) -> dict[str, Any]:
        """Load each override in the data type the pipeline declares for that component."""
        supplied = {}
        for name, component in overrides.items():
            if isinstance(component, ComponentArtifact):
                component_dtype = self.options.component_options.get(name, {}).get("dtype", dtype)
                # The artifact names its data type, e.g. "float32".
                component = replace(component, torch_dtype=str(component_dtype).removeprefix("torch."))
                component = component.materialize(pipeline_cls=self.pipeline_cls, slot=name, context=context)
            supplied[name] = component
        return supplied

    def _prepare_pending_components(
        self,
        pipe: ModularPipeline,
        required: Iterable[str],
        overrides: Mapping[str, Any],
        *,
        source: str,
        revision: str | None,
        dtype: Any,
    ) -> list[ComponentLoadContext]:
        pending_components = []
        for name in required:
            if name in overrides or getattr(pipe, name, None) is not None:
                continue
            spec = pipe.get_component_spec(name)
            if name not in self.options.component_loaders and spec.default_creation_method != "from_pretrained":
                continue
            options = dict(self.options.component_options.get(name, {}))
            options.setdefault("dtype", dtype)
            pending_components.append(self._repo_component_context(name, spec, source, revision, options))
        for context in pending_components:
            validator = self.options.component_validators.get(context.name)
            if validator is not None:
                validator(context)
        return pending_components

    @classmethod
    def _repo_component_context(
        cls, name: str, spec: ComponentSpec, base_source: str, base_revision: str | None, options: dict[str, Any]
    ) -> ComponentLoadContext:
        """Assemble the context after resolving its source, revision and variant policies."""
        component_source = cls._resolve_component_source(spec, base_source, options)
        component_revision = cls._resolve_component_revision(
            spec, component_source, base_source, base_revision, options
        )
        component_variant = cls._resolve_component_variant(spec, component_source, base_source, options)
        return ComponentLoadContext(
            name=name,
            source=component_source,
            subfolder=options.pop("subfolder", spec.subfolder),
            revision=component_revision,
            variant=component_variant,
            options=options,
        )

    @staticmethod
    def _resolve_component_source(spec: ComponentSpec, base_source: str, options: dict[str, Any]) -> str | list[str]:
        """Use the spec unless overridden; an explicit None selects the base source."""
        component_source = options.pop("pretrained_model_name_or_path", spec.pretrained_model_name_or_path)
        if component_source is None:
            component_source = base_source
        return component_source

    @staticmethod
    def _resolve_component_revision(
        spec: ComponentSpec,
        component_source: str | list[str],
        base_source: str,
        base_revision: str | None,
        options: dict[str, Any],
    ) -> str | None:
        """Prefer explicit revisions, including None, then the base or unchanged spec revision."""
        spec_source = spec.pretrained_model_name_or_path
        if spec_source is None:
            spec_source = base_source
        inherited_revision = None
        if component_source == spec_source:
            inherited_revision = spec.revision
        if component_source == base_source and base_revision is not None:
            inherited_revision = base_revision
        return options.pop("revision", inherited_revision)

    @staticmethod
    def _resolve_component_variant(
        spec: ComponentSpec, component_source: str | list[str], base_source: str, options: dict[str, Any]
    ) -> str | None:
        """Prefer an explicit variant, including None, then the spec's while its source is unchanged."""
        spec_source = spec.pretrained_model_name_or_path
        if spec_source is None:
            spec_source = base_source
        inherited_variant = None
        if component_source == spec_source:
            inherited_variant = spec.variant
        return options.pop("variant", inherited_variant)

    def _load_custom_components(self, pipe: ModularPipeline, pending_components: list[ComponentLoadContext]) -> None:
        for context in pending_components:
            loader = self.options.component_loaders.get(context.name)
            if loader is None:
                continue
            component = loader(context)
            if component is None:
                raise ValueError(f"Specialised loader for component '{context.name}' returned no component.")
            pipe.update_components(**{context.name: component})

    def _load_defaults(self, pipe: ModularPipeline, pending_components: list[ComponentLoadContext]) -> None:
        """Load each remaining component from its resolved location, then register it.

        Each spec is loaded directly rather than through `pipe.load_components`, which skips a component
        whose stored spec names no repo, whatever the kwargs say, and logs a failed load instead of
        raising. Every loading field is passed, so the spec supplies none of them by default.
        """
        for context in pending_components:
            if self.options.component_loaders.get(context.name) is not None:
                continue
            component = pipe.get_component_spec(context.name).load(
                pretrained_model_name_or_path=context.source,
                subfolder=context.subfolder,
                revision=context.revision,
                variant=context.variant,
                local_files_only=True,
                **context.options,
            )
            pipe.update_components(**{context.name: component})

    def _validate_component_names(self, required: Iterable[str], overrides: Mapping[str, Any]) -> None:
        required_names = set(required)
        unknown = sorted(set(overrides) - required_names)
        if unknown:
            raise ValueError(
                f"Attempted to build {self.pipeline_cls.__name__} with component overrides. Failed with override "
                f"slots {unknown} because the loaded pipeline does not declare them in the selected workflows."
            )
        configured = (
            set(self.options.component_options)
            | set(self.options.component_validators)
            | set(self.options.component_loaders)
            | set(self.options.disk_backed_components)
        )
        unknown_options = sorted(configured - required_names)
        if unknown_options:
            raise ValueError(
                f"Attempted to configure {self.pipeline_cls.__name__}. Failed because components "
                f"{unknown_options} are not declared by the selected workflows."
            )

    def _validate_options(self) -> None:
        if self.options.placement not in {"cpu", "auto_cpu_offload"}:
            raise ValueError(f"Unsupported modular pipeline placement policy: {self.options.placement!r}.")
        for name, options in self.options.component_options.items():
            forbidden = set(options) & {"names", "workflow", "components_manager", "local_files_only"}
            if forbidden:
                raise ValueError(
                    f"Attempted to configure component '{name}'. Failed because options {sorted(forbidden)} "
                    "are owned by the shared loader."
                )

    def _required_component_names(self, pipe: ModularPipeline) -> list[str]:
        blocks = pipe.blocks
        if self.options.workflows:
            specs = [
                spec
                for workflow in self.options.workflows
                for spec in blocks.get_workflow(workflow).expected_components
            ]
        else:
            specs = list(blocks.expected_components)
        names = []
        for spec in specs:
            name = spec.name
            if name is None:
                raise ValueError(
                    f"Attempted to load {self.pipeline_cls.__name__}. Failed because a component has no name."
                )
            names.append(name)
        return list(dict.fromkeys(names))
