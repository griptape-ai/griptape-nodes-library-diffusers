"""Shared steps for loading a Diffusers `ModularPipeline`.

`ModularPipeline.from_pretrained` loads no weights and takes no overrides, so each modular pipeline type
loads its components itself, in its `_build_modular_pipeline`, by calling the functions below. They are
defined in the order they are called. The section "Modular pipeline loading" of
`dev/docs/adding-new-model.md` lists every step, including the ones a pipeline type writes itself.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, NamedTuple, cast

from modular_diffusion_nodes_library.artifact_utils.component_artifact import ComponentArtifact, MaterializeContext

if TYPE_CHECKING:
    from diffusers.modular_pipelines.components_manager import ComponentsManager
    from diffusers.modular_pipelines.modular_pipeline import ModularPipeline

    from modular_diffusion_nodes_library.utils.disk_backed_offload import DiskBackedComponent


@dataclass(frozen=True)
class ComponentLocation:
    """Where a component loads from. A field left as None is passed on as None, not taken from the spec."""

    # Typed as Diffusers types `ComponentSpec.pretrained_model_name_or_path`, which is a name or a list.
    repo: str | list[str]
    subfolder: str | None = None
    revision: str | None = None
    variant: str | None = None


class OpenedModularPipeline(NamedTuple):
    """What `open_modular_pipeline` returns: the pipeline, and the components manager that places its components."""

    pipe: ModularPipeline
    manager: ComponentsManager


def open_modular_pipeline(pipeline_cls: type, repo_id: str, revision: str | None) -> OpenedModularPipeline:
    """Read the pipeline's blocks and component specs from the repository. No weights load here."""
    from diffusers.modular_pipelines.components_manager import ComponentsManager

    manager = ComponentsManager()
    pipe = pipeline_cls.from_pretrained(repo_id, revision=revision, components_manager=manager, local_files_only=True)
    return OpenedModularPipeline(pipe, manager)


def required_component_names(pipe: ModularPipeline, workflows: Iterable[str] = ()) -> list[str]:
    """Names of the components the given workflows use, or of every component when no workflow is given."""
    blocks = pipe.blocks
    workflows = tuple(workflows)
    if workflows:
        specs = [spec for workflow in workflows for spec in blocks.get_workflow(workflow).expected_components]
    else:
        specs = list(blocks.expected_components)
    names = []
    for spec in specs:
        name = spec.name
        if name is None:
            raise ValueError(f"Attempted to load {type(pipe).__name__}. Failed because a component has no name.")
        names.append(name)
    return list(dict.fromkeys(names))


def pending_component_locations(
    pipe: ModularPipeline,
    required: Iterable[str],
    overrides: Mapping[str, Any],
    *,
    base_repo: str,
    base_revision: str | None,
) -> dict[str, ComponentLocation]:
    """Return the required components that still have to load from a repository, with where each loads from.

    An overridden component is not pending, and neither is one the pipeline already holds or creates
    from its config. Raises when an override names a component the workflows do not use.

    Where a pending component loads from:

    - If the pipeline's index names no repository for it, it loads from the base repository.
    - A component in the base repository uses the base revision.
    - A component in another repository uses the revision from its index entry.
    - The subfolder and variant come from the index entry.
    """
    required = list(required)
    unknown = sorted(set(overrides) - set(required))
    if unknown:
        raise ValueError(
            f"Attempted to build {type(pipe).__name__} with component overrides. Failed with override "
            f"slots {unknown} because the loaded pipeline does not declare them in the selected workflows."
        )
    pending = {}
    for name in required:
        if name in overrides or getattr(pipe, name, None) is not None:
            continue
        spec = pipe.get_component_spec(name)
        if spec.default_creation_method != "from_pretrained":
            continue
        repo = spec.pretrained_model_name_or_path
        if repo is None:
            repo = base_repo
        revision = spec.revision
        if repo == base_repo and base_revision is not None:
            revision = base_revision
        pending[name] = ComponentLocation(repo=repo, subfolder=spec.subfolder, revision=revision, variant=spec.variant)
    return pending


def register_disk_backed_component(
    pipe: ModularPipeline, name: str, location: ComponentLocation, *, dtype: Any
) -> DiskBackedComponent:
    """Register a component empty and describe how to reload it from `location`.

    The component is kept on disk and reloaded each time it runs, instead of parked in RAM between runs
    (see `utils/disk_backed_offload.py`). Pass what this returns to `finish_modular_pipeline`.

    Only the component's config is read here. Call this before anything loads weights, so a missing
    checkpoint fails early.
    """
    from modular_diffusion_nodes_library.utils.disk_backed_offload import (
        disk_backed_component_from_spec,
        empty_component_from_spec,
    )

    spec = pipe.get_component_spec(name)
    spec.pretrained_model_name_or_path = location.repo
    spec.subfolder = location.subfolder
    spec.revision = location.revision
    disk_backed = disk_backed_component_from_spec(spec, dtype=dtype)
    # `register_components`, because `update_components` would drop the spec's repo fields.
    pipe.register_components(**{name: empty_component_from_spec(spec, dtype=dtype)})
    return disk_backed


def add_overrides(
    pipe: ModularPipeline,
    pipeline_cls: type,
    overrides: Mapping[str, Any],
    *,
    dtype: Any,
    dtypes: Mapping[str, Any] | None = None,
    context: MaterializeContext | None = None,
) -> None:
    """Register the overrides on the pipeline.

    An override still given as a `ComponentArtifact` is loaded first, in `dtypes[name]` when the
    pipeline declares a data type for that component and in `dtype` otherwise.

    `pipeline_cls` is the class the pipeline type declares. The artifact finds the class of the
    component for its slot from it. It is not read off `pipe`, because Diffusers can pick the class of
    `pipe` from the repository's config instead.
    """
    supplied = {}
    for name, component in overrides.items():
        if isinstance(component, ComponentArtifact):
            component_dtype = dtype
            if dtypes is not None:
                component_dtype = dtypes.get(name, dtype)
            # The artifact names its data type, e.g. "float32".
            component = replace(component, torch_dtype=str(component_dtype).removeprefix("torch."))
            component = component.materialize(pipeline_cls=pipeline_cls, slot=name, context=context)
        supplied[name] = component
    if supplied:
        pipe.update_components(**supplied)


def load_component(pipe: ModularPipeline, name: str, location: ComponentLocation, **load_kwargs: Any) -> None:
    """Load a component from `location` through the pipeline's own spec, then register it.

    `load_kwargs` go to the component's `from_pretrained(...)`.

    The spec is loaded directly rather than through `pipe.load_components`, which skips a component
    whose stored spec names no repo, whatever the kwargs say, and logs a failed load instead of raising.
    All four fields of `location` are passed, None included, so the spec's own values are never used.
    """
    component = pipe.get_component_spec(name).load(
        pretrained_model_name_or_path=location.repo,
        subfolder=location.subfolder,
        revision=location.revision,
        variant=location.variant,
        local_files_only=True,
        **load_kwargs,
    )
    pipe.update_components(**{name: component})


def finish_modular_pipeline(
    pipe: ModularPipeline,
    manager: ComponentsManager,
    required: Iterable[str],
    *,
    repo_id: str,
    device: Any,
    memory_reserve_margin: str,
    disk_backed: Mapping[str, DiskBackedComponent] | None = None,
) -> None:
    """The last step of a load. `repo_id` is only used to name the repository in the error.

    - Raises when a required component is missing.
    - Lets the components manager place the components: automatic CPU offload, or disk-backed offload
      when `disk_backed` holds what `register_disk_backed_component` returned.
    - Sets `_manages_runtime_optimisation`, so the optimiser does not move models, replace CPU
      offloading or quantise and cast weights again.
    """
    missing = sorted(name for name in required if getattr(pipe, name, None) is None)
    if missing:
        raise ValueError(
            f"Attempted to build {type(pipe).__name__} from '{repo_id}'. Failed because components "
            f"{missing} did not load."
        )
    if disk_backed:
        from modular_diffusion_nodes_library.utils.disk_backed_offload import enable_disk_backed_offload

        enable_disk_backed_offload(manager, device, dict(disk_backed), memory_reserve_margin=memory_reserve_margin)
    else:
        manager.enable_auto_cpu_offload(device=device, memory_reserve_margin=memory_reserve_margin)
    cast(Any, pipe)._manages_runtime_optimisation = True
