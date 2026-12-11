from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, override

from modular_diffusion_nodes_library.artifact_utils.component_artifact import MaterializeContext, ModelComponentArtifact
from modular_diffusion_nodes_library.component_loading.config_resolver import try_load_json_dict
from modular_diffusion_nodes_library.component_loading.pipeline_type_registry import get_loadable_component_class


@dataclass(frozen=True)
class TextEncoderComponentArtifact(ModelComponentArtifact):
    """Descriptor for a text encoder component loaded via diffusers."""

    @override
    def borrows_base_config(self) -> bool:
        """A GGUF text encoder loads with its config source or the config.json beside the file, never the base repo's."""
        return False

    @override
    def _try_read_single_file_config(self, *, slot: str | None = None) -> dict[str, Any] | None:
        """Read the config the GGUF loads with: its config source if set, else the config.json beside the file."""
        if not self.file_path or not self.is_quantized:
            return None

        if self.config_source:
            config = super()._try_read_single_file_config(slot=slot)
        else:
            config = try_load_json_dict(Path(self.file_path).parent / "config.json")
        return config

    @override
    def _materialize_single_file(
        self,
        *,
        pipeline_cls: type,
        effective_slot: str,
        context: MaterializeContext | None = None,  # noqa: ARG002 - transformers builds the config from the GGUF itself
    ) -> Any:
        import torch  # type: ignore[reportMissingImports]

        if not self.file_path:
            msg = (
                f"Attempted to materialize {self.component}. "
                f"Failed because file_path is required for SINGLE_FILE source type."
            )
            raise ValueError(msg)
        component_cls = get_loadable_component_class(pipeline_cls, effective_slot)

        file_path = Path(self.file_path)
        if not file_path.is_file():
            msg = (
                f"Attempted to materialize {self.component} as {component_cls.__name__}. "
                f"Failed with file_path='{self.file_path}' because it is not a file. "
                f"Provide the path to the GGUF file directly (e.g. /path/to/model-Q4_K_M.gguf). "
                f"Its config is read from the file, so no config.json is needed."
            )
            raise FileNotFoundError(msg)

        if not self.is_quantized:
            msg = (
                f"Attempted to materialize {self.component} as {component_cls.__name__}. "
                f"Failed because {component_cls.__name__} is not a diffusers model and does not "
                f"support single-file loading for non-GGUF files. "
                f"Use a .gguf file, or switch to Local Folder or HuggingFace Repo source type."
            )
            raise ValueError(msg)

        kwargs: dict[str, Any] = {
            "gguf_file": file_path.name,
            "local_files_only": True,
            "torch_dtype": getattr(torch, self.torch_dtype),
        }
        if self.config_source:
            from transformers import AutoConfig

            try:
                config = AutoConfig.from_pretrained(self.config_source, local_files_only=True)
            except (OSError, ValueError) as config_exc:
                msg = (
                    f"Attempted to materialize {self.component} as {component_cls.__name__} from '{file_path}'. "
                    f"Failed because config source '{self.config_source}' could not be loaded."
                )
                raise ValueError(msg) from config_exc
            # With gguf_file set, Transformers treats a string config path as a GGUF checkpoint.
            kwargs["config"] = config
        elif component_cls.__name__ == "Gemma3ForConditionalGeneration":
            from transformers import Gemma3Config, Gemma3TextConfig  # type: ignore[reportMissingImports]

            text_config = Gemma3TextConfig.from_pretrained(
                str(file_path.parent),
                gguf_file=file_path.name,
                local_files_only=True,
            )
            # TODO: The GGUF contains the text model's settings, but Transformers defaults the outer
            # Gemma config to Gemma 3 4B. Use the GGUF settings so LTX-2 loads the intended model.
            # This is a temporary workaround that should be reviewed or reworked when we add another
            # model that uses Gemma 3.
            config = Gemma3Config(text_config=text_config, vision_config={"num_hidden_layers": 0})
            config.num_hidden_layers = text_config.num_hidden_layers
            kwargs["config"] = config

        return component_cls.from_pretrained(str(file_path.parent), **kwargs)
