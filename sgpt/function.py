import importlib.util
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List

from pydantic import BaseModel

from .config import cfg


def _module_name(path: str) -> str:
    # Remove the extension, not valid trailing characters of the module stem.
    return path.replace("/", ".").removesuffix(".py")


@contextmanager
def _registry_admission(module_name: str) -> Iterator[None]:
    previous = (
        {module_name: sys.modules[module_name]} if module_name in sys.modules else {}
    )
    try:
        yield
    except BaseException:
        # Restore absence, a prior module, or an existing None import sentinel.
        if previous:
            sys.modules.update(previous)
        else:
            sys.modules.pop(module_name, None)
        raise


class Function:
    def __init__(self, path: str):
        # Admission finishes only after the callable, schema and name are extracted.
        with _registry_admission(_module_name(path)):
            module = self._read(path)
            self._function = module.Function.execute
            self._openai_schema = module.Function.openai_schema()
            self._name = self._openai_schema["function"]["name"]

    @property
    def name(self) -> str:
        return self._name  # type: ignore

    @property
    def openai_schema(self) -> dict[str, Any]:
        return self._openai_schema  # type: ignore

    @property
    def execute(self) -> Callable[..., str]:
        return self._function  # type: ignore

    @classmethod
    def _read(cls, path: str) -> Any:
        module_name = _module_name(path)
        spec = importlib.util.spec_from_file_location(module_name, path)
        module = importlib.util.module_from_spec(spec)  # type: ignore
        with _registry_admission(module_name):
            sys.modules[module_name] = module
            spec.loader.exec_module(module)  # type: ignore

            if not issubclass(module.Function, BaseModel):
                raise TypeError(
                    f"Function {module_name} must be a subclass of pydantic.BaseModel"
                )
            if not hasattr(module.Function, "execute"):
                raise TypeError(
                    f"Function {module_name} must have an 'execute' classmethod"
                )
            if not hasattr(module.Function, "openai_schema"):
                raise TypeError(
                    f"Function {module_name} must have an 'openai_schema' classmethod"
                )

        return module


functions_folder = Path(cfg.get("OPENAI_FUNCTIONS_PATH"))
functions_folder.mkdir(parents=True, exist_ok=True)
functions = [Function(str(path)) for path in functions_folder.glob("*.py")]


def get_function(name: str) -> Callable[..., Any]:
    for function in functions:
        if function.name == name:
            return function.execute
    raise ValueError(f"Function {name} not found")


def get_openai_schemas() -> List[Dict[str, Any]]:
    return [function.openai_schema for function in functions]
