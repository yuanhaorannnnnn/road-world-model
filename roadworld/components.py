"""Process-local component selection from trusted startup configuration."""

from importlib import import_module
import json


DEFAULT_COMPONENTS = {"renderer": "streetcrafter", "simulator": "physx", "control_source": "manual"}


def component_config(path):
    config = {} if path is None else json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or config.keys() - DEFAULT_COMPONENTS.keys():
        raise ValueError("components must be an object with renderer, simulator and/or control_source")
    for key, value in config.items():
        if (not isinstance(value, dict) or value.keys() - {"provider", "options"}
                or not isinstance(value.get("provider"), str) or not value["provider"]
                or not isinstance(value.get("options", {}), dict)):
            raise ValueError(f"{key} requires a provider string and optional options object")
    return config


def resolve_component(config, role, *other_builtins):
    spec = config.get(role, {})
    provider = spec.get("provider", DEFAULT_COMPONENTS[role])
    options = spec.get("options", {})
    if provider in (DEFAULT_COMPONENTS[role], *other_builtins):
        if options:
            raise ValueError(f"use the existing CLI options for built-in {provider}")
        return provider, None, options
    module, separator, name = provider.partition(":")
    if not separator or not module or not name.isidentifier():
        raise ValueError(f"{role} provider must be a built-in or module:factory")
    factory = getattr(import_module(module), name)
    if not callable(factory):
        raise ValueError(f"{provider} is not callable")
    return provider, factory, options
