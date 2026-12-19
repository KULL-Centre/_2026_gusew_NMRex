"""Stages are plain functions. In the config a stage is named either by a built-in name
or by an import path "package.module:function", so any stage can be swapped without touching the package."""
import importlib


def resolve(spec, builtins=None):
    builtins = builtins or {}
    if callable(spec):
        return spec
    if ":" in spec:
        module, name = spec.split(":", 1)
        return getattr(importlib.import_module(module), name)
    if spec in builtins:
        return builtins[spec]
    raise KeyError(f"unknown stage {spec!r}; built-ins: {sorted(builtins)} (or give 'module:function')")
