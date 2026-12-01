from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import os
import sys
import types

import numpy as np  # ruff:ignore[unused-import]


class _StubDriverFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def __init__(self, events, *, require_dll_dir=True):
        self.events = events
        self.require_dll_dir = require_dll_dir

    def find_spec(self, fullname, path, target=None):
        if fullname == "pycuda._driver":
            return importlib.machinery.ModuleSpec(fullname, self)
        return None

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        if self.require_dll_dir and not any(
            evt[0] == "add_dll_directory" for evt in self.events
        ):
            raise ImportError(
                "DLL load failed while importing _driver: "
                "The specified module could not be found."
            )
        self.events.append(("import_driver",))
        module.get_version = lambda: (12, 0, 0)
        module.Error = type("Error", (Exception,), {})
        module.LogicError = type("LogicError", (module.Error,), {})
        module.Device = type("Device", (), {})
        module.Function = type("Function", (), {})
        module.Context = type("Context", (), {})
        module.ManagedAllocation = type("ManagedAllocation", (), {})
        module.have_gl_ext = lambda: True
        module.gl_init = object()
        module.make_gl_context = object()
        module.graphics_map_flags = object()
        module.BufferObject = object()
        module.BufferObjectMapping = object()
        module.RegisteredBuffer = object()
        module.RegisteredImage = object()
        module.RegisteredMapping = object()


def test_gl_import_adds_cuda_dll_directory_before_loading_driver(monkeypatch, tmp_path):
    cuda_bin = tmp_path / "bin"
    cuda_bin.mkdir()
    monkeypatch.setenv("CUDA_PATH", str(tmp_path))

    events = []

    def fake_add_dll_directory(path):
        events.append(("add_dll_directory", path))
        return types.SimpleNamespace(close=lambda: None)

    monkeypatch.setattr(os, "add_dll_directory", fake_add_dll_directory, raising=False)

    for name in list(sys.modules):
        if name == "pycuda._driver" or name == "pycuda.driver" or name.startswith("pycuda.gl"):
            monkeypatch.delitem(sys.modules, name, raising=False)

    finder = _StubDriverFinder(events)
    monkeypatch.setattr(sys, "meta_path", [finder, *sys.meta_path])
    importlib.invalidate_caches()

    gl_mod = importlib.import_module("pycuda.gl")
    assert gl_mod.init is sys.modules["pycuda._driver"].gl_init
    assert events == [
        ("add_dll_directory", str(cuda_bin)),
        ("import_driver",),
    ]
