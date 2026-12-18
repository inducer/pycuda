from __future__ import annotations

import importlib
import os
import sys
import types

import numpy as np  # ruff:ignore[unused-import]
import pytest


def _load_driver_with_stub_context(monkeypatch):
    stack = []

    class Error(Exception):
        pass

    class LogicError(Error):
        pass

    class Context:
        def __init__(self, handle):
            self.handle = handle
            self.push_count = 0

        def __eq__(self, other):
            if not isinstance(other, Context):
                return NotImplemented
            return self.handle == other.handle

        def __ne__(self, other):
            if not isinstance(other, Context):
                return NotImplemented
            return self.handle != other.handle

        def push(self):
            stack.append(self)
            self.push_count += 1

        @staticmethod
        def pop():
            if not stack:
                raise LogicError("cannot pop non-current context")
            stack.pop()

        @staticmethod
        def get_current():
            return stack[-1] if stack else None

    class Device:
        def __init__(self, ordinal):
            self.ordinal = ordinal

        def make_context(self, flags=0):
            ctx = Context(("ctx", self.ordinal))
            stack.append(ctx)
            return ctx

        def retain_primary_context(self):
            return Context(("primary", self.ordinal))

    stub = types.ModuleType("pycuda._driver")
    stub.get_version = lambda: (12, 0, 0)
    stub.Error = Error
    stub.LogicError = LogicError
    stub.Device = Device
    stub.Function = type("Function", (), {})
    stub.Context = Context
    stub.ManagedAllocation = type("ManagedAllocation", (), {})

    monkeypatch.setattr(os, "add_dll_directory", lambda path: None, raising=False)
    monkeypatch.setitem(sys.modules, "pycuda._driver", stub)
    monkeypatch.delitem(sys.modules, "pycuda.driver", raising=False)
    drv = importlib.import_module("pycuda.driver")
    return drv, stack


def test_context_manager_make_context_pops_on_exit(monkeypatch):
    drv, stack = _load_driver_with_stub_context(monkeypatch)
    dev = drv.Device(0)

    with dev.make_context() as ctx:
        assert drv.Context.get_current() == ctx
        assert len(stack) == 1

    assert drv.Context.get_current() is None
    assert len(stack) == 0


def test_context_manager_pushes_unpushed_context_and_pops_on_exception(monkeypatch):
    drv, stack = _load_driver_with_stub_context(monkeypatch)
    dev = drv.Device(0)
    primary = dev.retain_primary_context()
    assert drv.Context.get_current() is None

    def enter_and_raise():
        with primary as entered:
            assert entered is primary
            assert drv.Context.get_current() == primary
            assert len(stack) == 1
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        enter_and_raise()

    assert drv.Context.get_current() is None
    assert len(stack) == 0


def test_context_manager_nested_contexts(monkeypatch):
    drv, stack = _load_driver_with_stub_context(monkeypatch)
    dev0 = drv.Device(0)
    dev1 = drv.Device(1)

    with dev0.make_context() as ctx0:
        assert drv.Context.get_current() == ctx0
        with dev1.make_context() as ctx1:
            assert drv.Context.get_current() == ctx1
            assert len(stack) == 2
        assert drv.Context.get_current() == ctx0
        assert len(stack) == 1

    assert drv.Context.get_current() is None
    assert len(stack) == 0
