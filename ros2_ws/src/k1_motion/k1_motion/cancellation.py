"""Per-action cancellation, also visible inside synchronous motion waits."""

from contextlib import contextmanager
from contextvars import ContextVar

_cancel = ContextVar("motion_cancel", default=lambda: False)


def current_cancelled():
    return _cancel.get()()


@contextmanager
def bind_cancel(callback):
    token = _cancel.set(callback)
    try:
        yield
    finally:
        _cancel.reset(token)


@contextmanager
def uncancelled():
    with bind_cancel(lambda: False):
        yield
