"""
ASTRA Phase-2 Secured REST API (R3 + R4).
"""

from .server import create_app

__all__ = ["app", "create_app"]


def __getattr__(name: str):
    """Resolve the default app lazily (uvicorn phase2.api:app still works)."""
    if name == "app":
        from .server import create_app as _create_app

        return _create_app()
    raise AttributeError(name)
