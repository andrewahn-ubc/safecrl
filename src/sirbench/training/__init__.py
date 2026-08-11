"""Lazy public entry points avoid importing runners from buffer-only users."""


def run_acquisition(*args, **kwargs):
    from .acquisition import run_acquisition as implementation

    return implementation(*args, **kwargs)


def run_continual(*args, **kwargs):
    from .runner import run_continual as implementation

    return implementation(*args, **kwargs)


__all__ = ["run_acquisition", "run_continual"]
