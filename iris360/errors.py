"""Errors and warnings the package raises on purpose.

Failures that do not come from a request or from the weights (out of memory, file system errors, driver errors)
propagate unchanged: the package never hides them behind its own types.
"""

from __future__ import annotations


class PanoramaError(Exception):
    """Base class of every error this package raises on purpose."""


class InvalidRequestError(PanoramaError, ValueError):
    """A request the model cannot serve as asked: a wrong size, number of steps, scale or option.

    The message says what was asked, what the model takes, and which model to use instead when another one would
    serve the request.
    """


class InvalidReferenceError(InvalidRequestError):
    """A photograph that cannot be read or prepared: unreadable file, wrong mode, too small or too elongated."""


class IncompatibleWeightsError(PanoramaError):
    """Weights that do not match the model class or its recipe, or that are missing or incomplete."""


class PanoramaWarning(UserWarning):
    """Something the package changed in a request that the caller should know about; the request still runs."""
