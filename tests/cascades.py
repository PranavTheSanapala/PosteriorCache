"""Shared by the cascade tests."""

from softmaxx.gateway.cascade import CascadeBackend

BAR = -1.0


def cascade_with_bar(small, large, min_logprob=BAR, **kwargs) -> CascadeBackend:
    """A cascade that tries the small model on free text too, and keeps a reply whose
    mean token logprob clears the bar. The default cascade has no bar."""
    return CascadeBackend(small, large, min_logprob=min_logprob, **kwargs)
