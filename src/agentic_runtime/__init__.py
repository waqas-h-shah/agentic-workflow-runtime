"""Multi-agent workflow runtime.

The public surface is :class:`agentic_runtime.runtime.WorkflowRuntime`.
Importing this package does not open a database or a network connection.
"""

from agentic_runtime.version import __version__

__all__ = ["__version__"]
