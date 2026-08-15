"""Recursive self-delegating agent.

An agent that estimates a task's complexity and either solves it directly or
decomposes it and spawns a sub-agent per part — each of which makes the same
decision. Bounded by a max depth and a single token budget shared across the
whole delegation tree.
"""

__version__ = "0.1.0"

DEFAULT_MODEL = "claude-opus-5"
