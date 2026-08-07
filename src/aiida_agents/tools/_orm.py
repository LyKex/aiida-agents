"""Shared ORM helpers for the surface-agnostic tool functions."""

from __future__ import annotations

import logging

from aiida import orm
from aiida.common.exceptions import AiidaException

from ._types import Identifier

logger = logging.getLogger(__name__)


def bind_default_user_to_this_thread() -> None:
    """Make the calling thread the one AiiDA's cached default user belongs to.

    AiiDA's storage backend hands out a SQLAlchemy ``scoped_session``: **one
    session per thread**. But it caches the profile's default user on the
    backend *instance*, shared by every thread, and that cached ``DbUser`` stays
    attached to whichever thread's session first resolved it.

    Resolving it is not something only a write does. ``Node.__init__`` asks for
    ``backend.default_user``, so merely *constructing* an unstored node binds
    it. pydantic-ai runs sync tools on a worker thread, so a read tool that
    builds a node -- ``build_workflow_inputs`` does, and so does any
    ``get_builder_from_protocol`` behind it -- binds the default user to that
    worker's session. Every later write then fails, wherever it runs::

        Object '<DbUser at 0x...>' is already attached to session '1' (this is '2')

    Which is how a run that had already imported a structure successfully went
    on to spend four approval rounds failing to import anything, until a tool
    exhausted its retry budget and the run died.

    Calling this on the thread that is about to write re-resolves the user in
    *that* thread's session. The reverse direction needs no counterpart: a
    worker that constructs a node while the user is bound to the main thread
    reuses the cached object without adding it to its own session, which is why
    a run whose first tool call was the write used to succeed.

    Best effort by design. A profile that cannot be reached at all is for the
    write itself to report, in an error about what the caller asked for, rather
    than as a failure of a preparatory step nobody asked for.
    """
    from aiida.manage import get_manager

    try:
        storage = get_manager().get_profile_storage()
        storage.reset_default_user()
        _ = storage.default_user
    except Exception as exc:
        logger.debug("Could not rebind the default user to this thread: %s", exc)


class WrongNodeType(AiidaException):
    """A node exists for the identifier but is not the type a tool requires.

    Subclasses ``AiidaException`` so the surfaces adapt it like any other AiiDA
    error (a ``ToolError`` on the MCP server, a ``ModelRetry`` for the agent).
    ``NotExistent`` would misdescribe it: the node does exist, it is just the
    wrong kind for this tool.
    """


def load_node(identifier: Identifier) -> orm.Node:
    """Load a node by pk or uuid.

    A purely numeric identifier is treated as an integer pk; anything else is
    passed through to ``orm.load_node`` as a uuid (or uuid prefix). Accepting a
    bare string for both is what lets the MCP Inspector send a uuid without
    JSON-quoting it.

    Raises ``aiida.common.exceptions.NotExistent`` unchanged if no matching
    node exists; callers adapt it at their own boundary (MCP server raises
    ``ToolError``, the agent raises ``ModelRetry``).
    """
    resolved: int | str = int(identifier) if identifier.isdigit() else identifier
    return orm.load_node(resolved)
