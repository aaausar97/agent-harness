import uuid

import pytest

from agent_harness.runtime import RunContext


@pytest.fixture
def make_context():
    def _make_context(session_id: str | None = None):
        return RunContext(
            run_id=str(uuid.uuid4()),
            session_id=session_id or str(uuid.uuid4()),
        )

    return _make_context
