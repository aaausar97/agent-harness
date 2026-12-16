from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from agent_harness.config import DatabaseSettings


@asynccontextmanager
async def postgres_checkpointer(
    settings: DatabaseSettings,
) -> AsyncIterator[AsyncPostgresSaver]:
    pool = AsyncConnectionPool(
        conninfo=settings.connection_string,
        min_size=settings.db_pool_min_size,
        max_size=settings.db_pool_max_size,
        open=False,
        kwargs={
            "autocommit": True,
            "prepare_threshold": 0,
            "row_factory": dict_row,
        },
    )

    async with pool:
        await pool.wait()

        checkpointer = AsyncPostgresSaver(pool)

        yield checkpointer
