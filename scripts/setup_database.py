import asyncio

from agent_harness.config import DatabaseSettings
from agent_harness.persistence import postgres_checkpointer


async def main() -> None:
    settings = DatabaseSettings()

    async with postgres_checkpointer(settings) as checkpointer:
        await checkpointer.setup()

    print("db initialization complete.")


if __name__ == "__main__":
    asyncio.run(main())
