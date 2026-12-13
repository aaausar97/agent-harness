from langchain.chat_models import init_chat_model
from langchain_openrouter import ChatOpenRouter


def create_model(model_id: str):
    provider, sep, name = model_id.partition(":")

    if not sep or not name:
        raise ValueError("Expected provider:model")

    if provider == "openrouter":
        return ChatOpenRouter(model=name)

    if provider == "openai":
        return init_chat_model(
            name,
            model_provider="openai",
        )

    raise ValueError(f"Unsupported provider: {provider}")
