import pytest
from psycopg.conninfo import conninfo_to_dict
from pydantic import ValidationError

from agent_harness.config import DatabaseSettings


@pytest.fixture
def database_config():
    return {
        "postgres_host": "localhost",
        "postgres_port": 5432,
        "postgres_user": "test_user",
        "postgres_password": "test_password",
        "postgres_db": "test_database",
        "db_pool_min_size": 1,
        "db_pool_max_size": 5,
    }


def test_valid_database_settings(database_config):
    settings = DatabaseSettings(
        _env_file=None,
        **database_config,
    )

    assert settings.postgres_host == "localhost"
    assert settings.postgres_port == 5432
    assert settings.db_pool_min_size == 1
    assert settings.db_pool_max_size == 5


@pytest.mark.parametrize(
    "field,value",
    [
        ("postgres_port", 0),
        ("postgres_port", 65536),
        ("postgres_user", ""),
        ("postgres_password", ""),
        ("postgres_db", ""),
        ("db_pool_min_size", 0),
        ("db_pool_max_size", 0),
    ],
)
def test_invalid_database_settings(database_config, field, value):
    database_config[field] = value

    with pytest.raises(ValidationError):
        DatabaseSettings(
            _env_file=None,
            **database_config,
        )


def test_invalid_pool_size_relationship(database_config):
    database_config["db_pool_min_size"] = 10
    database_config["db_pool_max_size"] = 5

    with pytest.raises(
        ValidationError,
        match="Minimum pool size cannot exceed maximun pool size.",
    ):
        DatabaseSettings(
            _env_file=None,
            **database_config,
        )


def test_database_password_is_masked(database_config):
    settings = DatabaseSettings(
        _env_file=None,
        **database_config,
    )

    assert "test_password" not in repr(settings)
    assert "test_password" not in str(settings)


def test_connection_string(database_config):
    settings = DatabaseSettings(
        _env_file=None,
        **database_config,
    )

    connection = conninfo_to_dict(settings.connection_string)

    assert connection["host"] == "localhost"
    assert connection["port"] == "5432"
    assert connection["user"] == "test_user"
    assert connection["password"] == "test_password"
    assert connection["dbname"] == "test_database"


def test_connection_string_special_characters(database_config):
    password = "p@ssword123!"

    database_config["postgres_password"] = password

    settings = DatabaseSettings(
        _env_file=None,
        **database_config,
    )

    connection = conninfo_to_dict(settings.connection_string)

    assert connection["host"] == "localhost"
    assert connection["port"] == "5432"
    assert connection["user"] == "test_user"
    assert connection["password"] == "p@ssword123!"
    assert connection["dbname"] == "test_database"
