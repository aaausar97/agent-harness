import pytest

from agent_harness.tools import lookup_artist


@pytest.mark.parametrize(
    "city,genre,expected",
    [
        ("Detroit", "techno", "Juan Atkins"),
        ("Chicago", "hip-hop", "Kanye West"),
        ("Detroit", "hip-hop", "Danny Brown"),
        ("Atlanta", "techno", "No artist found"),
        ("Detroit", "jazz", "No artist found"),
    ],
)
def test_lookup_artist(city, genre, expected):
    assert (
        lookup_artist.invoke(
            {
                "city": city,
                "genre": genre,
            }
        )
        == expected
    )
