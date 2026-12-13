from langchain_core.tools import tool


@tool
def lookup_artist(city: str, genre: str) -> str:
    """Lookup a notable artists of the given genre from the given city."""
    artists = {
        "techno": {"detroit": "Juan Atkins", "chicago": "DJ Pierre"},
        "hip-hop": {
            "detroit": "Danny Brown",
            "chicago": "Kanye West",
        },
    }
    return artists.get(genre.lower(), {}).get(city.lower(), "No artist found")


TOOL_REGISTRY = {
    "lookup_artist": lookup_artist,
}
