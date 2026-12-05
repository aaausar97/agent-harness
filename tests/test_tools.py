from agent_harness.tools import lookup_artist


def test_lookup_artist():
	assert lookup_artist.invoke({
		"city": "Detroit",
		"genre": "Hip-Hop",
	}) == "Danny Brown"


def test_unknown_genre():
	assert lookup_artist.invoke({
		"city": "detroit",
		"genre": "jazz"
	}) == "No artist found" #Harold McKinney


