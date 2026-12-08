from ghcomponents.examples import components_in
from ghcomponents.examples import definitions


def test_definitions_are_the_ghx_named_like_their_folder(fixtures, tmp_path):
    assert sorted(definitions(fixtures / "examples")) == ["both", "ghx_only"]
    (tmp_path / "room").mkdir()
    (tmp_path / "room" / "other.ghx").write_text("<Archive/>")
    assert definitions(tmp_path) == {}


def test_components_in_finds_guids_case_insensitively(fixtures):
    guids = {"CA_Fixture_A": "410e7b44-f239-5e1e-ba74-5884e208b73e", "CA_Other": "ddca21b5-bcc8-5806-85f8-fc0a45ced2e5"}
    assert components_in(fixtures / "examples/both/both.ghx", guids) == {"CA_Fixture_A"}
