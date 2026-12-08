import json
import os
import shutil

import pytest

from ghcomponents import DocsCheckError
from ghcomponents import Paths
from ghcomponents import generate
from ghcomponents.fingerprints import record_component
from ghcomponents.fingerprints import save
from ghcomponents.specs import load_components


@pytest.fixture
def tree(fixtures, tmp_path):
    for name in ("Specs", "cs"):
        shutil.copytree(fixtures / name, tmp_path / name)
    shutil.copytree(fixtures / "examples", tmp_path / "docs/grasshopper/examples")
    shutil.copy(fixtures / "ComponentBase.cs", tmp_path / "ComponentBase.cs")
    paths = Paths(
        specs=tmp_path / "Specs",
        component_base_cs=tmp_path / "ComponentBase.cs",
        csharp=tmp_path / "cs",
        examples=tmp_path / "docs/grasshopper/examples",
        docs=tmp_path / "docs",
        images=tmp_path / "docs/_images",
        equivalents=tmp_path / "docs/grasshopper/python_equivalents.json",
        notes=tmp_path / "docs/grasshopper/notes",
    )
    paths.equivalents.parent.mkdir(parents=True, exist_ok=True)
    paths.equivalents.write_text(json.dumps({"CA_Fixture_A": "compas_acoustics.Scene", "CA_Fixture_B": None}))
    data = {"components": {}}
    for c in load_components(paths.specs):
        record_component(data, c)
        touch(paths.images / "components" / (c.key + ".png"))
    save(data, paths.images / "fingerprints.json")
    return paths


def touch(path, text="png"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def test_a_complete_fixture_tree_generates_without_errors(tree):
    written = generate(tree)
    docs = tree.docs
    for rel in ("grasshopper/components/index.md", "grasshopper/components/CA_Fixture_A.md", "grasshopper/components/_icons/CA_Fixture_A.png"):
        assert docs / rel in written and (docs / rel).exists(), rel
    a = (docs / "grasshopper/components/CA_Fixture_A.md").read_text()
    assert "(../examples/both/index.md)" in a and "[`compas_acoustics.Scene`][compas_acoustics.Scene]" in a
    assert "](../../_images/components/CA_Fixture_A.png)" in a


def test_hand_written_example_pages_are_left_alone(tree):
    page = tree.examples / "both" / "index.md"
    touch(page, "# Hand-written")
    written = generate(tree)
    assert page.read_text() == "# Hand-written"
    assert all("components" in p.relative_to(tree.docs).parts for p in written)


def test_notes_are_included_when_the_file_exists(tree):
    touch(tree.notes / "CA_Fixture_A.md", "A note.")
    generate(tree)
    assert "## Notes\n\nA note.\n" in (tree.docs / "grasshopper/components/CA_Fixture_A.md").read_text()


def test_every_problem_is_reported_in_one_error(tree):
    (tree.images / "components/CA_Fixture_A.png").unlink()
    meta = tree.specs / "CA_Fixture_B/metadata.json"
    meta.write_text(meta.read_text().replace('"Model"', '"Mystery"'))
    tree.equivalents.write_text(json.dumps({"CA_Fixture_A": "compas_acoustics.Scene"}))
    with pytest.raises(DocsCheckError) as e:
        generate(tree)
    text = str(e.value)
    assert "CA_Fixture_A   no screenshot" in text and "#screenshots" in text
    assert "capture_grasshopper.py" in text
    assert "CA_Fixture_B   Mystery" in text and "#subcategories" in text and "ComponentBase.cs" in text
    assert "CA_Fixture_B" in text.split("#subcategories")[1] and "#python-equivalents" in text


def test_pages_of_removed_components_are_deleted(tree):
    touch(tree.docs / "grasshopper/components/CA_Gone.md", "old")
    generate(tree)
    assert not (tree.docs / "grasshopper/components/CA_Gone.md").exists()


def test_unchanged_pages_are_not_rewritten(tree):
    generate(tree)
    page = tree.docs / "grasshopper/components/CA_Fixture_A.md"
    os.utime(page, (1, 1))
    generate(tree)
    assert page.stat().st_mtime == 1


def test_check_false_writes_pages_and_raises_nothing(tree):
    (tree.images / "components/CA_Fixture_A.png").unlink()
    generate(tree, check=False)
    assert (tree.docs / "grasshopper/components/CA_Fixture_A.md").exists()


def test_the_docs_icon_is_used_when_there_is_one(tree):
    touch(tree.images / "icons/CA_Fixture_A.png", "large")
    generate(tree, check=False)
    assert (tree.docs / "grasshopper/components/_icons/CA_Fixture_A.png").read_text() == "large"
