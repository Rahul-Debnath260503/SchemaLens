from pathlib import Path

from schemalens.knowledge import KnowledgeCatalog, _split_text
from tests.schemalens_helpers import build_catalog


def test_catalog_produces_overview_and_definition_without_sample_values(
    tmp_path: Path,
) -> None:
    catalog_path = build_catalog(tmp_path)

    catalog = KnowledgeCatalog([catalog_path]).load()

    assert len(catalog.objects) == 1
    assert len(catalog.chunks) == 2
    assert catalog.chunks[0].metadata["section"] == "overview"
    assert catalog.chunks[1].metadata["section"] == "definition"
    assert all("secret-sample-value" not in chunk.text for chunk in catalog.chunks)
    assert "amount_mm" in catalog.chunks[0].text


def test_long_definitions_are_chunked_with_bounded_size() -> None:
    text = "\n".join(f"SELECT {index};" for index in range(1500))

    chunks = _split_text(text, max_chars=1000, overlap=100)

    assert len(chunks) > 2
    assert all(len(chunk) <= 1000 for chunk in chunks)
    assert chunks[0].startswith("SELECT 0")

