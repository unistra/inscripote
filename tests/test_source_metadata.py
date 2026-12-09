from pathlib import Path

import pytest

from core.rag import index as rag_index


SOURCE_URL_CASES: list[tuple[str, str | None]] = [
    (
        'source_url: "https://inscriptions.unistra.fr"',
        "https://inscriptions.unistra.fr",
    ),
    (
        'url: "http://example.org/guide?q=é#dates"',
        "http://example.org/guide?q=é#dates",
    ),
    ("title: Guide", None),
    ("source_url: null", None),
    ("source_url: 42", None),
    ("source_url: [https://example.org]", None),
    ("source_url: {url: https://example.org}", None),
    ("source_url: relative/path", None),
    ("source_url: javascript:alert(1)", None),
    ("source_url: ftp://example.org/file", None),
    ("source_url: https://", None),
    ("source_url: https:///missing-host", None),
    ("source_url: https:missing-slashes", None),
    ("source_url: https://[broken", None),
    ("source_url: https://bad%", None),
    ("source_url: https://example.org:invalid", None),
    ("source_url: https://user:secret@example.org", None),
    ('source_url: "https://example.org/a b"', None),
    ('source_url: "https://example.org/\\npath"', None),
    ("source_url: https://example.org\\path", None),
    ("source_url: [broken", None),
    ("- https://example.org", None),
    ("https://example.org", None),
    (
        "source_url: https://primary.example\nurl: https://alias.example",
        "https://primary.example",
    ),
    (
        "source_url: invalid\nurl: https://alias.example",
        "https://alias.example",
    ),
]


@pytest.mark.parametrize(("header", "expected"), SOURCE_URL_CASES)
def test_markdown_front_matter_source_url(
    tmp_path: Path, header: str, expected: str | None
) -> None:
    path = tmp_path / "guide.MD"
    content = f"---\n{header}\n---\n# Guide\n[Body link](https://other.example)"
    path.write_text(content, encoding="utf-8")
    expected_metadata = {"source_path": "campus/guide.MD"}
    if expected is not None:
        expected_metadata["source_url"] = expected
    assert rag_index._document_metadata(path, "campus/guide.MD") == expected_metadata
    assert path.read_text(encoding="utf-8") == content


@pytest.mark.parametrize(
    "content",
    [
        "# Guide\nhttps://first.example\nhttps://second.example",
        "# Guide\n---\nsource_url: https://example.org\n---\n",
        "---\nsource_url: https://example.org\nNo closing delimiter",
        "---\ntitle: " + "a" * 65536 + "\nsource_url: https://example.org\n---\n",
    ],
)
def test_only_initial_complete_bounded_front_matter_is_used(tmp_path, content):
    path = tmp_path / "guide.md"
    path.write_text(content, encoding="utf-8")
    assert rag_index._document_metadata(path, "guide.md") == {"source_path": "guide.md"}


def test_front_matter_does_not_limit_document_size(tmp_path):
    path = tmp_path / "guide.md"
    path.write_text(
        "\ufeff---\nsource_url: https://example.org\n...\n" + "Body " * 20000,
        encoding="utf-8",
    )
    assert (
        rag_index._document_metadata(path, "guide.md")["source_url"]
        == "https://example.org"
    )


@pytest.mark.parametrize("suffix", [".txt", ".rst", ".pdf", ".docx", ".xlsx", ".xls"])
def test_other_formats_do_not_get_parsed_as_yaml(monkeypatch, suffix):
    def unexpected_read(*args, **kwargs):
        pytest.fail("Non-Markdown files must remain with their existing Agno reader")

    monkeypatch.setattr(Path, "open", unexpected_read)
    name = f"guide{suffix}"
    assert rag_index._document_metadata(Path(name), name) == {"source_path": name}
