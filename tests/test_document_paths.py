import pytest


@pytest.mark.parametrize(
    "current_path,new_filename,expected",
    [
        ("faq/aide.txt", "nouveau.txt", "faq/nouveau.txt"),
        ("doc.txt", "nouveau.txt", "nouveau.txt"),
        ("guides/accueil/bienvenue.md", "accueil.md", "guides/accueil/accueil.md"),
        ("faq/aide.txt", "aide.txt", "faq/aide.txt"),
    ],
    ids=["subfolder", "root", "nested", "same-name"],
)
def test_compute_replace_path(current_path, new_filename, expected):
    from ui.document_paths import compute_replace_path

    assert compute_replace_path(current_path, new_filename) == expected
