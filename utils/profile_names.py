"""Shared profile-name comparison without storage or UI dependencies."""


def normalize_profile_name(value: str) -> str:
    """Ignore repeated Unicode whitespace and case without changing saved text."""
    return " ".join(value.split()).casefold()
