"""Pure path helpers for the documents page (no Streamlit, no API access)."""

from pathlib import Path


def compute_replace_path(current_path: str, new_filename: str) -> str:
    parent = "/".join(current_path.split("/")[:-1])
    return f"{parent}/{new_filename}" if parent else new_filename


def display_name(full_name: str, selected_folder: str) -> str:
    if selected_folder == "/":
        return full_name
    prefix = selected_folder + "/"
    return full_name[len(prefix) :] if full_name.startswith(prefix) else full_name


def compute_move_options(filename: str, folders: list[str]) -> tuple[list[str], int]:
    current_dir = Path(filename).parent.as_posix()
    if current_dir == ".":
        current_dir = ""
    options = [
        f for f in folders if f != current_dir and not f.startswith(current_dir + "/")
    ]
    if current_dir not in options:
        options.append(current_dir)
    if current_dir and "" not in options:
        options.append("")
    return options, options.index(current_dir)
