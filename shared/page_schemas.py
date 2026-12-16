"""Page constants shared by the backend validation and the appearance editor.

Only the values both applications need live here. The page models and their
validators stay in ``core.public_page`` because ``PublicPage.check_page()``
relies on the bundled image catalog (``bundled_images()``), a backend concern.
"""

from typing import Literal, get_args

FontFamily = Literal["Lato", "Luciole", "UnistraA"]
FONT_FAMILIES = get_args(FontFamily)

IMAGE_LIMIT = 1024 * 1024
BLOCK_LIMIT = 20
MIN_LOGO_HEIGHT = 24
MAX_LOGO_HEIGHT = 240
