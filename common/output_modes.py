"""The three explanation depths offered to learners.

Database CHECK constraints repeat these values in the Alembic migrations and
``api/models.py``; changing the set requires a migration as well.
"""

from typing import Literal

OUTPUT_MODES = ("brief", "explanatory", "detailed")
VALID_OUTPUT_MODES = frozenset(OUTPUT_MODES)
OutputMode = Literal["brief", "explanatory", "detailed"]
OUTPUT_MODE_PATTERN = r"^(brief|explanatory|detailed)$"
DEFAULT_OUTPUT_MODE = "explanatory"
