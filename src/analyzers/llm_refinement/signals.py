"""llm_refinement: what marks the entity — vocabularies, patterns, thresholds.

These are the attributes by which the entity is recognised. The methods
that apply them live in rules.py; reading KRM nodes lives in access.py.
"""

import logging
import os

logger = logging.getLogger(__name__)

BATCH_SIZE = int(os.environ.get("KAE_LLM_REFINE_BATCH_SIZE", "10"))

REQUEST_TIMEOUT = 300

VALID_TYPES = {
    "paragraph", "table_cell", "caption", "toc_entry",
    "code", "heading", "formula", "list_item", "unknown",
}
