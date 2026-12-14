"""Point the package at a temporary source project and data folder.

Must run before the package is imported: config.py reads these at import time.
"""

import os
import tempfile
from pathlib import Path

_tmp = Path(tempfile.mkdtemp(prefix="rag-sync-test-"))
os.environ["SOURCE_PROJECT_DIR"] = str(_tmp / "project")
os.environ["DATA_DIR"] = str(_tmp / "data")
os.environ["PINECONE_NAMESPACE"] = "test-never-used"
# Tests never call the APIs; dummy keys let config.py import without a .env
os.environ.setdefault("COHERE_API_KEY", "test")
os.environ.setdefault("PINECONE_API_KEY", "test")
