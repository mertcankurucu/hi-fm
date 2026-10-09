"""Make the SemlaFlow packages importable when the tests run from a source checkout."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "semlaflow"))
