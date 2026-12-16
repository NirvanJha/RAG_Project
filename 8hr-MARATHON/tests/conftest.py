import os
import sys

# Make `app` importable when running `pytest` from 8hr-MARATHON/.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
