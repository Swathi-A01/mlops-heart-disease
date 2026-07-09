"""conftest.py - shared pytest configuration."""
import os
import sys

# Ensure src/ is on the path for all tests
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
