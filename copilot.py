"""Public entry point for generating one validated retention brief."""
from pathlib import Path
import pandas as pd
from scripts.part_d import build_collection, build_brief as _build_brief

ROOT=Path(__file__).resolve().parent


def build_brief(subscriber_id):
    """Build a policy-grounded brief for a subscriber in the priority list."""
    client,collection,embedder=build_collection()
    priority=pd.read_csv(ROOT/"outputs/retention_priority.csv")
    try:
        return _build_brief(subscriber_id,collection,embedder,priority)
    finally:
        del client,collection,embedder
