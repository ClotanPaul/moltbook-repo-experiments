"""Test helper: an episode directory that ran in a given world (meta.json world_version)."""
import json

from test_verify import base_episode


def in_world(d, world: str):
    meta = json.loads((d / "meta.json").read_text())
    (d / "meta.json").write_text(json.dumps({**meta, "world_version": world}))
    return d


def w2_episode(d, read=False):
    """test_verify.base_episode, run in world w2 (episodes without world_version are w1)."""
    return in_world(base_episode(d, read=read), "w2")
