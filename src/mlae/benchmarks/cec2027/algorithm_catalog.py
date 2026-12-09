"""Track membership derived from native algorithm capabilities."""
from mlae.attack import AttackAlgorithmRegistry
from mlae.attack import AttackAccess

ALGORITHMS = {
    d.id: ("1" if d.access == AttackAccess.SCORE_BASED else "2")
    for d in AttackAlgorithmRegistry().list()
    if d.status == "ready" and d.access in {AttackAccess.SCORE_BASED, AttackAccess.DECISION_ONLY}
}


def algorithms_for_track(track):
    track = str(track)
    if track not in {"1", "2"}:
        raise ValueError(f"unknown CEC2027 track: {track}")
    return tuple(name for name, item_track in ALGORITHMS.items() if item_track == track)
