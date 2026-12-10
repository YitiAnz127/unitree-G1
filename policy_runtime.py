from pathlib import Path
import json

from unitree_baseline.g1_sim import G1Sim as UnitreeSim, _session
from holosoma_baseline.g1_sim import G1Sim as HolosomaSim


def actor_type(path):
    inputs = _session(path).get_inputs()
    if [i.name for i in inputs] == ["actor_obs_lower_body","actor_obs_upper_body"]:
        from public_round2.g1_sim import G1Sim as RplSim
        return RplSim
    width = inputs[0].shape[-1]
    if width == 100:
        return HolosomaSim
    if width == 480:
        return UnitreeSim
    raise ValueError(f"Unsupported G1 policy observation width {width}")


def simulator_type(policy):
    """Resolve a standalone actor or an actor plus learned feedback weights."""
    path = Path(policy).resolve()
    if path.suffix.lower() != ".json":
        return actor_type(path)
    spec = json.loads(path.read_text(encoding="utf-8"))
    if spec.get("format") != "g1-feedback-v1":
        raise ValueError(f"Unrecognized controller file: {path}")
    actor = (path.parent / spec["actor"]).resolve()
    base = actor_type(actor)
    if spec.get("braking"):
        from braking import wrapped_braking_simulator
        base = wrapped_braking_simulator(base, path.parent / spec["braking"])
    if spec.get("motion_feedback"):
        from adaptive_gait import wrapped_simulator
        base = wrapped_simulator(base, path.parent / spec["motion_feedback"])
    if spec.get("terrain_preview"):
        from terrain_preview import wrapped_preview
        base = wrapped_preview(base, path.parent / spec["terrain_preview"])
    if spec.get("stride_feedback"):
        from stride_control import wrapped_stride
        base = wrapped_stride(base, path.parent / spec["stride_feedback"])

    class Controller(base):
        def __init__(self, terrain_xml="", policy_path=None, **kwargs):
            super().__init__(terrain_xml=terrain_xml, policy_path=actor, **kwargs)

    return Controller


def navigation_artifacts(policy):
    """Resolve optional navigator weights and perception model relative to a recipe."""
    path = Path(policy).resolve()
    if path.suffix.lower() != ".json":
        return None, None
    spec = json.loads(path.read_text(encoding="utf8"))
    if spec.get("format") != "g1-feedback-v1":
        raise ValueError(f"Unrecognized controller file: {path}")
    return tuple((path.parent / spec[key]).resolve() if spec.get(key) else None
                 for key in ("navigator", "perception"))
