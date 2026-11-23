"""Identity check for replaying VD20, without changing saved objectives or actor."""
from vd14_play_contract import ROOT, validate_posture_checkpoint

EXPERIMENT = "b2_z1_vd20_alignment_amp"
DEFAULT_CHECKPOINT = ROOT / "logs/rsl_rl" / EXPERIMENT / (
    "2026-11-18_13-53-31_vd20_alignment_long_20261118/model_2500.pt"
)


def validate_alignment_checkpoint(checkpoint, agent, saved, geometry):
    from b2_z1.assets.vd20_contract import alignment_profile

    state = validate_posture_checkpoint(checkpoint, agent, saved, geometry, expected_experiment=EXPERIMENT)
    expected = alignment_profile()
    if checkpoint.get("vd20_alignment_profile") != expected or saved.get("vd20_alignment_profile") != expected:
        raise ValueError("VD20 checkpoint/current/saved alignment profiles differ")
    return state
