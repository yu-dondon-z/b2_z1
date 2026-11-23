"""VD15 final simulation candidate identity; never relabel it as VD14."""
import importlib.util
from pathlib import Path
import sys
import types

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / 'source/b2_z1/b2_z1/assets'
EXPERIMENT = 'b2_z1_vd15_swing_rhythm_amp'
DEFAULT_CHECKPOINT = ROOT / 'logs/rsl_rl/b2_z1_vd15_swing_rhythm_amp/2026-11-16_17-15-23_vd15_swing_rhythm_long_20261116/model_7999.pt'


def load_source(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


posture = load_source('vd15_posture_evaluation', ROOT / 'scripts/diagnostics/vd14_play_contract.py')
package = types.ModuleType('vd15_eval_assets')
package.__path__ = [str(ASSETS)]
sys.modules[package.__name__] = package
contract = load_source('vd15_eval_assets.vd15_contract', ASSETS / 'vd15_contract.py')
URDF, TCP_POSITION = posture.URDF, posture.TCP_POSITION
STARTUP_PROFILE, WORK_DISTANCE_M = posture.STARTUP_PROFILE, posture.WORK_DISTANCE_M


def validate_gait_checkpoint(checkpoint, agent, saved, profile, *, expected_experiment=EXPERIMENT):
    state = posture.validate_posture_checkpoint(
        checkpoint, agent, saved, profile, expected_experiment=expected_experiment)
    expected = contract.gait_profile()
    if checkpoint.get('vd15_gait_profile') != expected or saved.get('vd15_gait_profile') != expected:
        raise ValueError('VD15 checkpoint/current/saved gait profiles differ')
    for term_name, function, weight in (
        ('vd15_swing_clearance_200hz', 'PhysicsRateSwingClearance', 'clearance_weight'),
        ('vd15_gait_rhythm_200hz', 'PhysicsRateGaitRhythm', 'rhythm_weight'),
    ):
        term = saved.get('rewards', {}).get(term_name, {})
        params = term.get('params', {})
        if (term.get('func') != 'b2_z1.tasks.manager_based.b2_z1.mdp.vd15_rewards:' + function
                or term.get('weight') != expected[weight] or params.get('profile') != expected
                or params.get('command_name') != 'base_velocity'):
            raise ValueError('VD15 saved actual gait reward differs: ' + term_name)
        for key, name in (('asset_cfg', 'robot'), ('sensor_cfg', 'contact_forces')):
            selector = params.get(key, {})
            if (selector.get('name') != name or selector.get('body_names') != expected['foot_names']
                    or selector.get('preserve_order') is not True):
                raise ValueError('VD15 saved gait selector differs: ' + key)
    return state
