"""VD19 evaluation identity on the unchanged VD14 mount75 model."""
import importlib.util
from pathlib import Path
import sys
import types

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / 'source/b2_z1/b2_z1/assets'
EXPERIMENT = 'b2_z1_vd19_clearance_heading_amp'
# Deliberately pin the checkpoint reviewed on 2026-11-18, not an ongoing run.
DEFAULT_CHECKPOINT = ROOT / 'logs/rsl_rl/b2_z1_vd19_clearance_heading_amp/2026-11-18_09-50-39_vd19_from_vd14_long_20261118/model_4250.pt'


def load_source(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


posture = load_source('vd19_posture_evaluation', ROOT / 'scripts/diagnostics/vd14_play_contract.py')
package = types.ModuleType('vd19_eval_assets')
package.__path__ = [str(ASSETS)]
sys.modules[package.__name__] = package
contract = load_source('vd19_eval_assets.vd19_contract', ASSETS / 'vd19_contract.py')
URDF, TCP_POSITION = posture.URDF, posture.TCP_POSITION
STARTUP_PROFILE, WORK_DISTANCE_M = posture.STARTUP_PROFILE, posture.WORK_DISTANCE_M


def validate_refinement_checkpoint(checkpoint, agent, saved, profile):
    state = posture.validate_posture_checkpoint(
        checkpoint, agent, saved, profile, expected_experiment=EXPERIMENT)
    expected = contract.refinement_profile()
    if (checkpoint.get('vd19_refinement_profile') != expected
            or saved.get('vd19_refinement_profile') != expected):
        raise ValueError('VD19 checkpoint/current/saved refinement profiles differ')
    for name in ('vd15_gait_profile', 'vd16_balance_profile', 'vd17_reference_profile', 'vd18_tracking_profile'):
        if checkpoint.get(name) or saved.get(name):
            raise ValueError('VD19 must retain VD14 objectives, not ' + name)
    rewards = saved.get('rewards', {})
    for name, function, weight, command, settings in (
        ('vd19_swing_clearance_200hz', 'vd15_rewards:PhysicsRateSwingClearance',
         expected['clearance_weight'], 'base_velocity', contract.swing_measurement_profile()),
        ('vd19_working_yaw', 'vd19_rewards:working_yaw_penalty',
         expected['yaw_weight'], 'ee_target', expected),
    ):
        term = rewards.get(name, {})
        params = term.get('params', {})
        if (term.get('func') != 'b2_z1.tasks.manager_based.b2_z1.mdp.' + function
                or term.get('weight') != weight or params.get('profile') != settings
                or params.get('command_name') != command
                or params.get('asset_cfg', {}).get('name') != 'robot'):
            raise ValueError('VD19 saved actual refinement reward differs: ' + name)
    params = rewards['vd19_swing_clearance_200hz']['params']
    for key, name in (('asset_cfg', 'robot'), ('sensor_cfg', 'contact_forces')):
        selector = params.get(key, {})
        if (selector.get('name') != name or selector.get('body_names') != expected['foot_names']
                or selector.get('preserve_order') is not True):
            raise ValueError('VD19 saved measured foot selector differs: ' + key)
    for name, weight in {
        'arm_deviation': -.1, 'end_effector_orientation_error': -.4,
        'vd9_foot_descent_200hz': -2., 'vd11_foot_impact_200hz': -.5,
        'vd11_world_tcp_highpass_200hz': -.3,
    }.items():
        if rewards.get(name, {}).get('weight') != weight:
            raise ValueError('VD19 must preserve VD14 reward: ' + name)
    return state
