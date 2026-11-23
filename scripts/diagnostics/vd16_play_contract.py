"""VD16 evaluation identity, including actual saved balance/landing rewards."""
import importlib.util
from pathlib import Path
import sys
import types

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / 'source/b2_z1/b2_z1/assets'
EXPERIMENT = 'b2_z1_vd16_load_balance_amp'
DEFAULT_CHECKPOINT = ROOT / 'logs/rsl_rl/b2_z1_vd16_load_balance_amp/2026-11-17_09-11-39_vd16_load_balance_resume/model_6599.pt'


def load_source(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


gait = load_source('vd16_gait_evaluation', ROOT / 'scripts/diagnostics/vd15_play_contract.py')
package = types.ModuleType('vd16_eval_assets')
package.__path__ = [str(ASSETS)]
sys.modules[package.__name__] = package
contract = load_source('vd16_eval_assets.vd16_contract', ASSETS / 'vd16_contract.py')
URDF, TCP_POSITION = gait.URDF, gait.TCP_POSITION
STARTUP_PROFILE, WORK_DISTANCE_M = gait.STARTUP_PROFILE, gait.WORK_DISTANCE_M


def validate_balance_checkpoint(checkpoint, agent, saved, profile):
    state = gait.validate_gait_checkpoint(
        checkpoint, agent, saved, profile, expected_experiment=EXPERIMENT)
    expected = contract.balance_profile()
    if (checkpoint.get('vd16_balance_profile') != expected
            or saved.get('vd16_balance_profile') != expected):
        raise ValueError('VD16 checkpoint/current/saved balance profiles differ')
    rewards = saved.get('rewards', {})
    for name, function, weight, command in (
        ('vd16_gun_load_lateral', 'gun_load_lateral_penalty', 'gun_lateral_weight', 'ee_target'),
        ('vd16_gait_balance_200hz', 'PhysicsRateGaitBalance', 'balance_weight', 'base_velocity'),
    ):
        term = rewards.get(name, {})
        params = term.get('params', {})
        if (term.get('func') != 'b2_z1.tasks.manager_based.b2_z1.mdp.vd16_rewards:' + function
                or term.get('weight') != expected[weight] or params.get('profile') != expected
                or params.get('command_name') != command
                or params.get('asset_cfg', {}).get('name') != 'robot'):
            raise ValueError('VD16 saved actual balance reward differs: ' + name)
    params = rewards['vd16_gait_balance_200hz']['params']
    gp = contract.vd15_contract.gait_profile()
    if params.get('gait_profile') != gp:
        raise ValueError('VD16 saved measured gait profile differs')
    for key, name in (('asset_cfg', 'robot'), ('sensor_cfg', 'contact_forces')):
        selector = params.get(key, {})
        if (selector.get('name') != name or selector.get('body_names') != gp['foot_names']
                or selector.get('preserve_order') is not True):
            raise ValueError('VD16 saved measured gait selector differs: ' + key)
    for name, function, weight, settings in (
        ('vd9_foot_descent_200hz', 'vd9_rewards:PhysicsRateFootDescent', 'descent_weight',
         dict(band=.12, speed_limit=.35, scale=.50, active_after=2.)),
        ('vd11_foot_impact_200hz', 'vd11_rewards:PhysicsRateFootImpact', 'impact_weight',
         dict(force_limit=300., force_scale=200., window_s=.05, contact_threshold=10.,
              airborne_duration=.02, active_after=2.)),
    ):
        term = rewards.get(name, {})
        if (term.get('func') != 'b2_z1.tasks.manager_based.b2_z1.mdp.' + function
                or term.get('weight') != expected[weight]
                or any(term.get('params', {}).get(k) != v for k, v in settings.items())):
            raise ValueError('VD16 saved actual landing reward differs: ' + name)
    return state
