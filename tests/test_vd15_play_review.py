"""CPU-only checks for evaluation identity and recorded MuJoCo sample phase."""
from copy import deepcopy
import gzip
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts/diagnostics'))
import vd15_play_contract as identity
from review_vd15_stage import read_trace


class EvaluationIdentity(unittest.TestCase):
    def fixture(self):
        profile = identity.contract.gait_profile()
        checkpoint = {'vd15_gait_profile': deepcopy(profile)}
        saved = {'vd15_gait_profile': deepcopy(profile), 'rewards': {}}
        for term, function, weight in (
            ('vd15_swing_clearance_200hz', 'PhysicsRateSwingClearance', 'clearance_weight'),
            ('vd15_gait_rhythm_200hz', 'PhysicsRateGaitRhythm', 'rhythm_weight'),
        ):
            saved['rewards'][term] = dict(
                func='b2_z1.tasks.manager_based.b2_z1.mdp.vd15_rewards:' + function,
                weight=profile[weight], params=dict(profile=deepcopy(profile), command_name='base_velocity',
                    asset_cfg=dict(name='robot', body_names=profile['foot_names'], preserve_order=True),
                    sensor_cfg=dict(name='contact_forces', body_names=profile['foot_names'], preserve_order=True)))
        return checkpoint, saved

    def test_inherited_identity_receives_actual_vd15_experiment(self):
        checkpoint, saved = self.fixture()
        with patch.object(identity.posture, 'validate_posture_checkpoint', return_value={'validated': True}) as parent:
            result = identity.validate_gait_checkpoint(checkpoint, {}, saved, {})
        self.assertEqual(result, {'validated': True})
        self.assertEqual(parent.call_args.kwargs, {'expected_experiment': identity.EXPERIMENT})
        self.assertEqual(identity.DEFAULT_CHECKPOINT.name, 'model_7999.pt')
        self.assertIn(identity.EXPERIMENT, str(identity.DEFAULT_CHECKPOINT))

    def test_bad_inherited_identity_is_not_bypassed(self):
        checkpoint, saved = self.fixture()
        with self.assertRaisesRegex(ValueError, 'actual .*vd15'):
            identity.validate_gait_checkpoint(checkpoint, {}, saved, {})

    def test_stale_profile_actual_reward_and_selector_are_rejected(self):
        for mutation in ('profile', 'weight', 'function', 'command', 'selector'):
            checkpoint, saved = self.fixture()
            term = saved['rewards']['vd15_gait_rhythm_200hz']
            if mutation == 'profile':
                checkpoint['vd15_gait_profile']['clearance_target_m'] = .04
            elif mutation == 'weight':
                term['weight'] = -100.
            elif mutation == 'function':
                term['func'] = 'wrong:function'
            elif mutation == 'command':
                term['params']['command_name'] = 'wrong'
            else:
                term['params']['sensor_cfg']['preserve_order'] = False
            with self.subTest(mutation=mutation), patch.object(identity.posture, 'validate_posture_checkpoint'), self.assertRaises(ValueError):
                identity.validate_gait_checkpoint(checkpoint, {}, saved, {})


class RecordedPhase(unittest.TestCase):
    def test_native_force_is_aligned_to_previous_end_state(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory / 'manifest.json').write_text(json.dumps(dict(checkpoint='synthetic', checkpoint_sha256='test', iteration=0)))
            (directory / 'summary.json').write_text('{}')
            rows = []
            for i in range(3):
                rows.append(dict(time_s=(i+1)*.005,
                    foot_position_world_m=np.full((4, 3), i+1).tolist(),
                    foot_force_world_n=np.full((4, 3), (i+1)*10).tolist(),
                    foot_velocity_world_m_s=np.zeros((4, 3)).tolist(), tcp_position_w_m=[0., 0., 0.],
                    tcp_target_w_50hz_zoh_m=[0., 0., 0.], base_position_w_m=[0., 0., .5],
                    base_quaternion_wxyz=[1., 0., 0., 0.], gun_axis_error_rad=0.))
            with gzip.open(directory / 'physics_200hz.jsonl.gz', 'wt') as stream:
                stream.write(''.join(json.dumps(row) + '\n' for row in rows))
            with gzip.open(directory / 'actor_50hz.jsonl.gz', 'wt') as stream:
                stream.write(json.dumps(dict(time_s=0., observation=[.4, 0., 0.])) + '\n')
            trace = read_trace(directory)
            self.assertEqual(trace['simulator'], 'mujoco')
            np.testing.assert_allclose(trace['data']['times'], [.005, .01])
            np.testing.assert_allclose(trace['data']['foot'][:, 0, 0], [1., 2.])
            np.testing.assert_allclose(trace['data']['force'][:, 0, 0], [20., 30.])
            np.testing.assert_allclose(trace['data']['command'], [[.4, 0., 0.]] * 2)


if __name__ == '__main__':
    unittest.main()
