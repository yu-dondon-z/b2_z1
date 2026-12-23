"""VD24 Z1 load distribution and checkpoint provenance."""

from pathlib import Path
import xml.etree.ElementTree as ET

import torch


EXPERIMENT = "b2_z1_vd24_light_tool_amp"
PARENT_SHA256 = "9f087690e4f2ddb158f840879aa458fe523828315393c8c47dfe05fdabb4cb62"
BARE = Path(__file__).parent / "b2_z1/b2_z1_vd3_zero_gun.urdf"


def load_profile():
    return dict(version="VD24", mass_kg=[0.6, 1.5], center_from_clamp_m=[0.1, 0.3],
                inertia_scale=[0.8, 1.2], length_m=1.1, tip_from_clamp_m=0.75,
                effort_nm={"z1_motor1": 30., "z1_motor2": 55.},
                speed_std_mps=0.05, speed_weight=1.0, height_std_m=0.015, height_weight=3.0)


def combined_properties(mass, center_from_clamp, scale):
    inertial = ET.parse(BARE).find("link[@name='link06']/inertial")
    bare_mass = float(inertial.find("mass").get("value"))
    bare_center = mass.new_tensor([float(value) for value in inertial.find("origin").get("xyz").split()])
    entries = inertial.find("inertia")
    bare_tensor = mass.new_tensor([[float(entries.get("i" + min(row, col) + max(row, col)))
                                    for col in "xyz"] for row in "xyz"])
    center = mass.new_tensor([.075, 0., .1]).repeat(len(mass), 1)
    center[:, 0] += center_from_clamp
    total = bare_mass + mass
    combined = (bare_mass * bare_center + mass[:, None] * center) / total[:, None]
    radii_squared = .028 ** 2 + .026 ** 2
    transverse = (3 * radii_squared + 1.1 ** 2) / 12
    moments = (mass * scale)[:, None] * mass.new_tensor([radii_squared / 2, transverse, transverse])
    offset = center - bare_center
    identity = torch.eye(3, dtype=mass.dtype, device=mass.device)
    shift = offset.square().sum(-1)[:, None, None] * identity - offset[:, :, None] * offset[:, None, :]
    inertia = bare_tensor + torch.diag_embed(moments) + (mass * bare_mass / total)[:, None, None] * shift
    return total, combined, inertia


def apply_loads(robot, profile):
    from isaaclab.utils.math import convert_quat, quat_from_matrix

    if profile != load_profile():
        raise ValueError("Unexpected VD24 training profile")
    view = robot.root_physx_view
    link = list(robot.body_names).index("link06")
    masses, centers, inertias = view.get_masses().clone(), view.get_coms().clone(), view.get_inertias().clone()
    count = len(masses)
    indices = torch.arange(count, device=masses.device)
    params = [masses.new_empty(count).uniform_(*profile[key])
              for key in ("mass_kg", "center_from_clamp_m", "inertia_scale")]
    total, center, inertia = combined_properties(*params)
    moments, axes = torch.linalg.eigh(inertia)
    if not torch.all(moments > 0):
        raise ValueError("VD24 tool inertia must be positive definite")
    order = axes.abs().argmax(dim=2)
    axes = axes.gather(2, order[:, None, :].expand_as(axes))
    axes = axes * axes.diagonal(dim1=1, dim2=2).sign()[:, None, :]
    moments = moments.gather(1, order)
    masses[:, link] = total
    centers[:, link, :3] = center
    centers[:, link, 3:] = convert_quat(quat_from_matrix(axes), to="xyzw")
    inertias[:, link] = torch.diag_embed(moments).flatten(1)
    view.set_masses(masses, indices)
    view.set_coms(centers, indices)
    view.set_inertias(inertias, indices)
    torch.testing.assert_close(view.get_masses(), masses, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(view.get_coms()[:, link, :3], center, atol=1e-5, rtol=0)
    expected = inertias.clone()
    expected[:, link] = inertia.flatten(1)
    torch.testing.assert_close(view.get_inertias(), expected, atol=1e-5, rtol=1e-4)
    for group, limit in profile["effort_nm"].items():
        actual = robot.data.joint_effort_limits[:, robot.actuators[group].joint_indices]
        torch.testing.assert_close(actual, torch.full_like(actual, limit))
    return dict(version="VD24", status="passed", profile=profile, environments=count,
                samples=dict(zip(("mass_kg", "center_from_clamp_m", "inertia_scale"),
                                 [values.tolist() for values in params])))


def validate_checkpoint(checkpoint, cfg, *, transfer, load_optimizer, restore_curriculum, digest):
    from . import vd22_contract

    vd22_contract.validate_environment(cfg)
    if load_optimizer == transfer or restore_curriculum == transfer:
        raise ValueError("VD24 transfer resets optimizer and curriculum, resume restores both")
    if cfg.vd24_load_profile != load_profile():
        raise ValueError("Invalid VD24 load profile")
    if transfer:
        if digest != PARENT_SHA256 or checkpoint.get("training_experiment_name") != vd22_contract.EXPERIMENT:
            raise ValueError("VD24 requires the reviewed VD22 model_5000.pt")
        vd22_contract.validate_checkpoint(checkpoint, cfg, transfer=False, load_optimizer=True, restore_curriculum=True)
    elif (checkpoint.get("training_experiment_name") != EXPERIMENT
          or checkpoint.get("vd24_load_profile") != cfg.vd24_load_profile
          or checkpoint.get("vd22_source_checkpoint", {}).get("sha256") != PARENT_SHA256
          or any(checkpoint.get(name) != getattr(cfg, name) for name in (
              "vd22_stage_profile", "vd22_speed_profile", "vd21_speed_profile", "vd20_alignment_profile",
              "vd14_posture_profile", "vd13_mount_profile", "vd12_geometry_profile"))):
        raise ValueError("VD24 resume requires a matching light-tool checkpoint")
