"""Assemble the VE1 B2 + ROKAE AR5-5_07R-W4C4A2 (right arm + 1.1 m hollow rod) URDF.

Preserves all historical B2+Z1 assets untouched. Uses the B2 body links/joints
from the repository's B2 URDF and mounts top payloads with clear dorsal spacing:
  1. Front head   : RoboSense Helios 16 3D LiDAR (optical center xyz=0.342,0,0.1785)
  2. Front-mid    : ROKAE LightCab LC-0103 control box (228.5x180x88 mm, 2.4 kg)
  3. Mid-rear     : ROKAE AR5-5_07R-W4C4A2 right arm (xyz=-0.075,0,0.09, yaw=pi),
                    with joint6 expanded to +/-90 deg and the VD13 1.1 m hollow rod
                    (2.93 kg, 750 mm tip / 350 mm rear) mounted along flange +Z.
  4. Rear deck    : Clean rectangular B2 dorsal user interface module (no plugs).
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

ASSETS = Path(__file__).resolve().parent
B2Z1_DIR = ASSETS / "b2_z1"
B2_SOURCE = B2Z1_DIR / "b2_z1_vd13_mount75.urdf"
AR5_DIR = B2Z1_DIR / "ar5_description"
AR5_SOURCE = AR5_DIR / "AR5-5_07R-W4C4A2.urdf.xacro"
HELIOS_MESH_REL = "sensors/robosense_helios_16.stl"
ROD_MESH_REL = "gun/meshes/vd10_hollow_tube.stl"
DESTINATION = B2Z1_DIR / "b2_ar5_ve1.urdf"

# Dorsal & head mounting geometry in B2 base_link frame (meters / radians).
HELIOS_OPTICAL_XYZ_M = (0.342, 0.0, 0.1785)
HELIOS_MASS_KG = 1.0
HELIOS_RADIUS_M = 0.050
HELIOS_HEIGHT_M = 0.100
HELIOS_OPTICAL_FROM_BASE_M = 0.0635

# ROKAE LightCab LC-0103 (manual p.28 & p.35-36): body 228.5 x 180 x 88 mm, bracket span 256.5 mm, ~2.4 kg.
CONTROL_BOX_XYZ_M = (0.135, 0.0, 0.088)
CONTROL_BOX_SIZE_XYZ_M = (0.180, 0.2285, 0.088)
CONTROL_BOX_BRACKET_Y_M = 0.2565
CONTROL_BOX_MASS_KG = 2.4

# ROKAE AR5-5_07R-W4C4A2 right arm base (diameter 113 mm): X span [-0.1315, -0.0185] m.
MOUNT_XYZ_M = (-0.075, 0.0, 0.090)
MOUNT_RPY_RAD = (0.0, 0.0, math.pi)
AR5_MODEL = "AR5-5_07R-W4C4A2"
AR5_PREFIX = "ar5"
JOINT6_LIMIT_RAD = math.pi / 2.0  # +/-90 deg wrist pitch per VE1 requirement.

# B2 dorsal user interface module (clean rectangular housing without top cylinders).
USER_IF_XYZ_M = (-0.220, 0.0, 0.088)
USER_IF_SIZE_XYZ_M = (0.090, 0.190, 0.027)

# VD13 measured 1.1 m hollow rod mounted along AR5 flange outward normal (+Z of ar5_link7).
# Clamp sits 100 mm radially along ar5_link7 -X (outer side of wrist when joint6 bends +90 deg)
# so the 350 mm rear tail clears ar5_link5/link6 without self-collision.
FLANGE_IN_LINK7_M = (0.0, 0.0, 0.097)
ROD_OUTER_RADIUS_M = 0.028
ROD_INNER_RADIUS_M = 0.026
ROD_LENGTH_M = 1.10
ROD_MASS_KG = 2.93
ROD_TIP_FROM_CLAMP_M = 0.75
ROD_REAR_FROM_CLAMP_M = 0.35
ROD_CLAMP_IN_LINK7_M = (-0.10, 0.0, FLANGE_IN_LINK7_M[2])
ROD_CENTRE_OFFSET_M = 0.5 * (ROD_TIP_FROM_CLAMP_M - ROD_REAR_FROM_CLAMP_M)  # +0.20 m along +Z
ROD_CENTRE_IN_LINK7_M = (
    ROD_CLAMP_IN_LINK7_M[0],
    ROD_CLAMP_IN_LINK7_M[1],
    ROD_CLAMP_IN_LINK7_M[2] + ROD_CENTRE_OFFSET_M,
)
TCP_IN_LINK7_M = (
    ROD_CLAMP_IN_LINK7_M[0],
    ROD_CLAMP_IN_LINK7_M[1],
    ROD_CLAMP_IN_LINK7_M[2] + ROD_TIP_FROM_CLAMP_M,
)
ROD_AXIAL_INERTIA = ROD_MASS_KG * (ROD_OUTER_RADIUS_M**2 + ROD_INNER_RADIUS_M**2) / 2.0
ROD_TRANSVERSE_INERTIA = (
    ROD_MASS_KG * (3.0 * (ROD_OUTER_RADIUS_M**2 + ROD_INNER_RADIUS_M**2) + ROD_LENGTH_M**2) / 12.0
)

_Z1_LINKS = {"link00", "link01", "link02", "link03", "link04", "link05", "link06"}
_Z1_JOINTS = {"joint0", "joint1", "joint2", "joint3", "joint4", "joint5", "joint6"}

# Tight analytical cylinder colliders derived from the measured AR5 STL bounds.
# Using primitives instead of 224k-triangle STL meshes enables GPU analytical
# GunRobotClearance checks (vd12_geometry.py) and ~3x faster PhysX simulation.
# ar5_link6 (tiny wrist yoke directly bolted to ar5_link7) omits a collider,
# mirroring Z1's link04/link05 so the rigidly side-clamped rod never self-flags.
_AR5_CYLINDER_COLLIDERS = {
    "ar5_base": ("0 0 0.052", 0.0565, 0.104),
    "ar5_link1": ("0 0 0.162", 0.057, 0.138),
    "ar5_link2": ("0 0 0.066", 0.058, 0.240),
    "ar5_link3": ("0 0 -0.043", 0.055, 0.180),
    "ar5_link4": ("0 0 0.045", 0.050, 0.180),
    "ar5_link5": ("0 0 -0.059", 0.043, 0.150),
    "ar5_link7": ("0 0 0.035", 0.042, 0.120),
}


def _usd_safe_ar5_name(name: str) -> str:
    """Replace hyphenated upstream model prefix with clean USD-safe 'ar5_' prefix."""
    prefix = f"{AR5_MODEL}_"
    if name.startswith(prefix):
        return f"{AR5_PREFIX}_{name[len(prefix):]}"
    return name.replace("-", "_")


def _local_tag(tag: str) -> str:
    return tag.split("}", 1)[-1] if "}" in tag else tag


def _total_mass(root: ET.Element) -> float:
    total = 0.0
    for link in root.findall("link"):
        mass = link.find("./inertial/mass")
        if mass is not None:
            total += float(mass.attrib["value"])
    return total


def _add_helios16(robot: ET.Element) -> dict:
    """Attach RoboSense Helios 16 3D LiDAR on B2 head deck."""
    link = ET.SubElement(robot, "link", name="helios16_link")
    cyl_z = 0.5 * HELIOS_HEIGHT_M - HELIOS_OPTICAL_FROM_BASE_M  # -0.0135 m
    puck_h = 0.010
    puck_z = -HELIOS_OPTICAL_FROM_BASE_M - 0.5 * puck_h

    vis = ET.SubElement(link, "visual", name="helios16_body_visual")
    ET.SubElement(vis, "origin", xyz="0 0 0", rpy="0 0 0")
    ET.SubElement(ET.SubElement(vis, "geometry"), "mesh", filename=HELIOS_MESH_REL, scale="0.001 0.001 0.001")
    ET.SubElement(vis, "material", name="helios_dark")

    puck = ET.SubElement(link, "visual", name="helios16_mount_puck")
    ET.SubElement(puck, "origin", xyz=f"0 0 {puck_z:.4f}", rpy="0 0 0")
    ET.SubElement(ET.SubElement(puck, "geometry"), "cylinder", radius="0.050", length=f"{puck_h:.4f}")
    ET.SubElement(puck, "material", name="mount_anodized")

    col = ET.SubElement(link, "collision", name="helios16_collision")
    ET.SubElement(col, "origin", xyz=f"0 0 {cyl_z:.4f}", rpy="0 0 0")
    ET.SubElement(
        ET.SubElement(col, "geometry"),
        "cylinder",
        radius=f"{HELIOS_RADIUS_M:.4f}",
        length=f"{HELIOS_HEIGHT_M:.4f}",
    )

    ixx = HELIOS_MASS_KG * (3.0 * HELIOS_RADIUS_M**2 + HELIOS_HEIGHT_M**2) / 12.0
    izz = 0.5 * HELIOS_MASS_KG * HELIOS_RADIUS_M**2
    iner = ET.SubElement(link, "inertial")
    ET.SubElement(iner, "origin", xyz=f"0 0 {cyl_z:.4f}", rpy="0 0 0")
    ET.SubElement(iner, "mass", value=f"{HELIOS_MASS_KG:.4f}")
    ET.SubElement(
        iner,
        "inertia",
        ixx=f"{ixx:.6f}",
        ixy="0",
        ixz="0",
        iyy=f"{ixx:.6f}",
        iyz="0",
        izz=f"{izz:.6f}",
    )

    joint = ET.SubElement(robot, "joint", name="joint_helios16", type="fixed")
    ET.SubElement(joint, "parent", link="base_link")
    ET.SubElement(joint, "child", link="helios16_link")
    ET.SubElement(
        joint,
        "origin",
        xyz=f"{HELIOS_OPTICAL_XYZ_M[0]:.4f} {HELIOS_OPTICAL_XYZ_M[1]:.4f} {HELIOS_OPTICAL_XYZ_M[2]:.4f}",
        rpy="0 0 0",
    )
    return {
        "model": "RoboSense RS-Helios-16P",
        "link": "helios16_link",
        "optical_center_xyz_m": list(HELIOS_OPTICAL_XYZ_M),
        "base_z_m": round(HELIOS_OPTICAL_XYZ_M[2] - HELIOS_OPTICAL_FROM_BASE_M, 4),
        "top_z_m": round(HELIOS_OPTICAL_XYZ_M[2] + HELIOS_HEIGHT_M - HELIOS_OPTICAL_FROM_BASE_M, 4),
        "x_span_m": [
            round(HELIOS_OPTICAL_XYZ_M[0] - HELIOS_RADIUS_M, 4),
            round(HELIOS_OPTICAL_XYZ_M[0] + HELIOS_RADIUS_M, 4),
        ],
        "diameter_m": 2.0 * HELIOS_RADIUS_M,
        "height_m": HELIOS_HEIGHT_M,
        "mass_kg": HELIOS_MASS_KG,
    }


def _add_control_box(robot: ET.Element) -> dict:
    """Attach ROKAE LightCab LC-0103 control box horizontally on B2 front-mid back."""
    sx, sy, sz = CONTROL_BOX_SIZE_XYZ_M
    link = ET.SubElement(robot, "link", name="ar5_control_box_link")

    body = ET.SubElement(link, "visual", name="lightcab_body")
    ET.SubElement(body, "origin", xyz=f"0 0 {0.5 * sz:.4f}", rpy="0 0 0")
    ET.SubElement(ET.SubElement(body, "geometry"), "box", size=f"{sx:.4f} {sy:.4f} {sz:.4f}")
    ET.SubElement(body, "material", name="lightcab_white")

    flange = ET.SubElement(link, "visual", name="lightcab_mount_plate")
    ET.SubElement(flange, "origin", xyz="0 0 0.0020", rpy="0 0 0")
    ET.SubElement(ET.SubElement(flange, "geometry"), "box", size=f"{sx:.4f} {CONTROL_BOX_BRACKET_Y_M:.4f} 0.0040")
    ET.SubElement(flange, "material", name="mount_anodized")

    panel = ET.SubElement(link, "visual", name="lightcab_io_panel")
    ET.SubElement(panel, "origin", xyz=f"{-0.5 * sx - 0.001:.4f} 0 {0.5 * sz:.4f}", rpy="0 0 0")
    ET.SubElement(ET.SubElement(panel, "geometry"), "box", size="0.0020 0.1950 0.0640")
    ET.SubElement(panel, "material", name="helios_dark")

    col = ET.SubElement(link, "collision", name="lightcab_collision")
    ET.SubElement(col, "origin", xyz=f"0 0 {0.5 * sz:.4f}", rpy="0 0 0")
    ET.SubElement(ET.SubElement(col, "geometry"), "box", size=f"{sx:.4f} {sy:.4f} {sz:.4f}")

    ixx = CONTROL_BOX_MASS_KG * (sy**2 + sz**2) / 12.0
    iyy = CONTROL_BOX_MASS_KG * (sx**2 + sz**2) / 12.0
    izz = CONTROL_BOX_MASS_KG * (sx**2 + sy**2) / 12.0
    iner = ET.SubElement(link, "inertial")
    ET.SubElement(iner, "origin", xyz=f"0 0 {0.5 * sz:.4f}", rpy="0 0 0")
    ET.SubElement(iner, "mass", value=f"{CONTROL_BOX_MASS_KG:.4f}")
    ET.SubElement(
        iner,
        "inertia",
        ixx=f"{ixx:.6f}",
        ixy="0",
        ixz="0",
        iyy=f"{iyy:.6f}",
        iyz="0",
        izz=f"{izz:.6f}",
    )

    joint = ET.SubElement(robot, "joint", name="joint_ar5_control_box", type="fixed")
    ET.SubElement(joint, "parent", link="base_link")
    ET.SubElement(joint, "child", link="ar5_control_box_link")
    ET.SubElement(
        joint,
        "origin",
        xyz=f"{CONTROL_BOX_XYZ_M[0]:.4f} {CONTROL_BOX_XYZ_M[1]:.4f} {CONTROL_BOX_XYZ_M[2]:.4f}",
        rpy="0 0 0",
    )
    return {
        "model": "ROKAE LightCab LC-0103",
        "link": "ar5_control_box_link",
        "mount_orientation": "horizontal_transverse (228.5 mm across Y, 180 mm along X)",
        "bottom_center_xyz_m": list(CONTROL_BOX_XYZ_M),
        "size_xyz_m": list(CONTROL_BOX_SIZE_XYZ_M),
        "x_span_m": [round(CONTROL_BOX_XYZ_M[0] - 0.5 * sx, 4), round(CONTROL_BOX_XYZ_M[0] + 0.5 * sx, 4)],
        "y_span_m": [round(-0.5 * sy, 4), round(0.5 * sy, 4)],
        "z_span_m": [round(CONTROL_BOX_XYZ_M[2], 4), round(CONTROL_BOX_XYZ_M[2] + sz, 4)],
        "mass_kg": CONTROL_BOX_MASS_KG,
    }


def _add_b2_user_interface(robot: ET.Element) -> dict:
    """Add clean rectangular 3D block for B2 dorsal user interface (no top cylinders)."""
    sx, sy, sz = USER_IF_SIZE_XYZ_M
    link = ET.SubElement(robot, "link", name="b2_user_interface_link")

    base_box = ET.SubElement(link, "visual", name="user_if_housing")
    ET.SubElement(base_box, "origin", xyz=f"0 0 {0.5 * sz:.4f}", rpy="0 0 0")
    ET.SubElement(ET.SubElement(base_box, "geometry"), "box", size=f"{sx:.4f} {sy:.4f} {sz:.4f}")
    ET.SubElement(base_box, "material", name="mount_anodized")

    top_plate = ET.SubElement(link, "visual", name="user_if_top_plate")
    ET.SubElement(top_plate, "origin", xyz=f"0 0 {sz + 0.0010:.4f}", rpy="0 0 0")
    ET.SubElement(ET.SubElement(top_plate, "geometry"), "box", size=f"{sx - 0.008:.4f} {sy - 0.008:.4f} 0.0020")
    ET.SubElement(top_plate, "material", name="helios_dark")

    total_h = sz + 0.002
    col = ET.SubElement(link, "collision", name="user_if_collision")
    ET.SubElement(col, "origin", xyz=f"0 0 {0.5 * total_h:.4f}", rpy="0 0 0")
    ET.SubElement(ET.SubElement(col, "geometry"), "box", size=f"{sx:.4f} {sy:.4f} {total_h:.4f}")

    iner = ET.SubElement(link, "inertial")
    ET.SubElement(iner, "origin", xyz=f"0 0 {0.5 * sz:.4f}", rpy="0 0 0")
    ET.SubElement(iner, "mass", value="0.001")
    ET.SubElement(iner, "inertia", ixx="1e-6", ixy="0", ixz="0", iyy="1e-6", iyz="0", izz="1e-6")

    joint = ET.SubElement(robot, "joint", name="joint_b2_user_interface", type="fixed")
    ET.SubElement(joint, "parent", link="base_link")
    ET.SubElement(joint, "child", link="b2_user_interface_link")
    ET.SubElement(
        joint,
        "origin",
        xyz=f"{USER_IF_XYZ_M[0]:.4f} {USER_IF_XYZ_M[1]:.4f} {USER_IF_XYZ_M[2]:.4f}",
        rpy="0 0 0",
    )
    return {
        "model": "Unitree B2 Dorsal User Interface Module (clean box)",
        "link": "b2_user_interface_link",
        "bottom_center_xyz_m": list(USER_IF_XYZ_M),
        "size_xyz_m": [sx, sy, round(total_h, 4)],
        "x_span_m": [round(USER_IF_XYZ_M[0] - 0.5 * sx, 4), round(USER_IF_XYZ_M[0] + 0.5 * sx, 4)],
        "y_span_m": [round(-0.5 * sy, 4), round(0.5 * sy, 4)],
        "z_span_m": [round(USER_IF_XYZ_M[2], 4), round(USER_IF_XYZ_M[2] + total_h, 4)],
        "note": "Flat rectangular dorsal interface housing without top cylinders; native mass already in base_link",
    }


def _merge_rod_into_link7(link7: ET.Element) -> dict:
    """Fold the 1.1 m hollow rod (VD13 mount75 spec) into ar5_link7 along flange +Z."""
    inertial = link7.find("inertial")
    old_mass = float(inertial.find("mass").attrib["value"])
    old_com = [float(v) for v in inertial.find("origin").attrib["xyz"].split()]
    rod_com = list(ROD_CENTRE_IN_LINK7_M)
    total_mass = old_mass + ROD_MASS_KG
    combined_com = [(old_mass * old_com[i] + ROD_MASS_KG * rod_com[i]) / total_mass for i in range(3)]

    orig_in = inertial.find("inertia")
    old_tensor = [
        [float(orig_in.attrib["i" + min("xyz"[i], "xyz"[j]) + max("xyz"[i], "xyz"[j])]) for j in range(3)]
        for i in range(3)
    ]
    # Rod axis is along ar5_link7 +Z -> axial inertia on Z, transverse inertia on X & Y.
    rod_tensor = [
        [ROD_TRANSVERSE_INERTIA, 0.0, 0.0],
        [0.0, ROD_TRANSVERSE_INERTIA, 0.0],
        [0.0, 0.0, ROD_AXIAL_INERTIA],
    ]
    tensor = [[old_tensor[i][j] + rod_tensor[i][j] for j in range(3)] for i in range(3)]
    for mass, com in ((old_mass, old_com), (ROD_MASS_KG, rod_com)):
        d = [com[i] - combined_com[i] for i in range(3)]
        dist_sq = sum(v * v for v in d)
        for i in range(3):
            for j in range(3):
                tensor[i][j] += mass * ((dist_sq if i == j else 0.0) - d[i] * d[j])

    inertial.find("origin").attrib["xyz"] = " ".join(f"{v:.17g}" for v in combined_com)
    inertial.find("mass").attrib["value"] = f"{total_mass:.17g}"
    for i, j in ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)):
        orig_in.attrib["i" + "xyz"[i] + "xyz"[j]] = f"{tensor[i][j]:.17g}"

    centre_xyz = " ".join(f"{v:.6g}" for v in ROD_CENTRE_IN_LINK7_M)
    # Visual clamp bridge connecting flange center (0,0,0.097) to rod clamp (-0.10,0,0.097).
    clamp = ET.SubElement(link7, "visual", name="ve1_rod_clamp_visual")
    ET.SubElement(clamp, "origin", xyz=f"{0.5 * ROD_CLAMP_IN_LINK7_M[0]:.4f} 0 {FLANGE_IN_LINK7_M[2]:.4f}", rpy="0 0 0")
    ET.SubElement(ET.SubElement(clamp, "geometry"), "box", size="0.1000 0.0560 0.0440")
    ET.SubElement(clamp, "material", name="mount_anodized")

    # Hollow rod visual mesh: native STL axis is local +X; pitch -pi/2 maps +X -> +Z (flange normal).
    vis = ET.SubElement(link7, "visual", name="ve1_hollow_rod_visual")
    ET.SubElement(vis, "origin", xyz=centre_xyz, rpy=f"0 {-math.pi / 2.0:.16g} 0")
    ET.SubElement(ET.SubElement(vis, "geometry"), "mesh", filename=ROD_MESH_REL)
    ET.SubElement(vis, "material", name="rod_steel")

    # Cylinder collision is natively along +Z (exact match to flange normal).
    # Keep the historical collider name 'vd10_hollow_gun_collision' so vd12_geometry.py
    # GunRobotClearance recognizes the rod automatically without changing VD12 math.
    col = ET.SubElement(link7, "collision", name="vd10_hollow_gun_collision")
    ET.SubElement(col, "origin", xyz=centre_xyz, rpy="0 0 0")
    ET.SubElement(
        ET.SubElement(col, "geometry"),
        "cylinder",
        radius=f"{ROD_OUTER_RADIUS_M:.4f}",
        length=f"{ROD_LENGTH_M:.4f}",
    )

    return {
        "mesh": ROD_MESH_REL,
        "axis_in_link7": [0, 0, 1],
        "length_m": ROD_LENGTH_M,
        "outer_diameter_m": 2.0 * ROD_OUTER_RADIUS_M,
        "inner_diameter_m": 2.0 * ROD_INNER_RADIUS_M,
        "mass_kg": ROD_MASS_KG,
        "clamp_in_link7_m": list(ROD_CLAMP_IN_LINK7_M),
        "tip_from_clamp_m": ROD_TIP_FROM_CLAMP_M,
        "rear_from_clamp_m": ROD_REAR_FROM_CLAMP_M,
        "centre_in_link7_m": list(ROD_CENTRE_IN_LINK7_M),
        "tcp_in_link7_m": list(TCP_IN_LINK7_M),
        "link7_combined_mass_kg": round(total_mass, 6),
        "link7_combined_com_m": [round(v, 6) for v in combined_com],
    }


def build_urdf() -> tuple[bytes, dict]:
    b2_tree = ET.parse(B2_SOURCE)
    b2_root = b2_tree.getroot()
    ar5_tree = ET.parse(AR5_SOURCE)
    ar5_root = ar5_tree.getroot()

    robot = ET.Element("robot", name="b2_ar5_ve1")

    # 1. Copy B2 links & joints (exclude Z1 arm).
    b2_mass = 0.0
    for elem in list(b2_root):
        tag = _local_tag(elem.tag)
        name = elem.attrib.get("name", "")
        if tag == "link" and name in _Z1_LINKS:
            continue
        if tag == "joint" and name in _Z1_JOINTS:
            continue
        if tag in ("link", "joint", "material"):
            copied = copy.deepcopy(elem)
            robot.append(copied)
            if tag == "link":
                m = copied.find("./inertial/mass")
                if m is not None:
                    b2_mass += float(m.attrib["value"])

    # 2. Define clean visual materials.
    for m_name, rgba in (
        ("rokae_white", "0.92 0.92 0.94 1.0"),
        ("lightcab_white", "0.96 0.96 0.97 1.0"),
        ("helios_dark", "0.14 0.15 0.18 1.0"),
        ("mount_anodized", "0.26 0.28 0.31 1.0"),
        ("rod_steel", "0.70 0.72 0.76 1.0"),
    ):
        mat = ET.SubElement(robot, "material", name=m_name)
        ET.SubElement(mat, "color", rgba=rgba)

    # 3. Attach RoboSense Helios 16 on head, LightCab on front-mid back, and B2 user interface on rear back.
    helios_info = _add_helios16(robot)
    control_box_info = _add_control_box(robot)
    user_if_info = _add_b2_user_interface(robot)

    # 4. Fixed dorsal mount joint0 for AR5 right arm.
    mount_joint = ET.SubElement(robot, "joint", name="joint0", type="fixed")
    ET.SubElement(mount_joint, "parent", link="base_link")
    ET.SubElement(mount_joint, "child", link=f"{AR5_PREFIX}_base")
    ET.SubElement(
        mount_joint,
        "origin",
        xyz=f"{MOUNT_XYZ_M[0]:.6g} {MOUNT_XYZ_M[1]:.6g} {MOUNT_XYZ_M[2]:.6g}",
        rpy=f"{MOUNT_RPY_RAD[0]:.16g} {MOUNT_RPY_RAD[1]:.16g} {MOUNT_RPY_RAD[2]:.16g}",
    )

    # 5. Append AR5 links & joints (skip world, fixed world joint, transmissions, xacro).
    ar5_mass = 0.0
    arm_joints = []
    rod_info = None
    prefix_pkg = f"package://rokae_description/meshes/{AR5_MODEL}/visual/"
    local_mesh_prefix = "ar5_description/meshes/visual/"

    for elem in list(ar5_root):
        tag = _local_tag(elem.tag)
        name = elem.attrib.get("name", "")
        if tag not in ("link", "joint"):
            continue
        if tag == "link" and name == "world":
            continue
        if tag == "joint" and name == "fixed":
            continue

        copied = copy.deepcopy(elem)
        copied.attrib["name"] = _usd_safe_ar5_name(name)
        if tag == "link":
            # Replace raw STL collision meshes with analytical cylinder primitives.
            for old_col in list(copied.findall("collision")):
                copied.remove(old_col)
            if copied.attrib["name"] in _AR5_CYLINDER_COLLIDERS:
                c_xyz, c_rad, c_len = _AR5_CYLINDER_COLLIDERS[copied.attrib["name"]]
                col_el = ET.SubElement(copied, "collision", name=f"{copied.attrib['name']}_collision")
                ET.SubElement(col_el, "origin", xyz=c_xyz, rpy="0 0 0")
                ET.SubElement(
                    ET.SubElement(col_el, "geometry"),
                    "cylinder",
                    radius=f"{c_rad:.4f}",
                    length=f"{c_len:.4f}",
                )
            for mesh in copied.findall(".//mesh"):
                fn = mesh.attrib.get("filename", "")
                if fn.startswith(prefix_pkg):
                    part_file = fn[len(prefix_pkg) :]
                    if part_file.startswith(f"{AR5_MODEL}_"):
                        part_file = f"ar5_07r_{part_file[len(AR5_MODEL) + 1:]}"
                    mesh.attrib["filename"] = local_mesh_prefix + part_file
            for m_el in copied.findall("./visual/material"):
                if m_el.attrib.get("name") == "white":
                    m_el.attrib["name"] = "rokae_white"
            if copied.attrib["name"] == f"{AR5_PREFIX}_link7":
                rod_info = _merge_rod_into_link7(copied)
            m = copied.find("./inertial/mass")
            if m is not None:
                ar5_mass += float(m.attrib["value"])
        elif tag == "joint":
            for ref in ("parent", "child"):
                node = copied.find(ref)
                if node is not None and "link" in node.attrib:
                    node.attrib["link"] = _usd_safe_ar5_name(node.attrib["link"])
            if copied.attrib["name"] == f"{AR5_PREFIX}_tcp_joint":
                orig = copied.find("origin")
                if orig is not None:
                    orig.attrib["xyz"] = " ".join(f"{v:.6g}" for v in TCP_IN_LINK7_M)
            if copied.attrib.get("type") == "revolute":
                lim = copied.find("limit")
                if copied.attrib["name"] == "joint6" and lim is not None:
                    lim.attrib["lower"] = f"{-JOINT6_LIMIT_RAD:.4f}"
                    lim.attrib["upper"] = f"{JOINT6_LIMIT_RAD:.4f}"
                axis = copied.find("axis")
                orig = copied.find("origin")
                arm_joints.append(
                    {
                        "name": copied.attrib["name"],
                        "origin_xyz": orig.attrib.get("xyz", "0 0 0") if orig is not None else "0 0 0",
                        "axis": axis.attrib.get("xyz", "") if axis is not None else "",
                        "lower": float(lim.attrib["lower"]) if lim is not None else None,
                        "upper": float(lim.attrib["upper"]) if lim is not None else None,
                        "effort": float(lim.attrib["effort"]) if lim is not None else None,
                        "velocity": float(lim.attrib["velocity"]) if lim is not None else None,
                    }
                )
        robot.append(copied)

    ET.indent(robot, space="  ")
    xml_bytes = ET.tostring(robot, encoding="utf-8", xml_declaration=True) + b"\n"

    ar5_base_r = 0.0565
    manifest = {
        "version": "VE1 B2+AR5 right arm (J6 +/-90 deg) + 1.1m rod + Helios 16 + LightCab",
        "arm_model": AR5_MODEL,
        "arm_side": "right",
        "arm_dof": len(arm_joints),
        "mount_parent_link": "base_link",
        "mount_child_link": f"{AR5_PREFIX}_base",
        "mount_xyz_m": list(MOUNT_XYZ_M),
        "mount_rpy_rad": list(MOUNT_RPY_RAD),
        "arm_base_x_span_m": [round(MOUNT_XYZ_M[0] - ar5_base_r, 4), round(MOUNT_XYZ_M[0] + ar5_base_r, 4)],
        "gap_lidar_to_control_box_m": round(helios_info["x_span_m"][0] - control_box_info["x_span_m"][1], 4),
        "gap_control_box_to_arm_base_m": round(control_box_info["x_span_m"][0] - (MOUNT_XYZ_M[0] + ar5_base_r), 4),
        "gap_arm_base_to_user_interface_m": round((MOUNT_XYZ_M[0] - ar5_base_r) - user_if_info["x_span_m"][1], 4),
        "helios16": helios_info,
        "control_box": control_box_info,
        "b2_user_interface": user_if_info,
        "end_effector_rod": rod_info,
        "flange_in_link7_m": list(FLANGE_IN_LINK7_M),
        "tcp_link": f"{AR5_PREFIX}_tcp",
        "tcp_in_link7_m": list(TCP_IN_LINK7_M),
        "b2_mass_kg": round(b2_mass, 6),
        "helios16_mass_kg": HELIOS_MASS_KG,
        "control_box_mass_kg": CONTROL_BOX_MASS_KG,
        "ar5_with_rod_mass_kg": round(ar5_mass, 6),
        "total_mass_kg": round(_total_mass(robot), 6),
        "b2_source_sha256": hashlib.sha256(B2_SOURCE.read_bytes()).hexdigest(),
        "ar5_source_sha256": hashlib.sha256(AR5_SOURCE.read_bytes()).hexdigest(),
        "helios_mesh_sha256": hashlib.sha256((B2Z1_DIR / HELIOS_MESH_REL).read_bytes()).hexdigest(),
        "rod_mesh_sha256": hashlib.sha256((B2Z1_DIR / ROD_MESH_REL).read_bytes()).hexdigest(),
        "urdf_sha256": hashlib.sha256(xml_bytes).hexdigest(),
        "arm_joints": arm_joints,
    }
    return xml_bytes, manifest


def generate(overwrite: bool = True) -> dict:
    xml_bytes, manifest = build_urdf()
    manifest_bytes = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
    for path, data in (
        (DESTINATION, xml_bytes),
        (DESTINATION.with_suffix(".manifest.json"), manifest_bytes),
    ):
        if not overwrite and path.exists() and path.read_bytes() != data:
            raise FileExistsError(f"Refusing to overwrite {path}")
        path.write_bytes(data)
    return manifest


if __name__ == "__main__":
    print(json.dumps(generate(), indent=2))
