"""Simulation-only lead-in for a visible, initially straight, finite tape.
No hardware entry points or ground-truth inputs. The same operator start
event is required. Steering uses the measured near end of the front line.
"""

from collections import deque
import numpy as np
from vision_timing import VISION_MAX_CAPTURE_AGE_S
from vd24_balance import Balance
from vd5_visual_control import quaternion_from_matrix
from front_geometry import _independent_front_plane


def front_fit(front):
    _independent_front_plane(front)
    pts = np.asarray(front["points_b"], dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 6 or not np.isfinite(pts).all():
        raise ValueError("invalid front geometry")
    pts = pts[np.argsort(pts[:, 0])]
    x, y = pts[:, 0], pts[:, 1]
    use = x <= x[0] + 1.0
    if use.sum() < 6 or np.ptp(x[use]) < 0.50:
        raise ValueError("insufficient front lead-in span")
    k, b = np.polyfit(x[use], y[use], 1)
    residual = np.abs(y[use] - k * x[use] - b)
    if np.percentile(residual, 90) > 0.016 or abs(k) > 0.46 or abs(b) > 0.44:
        raise ValueError("front approach outside straight capture bounds")
    return float(k), float(b), float(x[0])


class LeadBalance(Balance):
    """Retain the entry arm command until dual evidence; start the original fade then."""

    released = None

    def submit(self, session, now, q, prior, raw):
        if session.mode != "tracking":
            return super().submit(session, now, q, prior, raw)
        if self.released is None:
            self.time = now
            return self.hold.copy()
        from types import SimpleNamespace

        arm_clock = SimpleNamespace(mode=session.mode, policy_started=self.released)
        return super().submit(arm_clock, now, q, prior, raw)


class LeadIn:
    def __init__(self, pipe, engine):
        self.engine = engine
        engine.balance = LeadBalance()
        self.pipe = pipe
        self.last = None
        self.last_front = None
        self.valid_count = 0
        self.matched = 0
        self.start_time = None
        self.heading = 0.0
        self.history = deque(maxlen=65)
        self.k = self.b = 0.0
        self.yaw = 0.0
        self.lateral = 0.0
        self.reason = ""
        self.first_rear = None
        self.release = None
        self.rear_initially_clear = False

    def front(self, packet, sensor, now):
        if (
            sensor.get("fault", True)
            or sensor.get("repeated_moving_feedback")
            or not 0 <= now - sensor["b2_receipt"] <= 0.05
            or not 0 <= now - sensor["z1_receipt"] <= 0.1
            or self.engine.arm_degraded
        ):
            raise ValueError("unhealthy sensor")
        f, r = packet["front"], packet["rear"]
        stamp = f["capture_timestamp"]
        if not (
            f.get("valid")
            and 0 <= now - stamp <= VISION_MAX_CAPTURE_AGE_S
            and r.get("ground_plane_b") is not None
            and f["sequence"] == r["sequence"]
            and f["capture_generation"]
            == r["capture_generation"]
            == packet["capture_generation"]
            and abs(stamp - r["capture_timestamp"]) <= 0.04
            and 0 <= now - r["capture_timestamp"] <= VISION_MAX_CAPTURE_AGE_S
        ):
            raise ValueError("front or depth frame unavailable")
        seq = f["sequence"]
        ident = (f["capture_generation"], seq, stamp)
        if self.last != ident:
            if self.last and (
                self.last[0] != ident[0] or seq <= self.last[1] or stamp <= self.last[2]
            ):
                raise ValueError("camera identity changed")
            k, b, x = front_fit(f)
            if self.start_time is None:
                # Reject an already truncated start or a changing initial tangent.
                if not 1.27 < x < 2.36:
                    raise ValueError("front start outside acquisition window")
                if self.last_front and (
                    abs(k - self.k) > 0.07
                    or abs(b - self.b) > 0.07
                    or abs(x - self.last_front) > 0.13
                ):
                    self.valid_count = 0
                self.valid_count += 1
            self.k, self.b, self.last_front = k, b, x
            prior = self.last
            self.last = ident
            matched = False
            if self.start_time is not None and packet["valid"] and r.get("valid"):
                a = np.array(r["points_b"])
                slope, off = np.polyfit(a[:, 0], a[:, 1], 1)
                # Independent rear evidence on the expected line, including an
                # observed transition from no rear stripe to one near-body stripe.
                matched = (
                    self.rear_initially_clear
                    and abs(slope - k) < 0.14
                    and abs(np.median(a[:, 1] - k * a[:, 0] - b)) < 0.090
                    and abs(off - self.pipe.perception.trailing_distance * slope)
                    < 0.075
                )
                if matched and self.first_rear is None:
                    self.first_rear = now
            elif (
                self.start_time is None
                and not r.get("valid")
                and not r.get("rear_near_anchors")
            ):
                self.rear_initially_clear = True
            self.matched = (
                (1 + (self.matched if prior and seq == prior[1] + 1 else 0))
                if matched
                else 0
            )
        if self.start_time is not None and now - self.start_time > 19.0:
            raise ValueError("approach timeout")
        self.heading += float(sensor["gyro_b"][2]) * 0.02
        self.history.append((now, self.heading))
        # Use gyro increments to turn a delayed camera tangent into today's
        # heading. No simulated base position or tape location enters steering.
        cap = min(self.history, key=lambda p: abs(p[0] - stamp))[1]
        angle = np.arctan(self.k) - (self.heading - cap)
        offset = self.b / np.hypot(1, self.k)
        # After capture, prioritise parallel alignment. Steering on the
        # intercept alone leaves a yaw error multiplied by the long rear tool.
        elapsed = 0.0 if self.start_time is None else now - self.start_time
        gain = np.clip((elapsed - 5.0) / 5.0, 0.0, 1.0)
        lookahead = 0.57 + 0.58 * gain
        yaw = np.clip(
            (1.5 + gain) * (angle + np.arctan2(offset, lookahead)), -0.48, 0.48
        )
        self.yaw += 0.16 * (yaw - self.yaw)
        self.lateral += .08 * (np.clip(.65 * offset, -.045, .045) - self.lateral)
        pos, R = self.pipe.tool.pose(sensor["q"][self.pipe.arm])
        return dict(
            valid=True,
            measurement_valid=True,
            capture_time=stamp,
            capture_age_s=now - stamp,
            sequence=seq,
            directly_observed=False,
            base_command_b=[0.17, float(self.lateral), float(self.yaw)],
            tool_pose_b=np.r_[pos, quaternion_from_matrix(R)],
            ground_plane_b=f["ground_plane_b"],
            startup_blend=0.0,
            source_status=dict(
                front_only_chassis=True,
                control_state="front_approach",
                measurement_valid_scope="front_heading_only",
            ),
        )

    def tick(self, packet, sensor, now, button, pump):
        from run_real import visual_reference
        from vd24_board import dual_camera_input

        if self.release is None:
            try:
                v = self.front(packet, sensor, now)
            except ValueError as exc:
                self.reason = str(exc)
                self.valid_count = self.matched = 0
                return None, None
            if (
                button == "2"
                and self.valid_count >= 3
                and self.engine.mode == "ready"
                and self.engine.balance.ready
            ):
                self.start_time = now
                return button, v
            if self.matched < 2:
                return None, v
            self.release = self.engine.balance.released = now
            rear = packet["rear"]
            distance = -min(x[0] for x in rear["points_b"]) + 0.16 * (
                now - rear["capture_timestamp"]
            )
            self.align_speed = float(
                np.clip(
                    (self.pipe.perception.trailing_distance - 0.10 - distance) / 2.3,
                    0.055,
                    0.115,
                )
            )
            self.engine.balance.origin = sensor["q"][self.pipe.arm].copy()
            self.pipe.controller = None
        v = visual_reference(self.pipe, pump, packet, sensor, now)
        key, v = dual_camera_input(self.engine, sensor, None, packet, v, now)
        if v and v.get("measurement_valid") and now - self.release < 3.0:
            # The arm and body have different settling times. Slow down over
            # the last few decimetres while the nozzle moves off the hover.
            dt = now - self.release
            u = float(np.clip((dt - 2.0) / 1.0, 0.0, 1.0))
            blend = u * u * (3 - 2 * u)
            slow = (
                self.align_speed
                + (0.17 - self.align_speed) * max(0.0, 1.0 - dt / 0.48) ** 2
            )
            cmd = np.asarray(v["base_command_b"]).copy()
            cmd[0] = slow * (1.0 - blend) + cmd[0] * blend
            cmd[2] += self.yaw * (1.0 - v["startup_blend"])
            cmd[1] += self.lateral * max(0., 1.-dt/.8)
            v = dict(v, base_command_b=cmd)
        return key, v
