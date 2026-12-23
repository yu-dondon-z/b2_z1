"""R5S camera registration and VD24 input adapter. No SDK, files or motor commands."""

import numpy as np

from vd24_registration import angle, extrinsic, height_at, level, plane, register, up, vec

# A frozen pilot profile for the measured white sleeve hypothesis only. These
# are policy-coordinate offsets, not a measured nozzle clearance or XYZ pose.
ARM_HEIGHT_M = 0.185
ARM_LATERAL_M = 0.018
ARM_IDS = np.array([8, 13, 14, 15, 16, 17])
HOVER = np.array([0.0, 2.02, -1.56, 0.18, 0.0, 0.0])


class LateralRelief:
    """Bound persistent coupling of a strongly lateral tool target into leg outputs.

    Read nominal target and requested yaw rate before Balance.scale(). This
    never modifies either command. Reset on re-entry, pause or a clock gap.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.last = None
        self.since = None
        self.yaw = self.progress = self.weight = 0.0
        self.side = 0

    def sample(self, elapsed, yaw_rate, lateral):
        if not np.isfinite([elapsed, yaw_rate, lateral]).all() or elapsed < 0.0:
            self.reset()
            raise ValueError("invalid tracking observation")
        if self.last is None or not 0.0 < elapsed - self.last <= 0.05:
            self.reset()
            self.last = elapsed
            return 0.0
        dt = elapsed - self.last
        self.last = elapsed
        self.yaw += (-np.expm1(-dt)) * (float(yaw_rate) - self.yaw)
        side = 1 if lateral >= 0.075 else -1 if lateral <= -0.075 else 0
        if not side:
            self.since = None
        elif self.since is None or self.side != side:
            self.since = elapsed
        self.side = side
        saturated = self.since is not None and elapsed - self.since >= 1.0
        self.progress = float(
            np.clip(self.progress + dt * (1.0 if saturated else -0.5) / 0.30, 0.0, 1.0)
        )
        strength = max(self.progress, float(np.clip((abs(self.yaw) - 0.20) / 0.10, 0.0, 1.0)))
        self.weight = strength * strength * (3.0 - 2.0 * strength)
        return self.weight


def paired_actions(infer, observation, mirror, blend, relief=0.0):
    """Same real feedback, separate bounded tool input per group of outputs."""
    if not np.isfinite([blend, relief]).all() or not 0.0 <= blend <= 1.0 or not 0.0 <= relief <= 1.0:
        raise ValueError("invalid input blend")
    x = np.asarray(observation)
    if x.shape != (70,) or not np.isfinite(x).all():
        raise ValueError("invalid actor input")
    legs = x.copy()
    legs[4] *= 1.0 - relief * blend
    a = infer(np.stack((legs, mirror(legs)))).copy()
    if a.shape != (2, 18) or not np.isfinite(a).all():
        raise ValueError("invalid paired output")
    if blend > 0.0:
        y = x.copy()
        y[4] = np.clip(y[4] + ARM_LATERAL_M * blend, -0.08, 0.08)
        y[5] += ARM_HEIGHT_M * blend
        b = infer(np.stack((y, mirror(y))))
        if b.shape != (2, 18) or not np.isfinite(b).all():
            raise ValueError("invalid second policy output")
        a[:, ARM_IDS] = b[:, ARM_IDS]
    return a


class FloorSession:
    """Fit once in a static hover. A sixth, unseen capture must verify the fit.

    Runs on the vision worker. Ground estimates use capture-time joint and
    attitude feedback. No dynamic frame can change a verified transform.
    """

    def __init__(self, legs):
        self.legs = legs
        self.generation = self.nominal = self.last = self.fit = None
        self.samples = []
        self.validated = False
        self.failed = None
        self.status = {}

    def reject(self, reason):
        self.failed = reason
        self.validated = False
        raise ValueError(reason)

    def process(self, packet_fn, fm, fi, rm, ri, depth, sensor):
        rm = dict(rm)
        nominal = extrinsic(rm["T_base_camera"])
        gen, seq = rm["capture_generation"], rm["sequence"]
        t = float(rm["capture_timestamp"])
        if (
            type(gen) is not int
            or type(seq) is not int
            or seq < 0
            or not np.isfinite(t)
            or type(fm["capture_generation"]) is not int
            or type(fm["sequence"]) is not int
            or not abs(float(fm["capture_timestamp"]) - t) <= 0.04
            or "unregistered_T_base_camera" in rm
            or fm["capture_generation"] != gen
            or fm["sequence"] != seq
        ):
            self.reject("mismatched camera identity")
        if self.generation is None:
            self.generation, self.nominal = gen, nominal.copy()
        if gen != self.generation or not np.array_equal(nominal, self.nominal):
            self.reject("camera source changed")
        if self.failed:
            raise ValueError(self.failed)
        if self.last is not None and (seq <= self.last[0] or t <= self.last[1]):
            raise ValueError("out of order or reused camera sample")
        if self.fit is not None:
            rm["unregistered_T_base_camera"] = nominal.tolist()
            rm["T_base_camera"] = self.fit.corrected(nominal).tolist()
        old = self.last
        self.last = (seq, t)
        packet = packet_fn(fm, fi, rm, ri, depth)
        rear = packet["rear"]
        state = "sampling"
        why = ""
        residual = None
        gap = None
        try:
            if not self.validated and old and t - old[1] > 0.8:
                if self.fit is not None:
                    self.reject("static reference expired before verification")
                self.samples.clear()
            if (
                sensor.get("fault", True)
                or sensor.get("repeated_moving_feedback", False)
                or not abs(float(sensor["b2_receipt"]) - t) <= 0.025
                or not abs(float(sensor["z1_receipt"]) - t) <= 0.04
            ):
                raise ValueError("no time-matched feedback")
            if (
                rear.get("sequence") != seq
                or rear.get("capture_generation") != gen
                or rear.get("capture_timestamp") != t
            ):
                self.reject("unexpected detector identity")
            if (
                rear.get("ground_source") != "rear_aligned_depth_ransac"
                or not 0.0 <= float(rear.get("ground_rms_m", 999.0)) <= 0.008
                or not 0.65 <= float(rear.get("ground_inlier_ratio", 0.0)) <= 1.0
                or not 500 <= float(rear.get("ground_depth_points", 0.0)) <= 640 * 480
            ):
                raise ValueError("rear floor depth insufficient")
            a = plane(rear["ground_plane_b"])
            n = up(-vec(sensor["gravity_b"], (3,)))
            residual = angle(n, a[:3])
            if self.validated:
                if residual > 3.0:
                    self.reject("rear plane changed after verification")
                state = "frozen"
            else:
                q = vec(sensor["q"], (18,))
                qd = vec(sensor["qd"], (18,))
                gyro = vec(sensor["gyro_b"], (3,))
                if (
                    np.max(abs(q[ARM_IDS] - HOVER)) > 0.15
                    or np.max(abs(qd)) > 0.12
                    or np.linalg.norm(gyro) > 0.08
                ):
                    raise ValueError("waiting for stationary hover")
                feet = self.legs.evaluate(q, qd)[0]
                b, _ = level(feet, n)
                gap = height_at(a) - height_at(b)
                if self.fit is None:
                    if not self.samples or t - self.samples[-1][0] >= 0.15:
                        self.samples.append((t, a, b))
                    if len(self.samples) == 5:
                        self.fit = register(nominal, self.samples)
                        state = "validating"
                else:
                    if not 0.015 <= self.last[1] - self.samples[-1][0] <= 0.8:
                        self.reject("new independent holdout required")
                    if residual > 0.55 or abs(gap) > 0.012:
                        self.reject("held-out floor check failed")
                    self.validated = True
                    state = "frozen"
        except (KeyError, TypeError, ValueError, np.linalg.LinAlgError) as exc:
            state = "rejected" if self.failed else "waiting"
            why = str(exc)
            if self.fit is None:
                self.samples.clear()
        accepted = state == "frozen" and self.validated and not self.failed
        self.status = dict(
            state=state,
            count=len(self.samples),
            reason=why,
            sequence=seq,
            angle_deg=self.fit.angle_deg if self.fit is not None else None,
            delta_mm=self.fit.delta_m * 1000 if self.fit is not None else None,
            residual_deg=residual,
            height_residual_mm=gap * 1000 if gap is not None else None,
        )
        packet = dict(packet, r5s_floor=self.status.copy())
        if not accepted:
            why = why or "still sampling stationary support"
            packet.update(valid=False, rear=dict(rear, valid=False, reason="R5S " + why))
        return packet, rm


def hover_epoch(previous, mode, phase, now):
    """A distinct window per unfolded hover, independent of recording."""
    if mode in ("arm_prepare_vd22", "ready") and phase in ("await_visual", "ready"):
        return previous if previous >= 0.0 else now
    if mode in ("tracking", "braking"):
        return previous
    return -1.0


class HoverCamera:
    def __init__(self, legs):
        self.legs = legs
        self.since = None
        self.session = None

    def capture(self, packet_fn, fm, fi, rm, ri, z, sensor, since):
        if (
            not np.isfinite(since)
            or since < 0.0
            or min(fm["capture_timestamp"], rm["capture_timestamp"]) < since
        ):
            self.since = self.session = None
            packet = packet_fn(fm, fi, rm, ri, z)
            return dict(packet, valid=False, r5s_floor=dict(state="inactive", count=0)), rm
        if self.since != since:
            self.session = FloorSession(self.legs)
            self.since = since
        p, metadata = self.session.process(packet_fn, fm, fi, rm, ri, z, sensor)
        p["r5s_floor"]["epoch"] = since
        return p, metadata


def verified(packet, epoch):
    if not packet or not np.isfinite(epoch) or epoch < 0.0:
        return False
    state = packet.get("r5s_floor") or {}
    rear = packet.get("rear") or {}
    return (
        state.get("state") == "frozen"
        and state.get("count") == 5
        and state.get("epoch") == epoch
        and state.get("sequence") is not None
        and state["sequence"] == rear.get("sequence")
    )
