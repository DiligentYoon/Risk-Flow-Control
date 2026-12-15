"""Isaac Lab 2.3.2 boundary conventions as pure-Python checks (no simulator, no torch).

Facts encoded here are version-specific and belong to this adapter only:
  - quaternions are (w, x, y, z)  [isaaclab/utils/math.py in v2.3.2];
  - policy period = sim.dt * decimation;
  - the env step returns terminated and time_outs (truncation) separately; only `terminated`
    may stop value bootstrapping.
Projects copy this file into their own repo and extend it; it is a template, not shared code.
"""
import math

QUAT_ORDER = "wxyz"


def quat_mul_wxyz(q, r):
    w1, x1, y1, z1 = q
    w2, x2, y2, z2 = r
    return (w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2)


def quat_apply_wxyz(q, v):
    w, x, y, z = q
    p = quat_mul_wxyz(quat_mul_wxyz(q, (0.0, *v)), (w, -x, -y, -z))
    return p[1:]


def yaw_quat_wxyz(angle):
    return (math.cos(angle / 2), 0.0, 0.0, math.sin(angle / 2))


def check_quat_convention(quat_from_sim, angle_about_z, tol=1e-6):
    """Positive control: a known yaw rotation from the sim must rotate +x to (cos a, sin a, 0)
    when interpreted as WXYZ. Returns (ok, detail)."""
    n = math.sqrt(sum(c * c for c in quat_from_sim))
    if abs(n - 1.0) > 1e-3:
        return False, f"not a unit quaternion (norm {n:.4f})"
    got = quat_apply_wxyz(quat_from_sim, (1.0, 0.0, 0.0))
    want = (math.cos(angle_about_z), math.sin(angle_about_z), 0.0)
    err = max(abs(a - b) for a, b in zip(got, want))
    return err < tol, f"max error {err:.2e} (order assumed {QUAT_ORDER})"


def policy_period(sim_dt, decimation):
    if sim_dt <= 0 or not isinstance(decimation, int) or decimation < 1:
        raise ValueError("sim_dt must be > 0 and decimation an int >= 1")
    return sim_dt * decimation


def episode_steps(episode_length_s, sim_dt, decimation):
    return math.ceil(episode_length_s / policy_period(sim_dt, decimation))


def check_batch_shape(shape, num_envs, feature_dims):
    """(num_envs, *feature_dims) exactly."""
    want = (num_envs, *feature_dims)
    return tuple(shape) == want, f"got {tuple(shape)}, want {want}"


def check_joint_order(sim_joint_names, policy_joint_names):
    """The policy's joint order must equal the sim's, or an explicit permutation must be applied."""
    if list(sim_joint_names) == list(policy_joint_names):
        return True, "identical order"
    if sorted(sim_joint_names) != sorted(policy_joint_names):
        return False, "different joint sets"
    perm = [list(sim_joint_names).index(n) for n in policy_joint_names]
    return False, f"order differs; permutation sim->policy = {perm}"


def bootstrap_mask(terminated, time_outs):
    """1.0 where the value target may bootstrap: time-outs (truncation) still bootstrap,
    true terminations do not."""
    return [0.0 if t else 1.0 for t, _ in zip(terminated, time_outs)]
