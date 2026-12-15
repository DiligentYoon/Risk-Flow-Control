"""F-VER-1: CPU boundary tests with positive and negative controls (no simulator imports).
Run from the adapter directory: /usr/bin/python3 -I -S -B -m unittest discover -s tests -t .
(-I drops the script dir, so the test adds the adapter dir explicitly.)
"""
import math
import os
import sys
import json
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import conventions as cv  # noqa: E402
import version_guard as vg  # noqa: E402

A = math.pi / 2
HERE = Path(__file__).resolve().parents[1]


class Quaternion(unittest.TestCase):
    def test_positive_control_wxyz(self):
        ok, why = cv.check_quat_convention(cv.yaw_quat_wxyz(A), A)
        self.assertTrue(ok, why)

    def test_negative_control_xyzw_is_caught(self):
        w, x, y, z = cv.yaw_quat_wxyz(A)
        ok, _ = cv.check_quat_convention((x, y, z, w), A)  # XYZW fed where WXYZ is expected
        self.assertFalse(ok)

    def test_non_unit_rejected(self):
        self.assertFalse(cv.check_quat_convention((2.0, 0, 0, 0), 0.0)[0])


class Timing(unittest.TestCase):
    def test_policy_period_and_steps(self):
        self.assertAlmostEqual(cv.policy_period(0.005, 4), 0.02)
        self.assertEqual(cv.episode_steps(20.0, 0.005, 4), 1000)

    def test_negative_control_bad_decimation(self):
        with self.assertRaises(ValueError):
            cv.policy_period(0.005, 0)


class Interfaces(unittest.TestCase):
    def test_batch_shape(self):
        self.assertTrue(cv.check_batch_shape((4096, 48), 4096, (48,))[0])
        self.assertFalse(cv.check_batch_shape((48, 4096), 4096, (48,))[0])

    def test_joint_order_negative_control(self):
        sim = ["hip_l", "knee_l", "hip_r", "knee_r"]
        self.assertTrue(cv.check_joint_order(sim, list(sim))[0])
        ok, why = cv.check_joint_order(sim, ["hip_l", "hip_r", "knee_l", "knee_r"])
        self.assertFalse(ok)
        self.assertIn("permutation", why)

    def test_termination_vs_truncation(self):
        self.assertEqual(cv.bootstrap_mask([True, False, False], [False, True, False]), [0.0, 1.0, 1.0])


class VersionGuard(unittest.TestCase):
    LOCK = {"isaaclab_repo_version": "2.3.2", "distributions": {"isaaclab": "0.54.2", "torch": "2.7.0+cu128"}}

    def test_positive_control(self):
        have = {"isaaclab": {"version": "0.54.2", "editable": None}, "torch": {"version": "2.7.0+cu128", "editable": None}}
        self.assertEqual(vg.guard(self.LOCK, have, "2.3.2"), ([], []))

    def test_negative_controls(self):
        have = {"isaaclab": {"version": "0.60.0", "editable": "file:///home/u/IsaacLab/source/isaaclab"}}
        problems, warnings = vg.guard(self.LOCK, have, "3.0.0")
        self.assertEqual(len(problems), 3)  # repo version, isaaclab version, torch missing
        self.assertTrue(any("editable" in w for w in warnings))


if __name__ == "__main__":
    unittest.main()


class ControlSpec(unittest.TestCase):
    """The fixed G1 timing in version_lock.json is what every G1 P01/P02/P03 config declares (static read)."""
    CFGS = ["p01_nominal_policy/envs/G1/G1_base_env_cfg.py", "p01_nominal_policy/envs/G1/G1_loco/G1_loco_env_cfg.py",
            "p02_safety_value/envs/G1/G1_base_env_cfg.py", "p02_safety_value/envs/G1/G1_fall/G1_fall_env_cfg.py",
            "p03_safe_policy/envs/G1/G1_safe/G1_safe_env_cfg.py"]

    @staticmethod
    def declared(path):
        import ast
        out = {}
        for node in ast.walk(ast.parse(Path(path).read_text())):
            if isinstance(node, ast.ClassDef):
                for st in node.body:
                    if (isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name)
                            and st.targets[0].id in ("sim_dt", "decimation") and isinstance(st.value, ast.Constant)):
                        out.setdefault(st.targets[0].id, set()).add(st.value.value)
        return out

    def test_g1_configs_match_the_control_spec(self):
        spec = json.loads((HERE / "version_lock.json").read_text())["control"]
        self.assertAlmostEqual(spec["physics_dt"] * spec["decimation"], spec["policy_dt"])
        tasks = HERE.parents[1] / "src" / "tasks"
        for rel in self.CFGS:
            with self.subTest(cfg=rel):
                d = self.declared(tasks / rel)
                self.assertEqual(d.get("sim_dt"), {spec["physics_dt"]})
                self.assertEqual(d.get("decimation"), {spec["decimation"]})

    def test_negative_control_50hz_config_is_caught(self):
        import tempfile
        with tempfile.NamedTemporaryFile("w", suffix=".py") as f:
            f.write("class C:\n    sim_dt = 0.005\n    decimation = 4\n")
            f.flush()
            self.assertNotEqual(self.declared(f.name).get("decimation"), {5})
