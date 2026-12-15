## Research harness (appended section)
- Shared rules: see the Research Harness AGENTS.md (safety, D-017 permission levels, file channel).
- This project's contract: `research/CONTRACT.md`. Approval digests are in run packets. Changing anything frozen → NEEDS-INPUT.
- Isaac Lab is pinned to **v2.3.2**. Check `adapters/isaaclab-2.3.2/version_guard.py` before any run packet. Quaternions are WXYZ.
- Agents never launch simulator or GPU runs. The human launches via research-launch (D-012). No hardware, ever.
- Protected runs execute through `/usr/local/lib/research-harness/sealed_entry.py`: main-repo code from the sealed snapshot, AISL-RL from its checked checkout, Isaac Lab from `~/Repos/IsaacLab` (PROTECTED_OPS §1b).
- AISL-RL is a user-managed submodule: agents read it but never modify, commit, pull, or update it, and never change the gitlink. If HEAD ≠ gitlink or the checkout is dirty, ask the researcher.
- G1 P01/P02/P03 timing is fixed: physics 0.002 s (500 Hz), decimation 5, policy 0.01 s (100 Hz). The spec is `adapters/isaaclab-2.3.2/version_lock.json` "control"; `tests/test_boundary.py` checks it. Changing it → NEEDS-INPUT.
