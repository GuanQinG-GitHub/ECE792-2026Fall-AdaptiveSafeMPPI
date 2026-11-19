# Provenance of the copied MPPI code

Copied verbatim on 2026-11-19 from `~/zsgMPPI_ws/zsgMPPI/` on the Jetson AGX Orin (`amarok`),
the PyCUDA MPPI used for the zsgMPPI Scout Mini experiments (itself derived from log-MPPI_ros by Ihab S. Mohamed,
originally Grady Williams' MPPI).

| File | md5 at copy time | Role |
|---|---|---|
| `mppi.py` | `1e96bd167d166b748a7a1874e3728a76` | `MPPI_Controller`: CUDA primary-context handling, Jinja kernel composition, rollout kernel, path-integral update, SG filter |
| `scout.py` | `ca6bbc246eb0d62a7cd646eea8dd1d39` | Scout (x, y, v, yaw; accel input) CUDA kinematics + costmap crash cost. Reference only, not our robot model |

Stage 3 extends these here (batched tasks, on-GPU noise incl. NLN, on-GPU update, unicycle model, our cost modules).
The first git commit of this folder is the verbatim copy, so `git diff` shows every change made for this project.
