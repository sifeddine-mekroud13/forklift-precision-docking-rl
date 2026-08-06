The MuJoCo model file `forklift.xml` was not included in the materials
uploaded for building this repository, so it could not be placed here.

`ForkliftDockingEnv` (in `forklift_docking_env.py`) expects this file at
`envs/forklift.xml` by default. Add your original MJCF file at that path
(or pass `xml_path=...` explicitly when constructing the environment) and
delete this note.

The environment code assumes the following about the model, matching the
dissertation's Table 2.1 and Section 2.3.2:
- 10 generalized position coordinates (nq), 9 velocity coordinates (nv),
  3 actuators (nu): left wheel velocity, right wheel velocity, fork lift
  position.
- A body named "base_link" (chassis) and a mocap body named "pallet".
- A site named "rf_tip" used to probe the fork tip offset at startup.
- 4 contact sensors, in order: fork tip left, fork tip right, fork bottom
  left, fork bottom right.
- Wheel radius 0.05 m, track width 1.1 m, fork operating height 0.06 m,
  pallet half-depth 0.6 m.
