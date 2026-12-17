# Demo tests: what to set in `main.py` and what you will see

Run from `codes/` with the venv active: `python main.py`. All with dt = 0.002, 2 substeps, 1 environment, no drag on load and cables.
Expected times are from runs on 2026-12-14; they will change once drag is added. Verification demos, not validation.

**Where to change things in `main.py`:** `TEST`, `T_end`, `p_load0` (height of the load), `theta_c` (cable angle from the
vertical, at the start), and the two test H lines `T_sched[...]` (thrust) and `u_sched[...]` (aileron pulse, 10–11 s).
Normal values: `p_load0` height 100.0, `theta_c` 0, thrust `*= 2.0`, aileron `0.02`. **Put them back after a demo.**

| # | shows | TEST | change | what happens |
|---|---|---|---|---|
| 1 | normal flight: climb, then gentle bank | H | nothing | no crash (checked to 24 s); load swings behind the turn |
| 2 | flight without any command | G | nothing | slowly sinks (seen by the user) |
| 3 | **load hits the ground** | G | `p_load0` height `2.0` | sinks and crashes: "load hit ground" (user's setting; time not noted) |
| 4 | same, almost immediately | G | `p_load0` height `0.28` | load hits ground at 0.95 s |
| 5 | **aircraft hits another one's cable** | H | aileron `0.1` | aircraft 0 hits cable 3 at 13.88 s |
| 6 | aircraft hit their own cables | H | aileron `-0.2` | aircraft 1 and 2 hit cables 1 and 2 at 10.83 s |
| 7 | **aircraft hit each other** (cables pull them inward) | G | `theta_c = np.radians(30.0)` | aircraft 1 and 2 at 5.49 s |
| 8 | one aircraft alone banks into its neighbour | H | `u_sched[..., 0, 0] = 0.05` (aircraft 0 only) | aircraft 0 and 3 at 11.58 s |
| 9 | hard bank that survives | H | aileron `0.05` | no crash in 30 s |
| 10 | **inverse map, open loop** (no cable) | I | `T_end = 60.0` | circles 80/100/150 m/200 m: start on the circle; the wide ones roll out and spiral-dive the other way after ≈ 45 s (paper's step-5 simplification; PROJECT_PLAN §8.0 5b) |

After a crash the whole environment freezes, so the replay stands still from that moment. The crash is also printed in the terminal.

**Inputs:** `u_sched[step, aircraft, surface]`: 0 = aileron (+ = bank right), 1 = elevator, 2 = rudder, in rad.
`T_sched[step, aircraft]` in N. Aircraft column = `e * n_air + j` for aircraft j of environment e.
