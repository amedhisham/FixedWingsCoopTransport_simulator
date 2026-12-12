# Newton cable experiment 3c: does the nylon accuracy hold for a 90 m cable with 1 m segments?
# Reuses exp 3a (catenary) and 3b (stretched) with L = 30 m / 30 segments and L = 90 m / 90 segments (same 1 m
# segments; catenary span = 2/3 of L in both, so the same shape scaled 3x). Run from codes/:
#   ../.venv/bin/python experiments/cable_exp3c_nylon_90m.py
import os
here = os.path.dirname(os.path.abspath(__file__))


def load(name, L_new, S_new=None):
    src = open(os.path.join(here, name)).read()
    src = src.split("\nprint(")[0]                                   # definitions only, no run loop
    src = src.replace("L, S, d, rho_c, E, g = 30.0, 20.0,", f"L, S, d, rho_c, E, g = {L_new}, {S_new},")
    src = src.replace("L, d, rho_c, E, g = 30.0,", f"L, d, rho_c, E, g = {L_new},")
    ns = {"__name__": "exp3c"}
    exec(src, ns)
    return ns


print("NYLON-like (E 3 GPa, rho 1140, d 2 mm), 1 m segments, origin at the middle\n")
print("catenary (span = 2/3 L):")
for L, S in ((30.0, 20.0), (90.0, 60.0)):
    ns = load("cable_exp3a_nylon_catenary.py", L, S)
    n = int(L)
    r = ns["run"](n)
    err = 100 * ((r["TL"] + r["TR"]) / 2 / r["T_ex"] - 1)
    print(f"  L {L:4.0f} m, {n:3d} seg: sag {r['sag']:7.3f} m (exact at centres {r['sag_ex']:7.3f}), max shape err "
          f"{r['shape_err'] * 100:5.2f} cm, T {r['TL']:.3f}/{r['TR']:.3f} N, exact {r['T_ex']:.3f} N, error {err:+.2f} %")

print("\nstretched vertical cable (mean tension 100 N):")
for L in (30.0, 90.0):
    ns = load("cable_exp3b_nylon_stretched.py", L)
    n = int(L)
    t, te, bt, be = ns["run"](n, L / 2)
    print(f"  L {L:4.0f} m, {n:3d} seg: top {t:.2f} N (exact {te:.2f}, {100 * (t / te - 1):+.2f} %), "
          f"bottom {bt:.2f} N (exact {be:.2f}, {100 * (bt / be - 1):+.2f} %)")
