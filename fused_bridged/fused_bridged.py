#!/usr/bin/env python3
"""Fused perception layer, build 7 (2026-12-23): the TE circuit BRIDGED to perception through the steroid bridges.

Honest label: scaffold, not a verified organism. Exact classical simulation with numpy. No quantum advantage claimed.
No LLM. LOCAL ONLY: reads the restricted release (organism15/steroid_bridges.py) in place, like build 5.

WHY: in build 6 the 16-qubit steroid bridge sat BESIDE the TE circuit. Its 11 ring qubits were fed the classical
input numbers, never the TE circuit's measured output, so the TEs were not bridged to perception. Here they are.
Build 6 (fused_teqa/) is not changed; this file imports it.

ONE PASS per window, in this order:
  1. TE circuit (build 6, 7 neurons x 33 qubits, sockets as given). Measured per neuron n: <Z_q> (33), <X_q> (33).
     neuron margin m_n = mean_q <X_q>;  vote = sign(m_n) (dead zone as build 6).
  2. Stanozolol-DMT bridge (16 qubits, wiring read in place from the release, coefficients frozen from build 5):
       rings (11)      carry the MEASURED TEs. 96 upload slots, round r = slot // 11:
                       rounds 0-6: fold11(<Z> of neuron r);  round 7: fold11(mean over neurons of <X>);
                       round 8: fold11(mean over neurons of <Z>) (8 slots).  angle = beta_r - alpha_r*(pi/2)*value
       nitrogens (5)   carry PERCEPTION: photosynthesis (FMO Lindblad populations, as build 5).
       switches        nitrogen -> ring controlled-RY, drive = fold11( s_i * (1 - marks_i) * p_i ) with p_i = the
                       MEASURED TE i (mean over neurons of <Z_i>) in place of build 5's classical TE potential.
       loops, marks    as build 5 (statistics of PAST windows).
       readout         152 numbers (<Z> 16, <X> 16, <ZZ> 120).
  3. Testosterone-DMT bridge (8 qubits, wiring read in place from the release):
       inputs          the 7 neuron margins + signed fraction of voting neurons (the release's own x8).
       angle           PLACEHOLDER: regime AROMATIZING (pi/8); the release picks it from an aromatase level this layer
                       does not have.
       readout         44 numbers (<Z> 8, <X> 8, <ZZ> 28).
  PERCEPTION READOUT  = [stanozolol 152 | testosterone 44] = 196 numbers.
  Release gates are also computed: stanozolol 13 gates (9 to pass), testosterone 4 gates (all to pass).

Run: ~/.voodoo/hive-venv/bin/python fused_bridged.py --self-test
"""
import math, os, sys
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); FTD = os.path.join(os.path.dirname(H), "fused_teqa"); sys.path.insert(0, FTD)
import fused_teqa as FT
FB = FT.FB
NN, NQ, PER = FT.NN, FT.NQ, 2 * FT.NQ + len(FT.PAIRS)          # 7 neurons, 33 qubits, 83 readout numbers per neuron
TST_Q = 8; PLACEHOLDER_TST_REGIME = "AROMATIZING"
NR_P = FB.NR + TST_Q * 2 + TST_Q * (TST_Q - 1) // 2               # 196

def fold11(A):
    """(B, 33) -> (B, 11): TE i on ring i mod 11, mean of its 3 TEs (the release's _fold)."""
    return A @ FB._FOLD11

_TW = None
def testosterone_wiring():
    """Calls the release's testosterone() with a probe, catches the circuit before shots, reads the controlled-RY pairs."""
    global _TW
    if _TW is None:
        if FB.REL not in sys.path: sys.path.insert(0, FB.REL)
        import steroid_bridges as SB
        cap = {}
        class _Stop(Exception): pass
        def _grab(qc, shots, seed): cap["qc"] = qc; raise _Stop
        keep = SB.run_counts; SB.run_counts = _grab
        try: SB.testosterone(np.zeros(8), 0, 0.0, np.zeros(8), np.zeros(5), PLACEHOLDER_TST_REGIME, 0)
        except _Stop: pass
        finally: SB.run_counts = keep
        qc = cap["qc"]; ops = [(i.operation.name, [qc.find_bit(q).index for q in i.qubits]) for i in qc.data if i.operation.name != "measure"]
        assert qc.num_qubits == TST_Q and [o[0] for o in ops[:TST_Q]] == ["ry"] * TST_Q
        body = ops[TST_Q:]; assert len(body) % 4 == 0; pairs = []
        for g in range(0, len(body), 4):
            (n1, q1), (n2, q2), (n3, q3), (n4, q4) = body[g:g + 4]
            assert (n1, n2, n3, n4) == ("ry", "cx", "ry", "cx") and q2 == q4 and q1 == q3 == [q2[1]]
            pairs.append((q2[0], q2[1]))
        _TW = (pairs, SB.TST_ANGLE[PLACEHOLDER_TST_REGIME], SB.QUIET)
    return _TW

def _obs(n):
    bits = (np.arange(1 << n)[:, None] >> np.arange(n)) & 1; zs = 1.0 - 2.0 * bits
    zz = np.stack([zs[:, i] * zs[:, j] for i in range(n) for j in range(i + 1, n)], axis=1); return zs, zz

def testosterone_readout(x8, entangle=True):
    pairs, a, _q = testosterone_wiring(); B = len(x8); psi = np.zeros((B, 1 << TST_Q)); psi[:, 0] = 1.0; one = np.ones(B)
    for j in range(TST_Q): FB._ry(psi, j, math.pi / 2 * (1.0 - np.clip(x8[:, j], -1, 1)))
    if entangle:
        for c, t in pairs: FB._cry(psi, c, t, a * one)
    zs, zz = _obs(TST_Q); p = psi * psi
    X = np.stack([2.0 * np.einsum("bhl,bhl->b", *(lambda v: (v[:, :, 0, :], v[:, :, 1, :]))(psi.reshape(B, -1, 2, 1 << q))) for q in range(TST_Q)], axis=1)
    return np.concatenate([p @ zs, X, p @ zz], axis=1)

def te_measure(tab, T, on, entangle=True):
    """Step 1: the TE circuit. Returns Z (B,7,33), X (B,7,33), margins (B,7), votes (B,7)."""
    R, votes = FT.te_readout(FT.x_of(tab, T, on), tab["stress"], T,
                             1.0 if "neural_mosaic" in on else 0.0, 1.0 if "genomic_shock" in on else 0.0, entangle)
    R = R.reshape(len(R), NN, PER); Z, X = R[:, :, :NQ], R[:, :, NQ:2 * NQ]
    return Z, X, X.mean(2), votes

def stanozolol_angles(tab, Z, X):
    """Step 2 angles (B, 126): rings from the measured TEs, nitrogens from photosynthesis, switches driven by measured TEs."""
    BT = FT.bridge_T(); K = BT["K"]; B = len(Z)
    TH = FB.theta_of(tab, BT, ["photosynthesis", "loops"])               # nitrogens + loops exactly as build 5
    vals = np.zeros((B, 99))
    for r in range(7): vals[:, 11 * r:11 * r + 11] = fold11(Z[:, r, :])
    vals[:, 77:88] = fold11(X.mean(1)); vals[:, 88:99] = fold11(Z.mean(1))
    al = np.asarray(BT["alpha"])[FB.SLOT_ROUND[:FB.NF]]; be = np.asarray(BT["beta"])[FB.SLOT_ROUND[:FB.NF]]
    TH[:, :FB.NF] = be - al * (math.pi / 2) * np.clip(vals[:, :FB.NF], -1, 1)
    p = Z.mean(1)                                                         # measured TE value, 33 per row
    s = 1.0 / (1.0 + np.exp(-FB.PLACEHOLDER_SWITCH_SLOPE * (np.abs(p) - FB.PLACEHOLDER_SWITCH_HALF * tab["theta"])))
    drive = (s * (1.0 - K.get("marks", 1.0) * tab["marks"]) * p) @ FB._FOLD11
    TH[:, 115:126] = math.pi * K.get("switches", 0.25) * np.clip(drive, -1, 1)
    return TH

def perception(tab, T, on, entangle=True, te_perm=None):
    """The whole bridged pass. te_perm: a row permutation applied to the TE output before it enters the bridges
    (control: every window's bridge gets ANOTHER window's TEs while keeping its own photosynthesis)."""
    Z, X, m, votes = te_measure(tab, T, on, entangle)
    if te_perm is not None: Z, X, m, votes = Z[te_perm], X[te_perm], m[te_perm], votes[te_perm]
    S = FB.evaluate(stanozolol_angles(tab, Z, X), FT.bridge_T(), entangle)
    frac = (np.sum(votes > 0, 1) - np.sum(votes < 0, 1)) / NN
    Tz = testosterone_readout(np.concatenate([m, frac[:, None]], 1), entangle)
    return np.concatenate([S, Tz], axis=1), dict(Z=Z, X=X, margins=m, votes=votes, stz=S, tst=Tz)

def gates(info):
    """The release's decision gates on the bridged outputs (stanozolol 13 / need 9; testosterone 4 / need all)."""
    pairs, a, QUIET = testosterone_wiring(); S, Tz, votes = info["stz"], info["tst"], info["votes"]
    rings_in = np.clip(fold11(info["Z"].mean(1)), -1, 1); zr, ch = S[:, :11], S[:, 11:16]
    g_ring = (np.abs(rings_in) < QUIET) | (np.sign(zr) == np.sign(rings_in))
    maj = np.maximum((ch > 0).sum(1), (ch < 0).sum(1)) >= 4; sig = np.abs(ch).mean(1) > QUIET
    stz_pass = g_ring.sum(1) + maj + sig
    lo, sh = (votes > 0).sum(1), (votes < 0).sum(1); d = np.where(lo > sh, 1, np.where(sh > lo, -1, 0)); cons = np.maximum(lo, sh) / NN
    gA = (cons >= 0.5) & (d != 0); gC = (d != 0) & (np.sign(Tz[:, :4].mean(1)) == d); gD = np.all(ch > 0, 1) | np.all(ch < 0, 1)
    return dict(stz_passed=stz_pass, stz_ok=stz_pass >= 9, tst_ok=gA & gC & gD)   # gate B needs the previous window's z: not used

def self_test():
    import sets as S
    T = FT.load_tuned(); W, y = S.shapes(101, 40); tab = FT.build(W); on = ["octonion_shadow", "synaptic_fusion"]
    P, info = perception(tab, T, on); assert P.shape == (40, NR_P) and np.isfinite(P).all()
    Pp, _ = perception(tab, T, on, te_perm=np.roll(np.arange(40), 1))
    ring_change = float(np.abs(P[:, :11] - Pp[:, :11]).mean()); nit_change = float(np.abs(P[:, 11:16] - Pp[:, 11:16]).mean())
    G = gates(info); print(f"build 7 self-test: perception readout {P.shape[1]} numbers per window; testosterone wiring "
                          f"{len(testosterone_wiring()[0])} controlled-RY pairs read in place; stanozolol wiring {len(FB.bridge_wiring())} pairs")
    print(f"  TE link: swapping in another window's TEs moves the ring readout by {ring_change:.4f} and the nitrogen "
          f"(perception) readout by {nit_change:.4f} on average")
    print(f"  release gates: stanozolol passed {int(G['stz_ok'].sum())}/40 (9 of 13), testosterone passed {int(G['tst_ok'].sum())}/40 (A, C, D)")
    assert ring_change > 1e-3 and nit_change > 1e-4, "TE output does not reach the bridge"
    print("SELF-TEST PASS: the measured TEs reach the stanozolol rings, cross to the photosynthesis nitrogens, and feed testosterone")

if __name__ == "__main__":
    self_test()
