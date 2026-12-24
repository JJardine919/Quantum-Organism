"""L9 operators from OQCE, corrected (THEOREM_7_CORRECTED.md).

On the J3(O) element X (27 = x1,x2,x3 + octonions a, b, c), for each pair
with the third octonion as context — (a,b|c), (b,c|a), (c,a|b):
  H    = quaternion subalgebra span{1, A, B, AB}          (4D)
  J, C = Jordan and commutator of A, B                     (inside H)
  S    = associator [K, A, B]                              (5th direction, ⊥ H)
Checked exactly every tick (Theorem 7'):  S ⊥ H  and  ‖S‖ = ‖K_⊥‖·‖AB − BA‖.
Also the 8D octonion log lens (EQUATIONS_REFERENCE 8.4) on a, b, c.
"""
import numpy as np
import j3o

M = j3o.oct_mul
E0 = np.eye(8)[0]


def octonion_log(o):
    n = np.linalg.norm(o)
    v = o[1:]; nv = np.linalg.norm(v)
    angle = float(np.arccos(np.clip(o[0] / n, -1, 1))) if n > 0 else 0.0
    return dict(ln_norm=float(np.log(n)) if n > 0 else -np.inf, angle=angle,
                axis=(v / nv) if nv > 0 else np.zeros(7))


def resolve(A, B, K):
    AB, BA = M(A, B), M(B, A)
    J, C = (AB + BA) / 2, (AB - BA) / 2
    S = M(M(K, A), B) - M(K, AB)
    span = np.array([E0, A, B, AB]).T
    dimH = int(np.linalg.matrix_rank(span, tol=1e-10))
    Q = np.linalg.qr(span)[0][:, :dimH]
    K_perp = K - Q @ (Q.T @ K)
    scale = np.linalg.norm(K) * np.linalg.norm(A) * np.linalg.norm(B) + 1e-300
    perp_err = float(np.linalg.norm(Q.T @ S) / scale)           # S ⊥ H
    norm_err = float(abs(np.linalg.norm(S) - np.linalg.norm(K_perp) * np.linalg.norm(AB - BA)) / scale)
    dim5 = int(np.linalg.matrix_rank(np.column_stack([span, S]), tol=1e-10))
    quat = float(J @ J + C @ C); fifth = float(S @ S)
    return dict(dimH=dimH, dim_with_S=dim5, fifth_share=fifth / (quat + fifth + 1e-300),
                J_dot_C=float(J @ C) / scale, perp_err=perp_err, norm_err=norm_err,
                assoc_norm=float(np.sqrt(fifth)), comm_norm=float(np.linalg.norm(C)))


def l9_oqce(X):
    a, b, c = X[3:11], X[11:19], X[19:27]
    pairs = {"ab|c": resolve(a, b, c), "bc|a": resolve(b, c, a), "ca|b": resolve(c, a, b)}
    holds = all(p["perp_err"] < 1e-9 and p["norm_err"] < 1e-9 and abs(p["J_dot_C"]) < 1e-9
                for p in pairs.values())
    return dict(pairs=pairs, theorem7_holds=holds,
                logs={k: octonion_log(o) for k, o in zip("abc", (a, b, c))})
