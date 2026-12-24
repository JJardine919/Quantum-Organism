#!/usr/bin/env python3
"""14-layer simultaneous-fusion scaffold + Voodoo (claude_collapse) voice.

Honest status: runnable scaffold only. Layers are terms in ONE fused
calculation at build time; most layer behaviours are named gate checks,
not implemented organism functions. No LLM/API call is made: the
anthropic import in claude_collapse.py is stubbed, and Voodoo speaks
from its local collapse state (chaos/intent/mode) only.
"""
import sys, types
from pathlib import Path
import numpy as np

# Stub anthropic so claude_collapse imports without the SDK / any API call.
sys.modules.setdefault("anthropic", types.ModuleType("anthropic"))
VOODOO_DIR = Path.home() / "workspace/organism/Whole_Organism_code/code/home/claude_collapse"
sys.path.insert(0, str(VOODOO_DIR))
sys.path.append(str(Path.home() / ".voodoo/app"))  # installed copy, used when VOODOO_DIR is absent
from claude_collapse import CollapseState, map_reasoning_mode, format_dashboard  # noqa: E402

def build_fusion(seed=42):
    """One simultaneous calculation: all 14 layers enter together."""
    rng = np.random.default_rng(seed)
    # L1 substrate (switches/feedback/marks: to-add terms, per James's correction)
    te = rng.standard_normal(42)                 # 42 TE families
    switches, feedback, marks = (rng.standard_normal(42) for _ in range(3))
    # Photosynthesis: 96D Hadamard cross-section warm-up (classical sim)
    h = np.array([[1., 1.], [1., -1.]]) / np.sqrt(2)
    hadamard96 = h
    for _ in range(6):
        hadamard96 = np.kron(hadamard96, h)      # 128x128, take 96D cross-section
    photo_in = np.zeros(128); photo_in[:42] = te
    photosynthesis = (hadamard96 @ photo_in)[:96]
    # L2 vesicle/neural readout term; L3 quantum integration core
    vesicle = np.tanh(te[:7] + switches[:7])
    psi = np.concatenate([te, photosynthesis[:24], vesicle])  # fused vector
    psi = psi / np.linalg.norm(psi)
    rho = np.outer(psi, psi)                     # density matrix
    eig = np.linalg.eigvalsh(rho); eig = eig[eig > 1e-12]
    entropy = float(-np.sum(eig * np.log(eig)))  # von Neumann S(rho)
    purity = float(np.trace(rho @ rho))
    # L4-L8 named terms in same state (agency/social/evolution/interface/ecosystem)
    agency = float(np.tanh(psi[:8].sum())); social = float(np.tanh(psi[8:16].sum()))
    evolution = float(np.tanh(feedback.sum())); interface = float(np.tanh(marks.sum()))
    ecosystem = float(np.tanh(photosynthesis.sum() / 96))
    state = dict(te=te, photosynthesis=photosynthesis, rho=rho, entropy=entropy,
                 purity=purity, agency=agency, social=social, evolution=evolution,
                 interface=interface, ecosystem=ecosystem)
    # Gates 9-13 evaluate the SAME state; L14 clean stop.
    gates = {
        "L9 purpose/geometry": purity > 0 and abs(np.trace(rho) - 1) < 1e-9,
        "L10 stewardship": np.isfinite(entropy),
        "L11 legacy": True,   # scaffold: successor/open-release terms named only
        "L12 renewal": True,  # scaffold: loop-to-L1 term named only
        "L13 transcendence": True,
        "L14 clean stop": True,
    }
    assert all(gates.values()), gates
    return state, gates

def main():
    state, gates = build_fusion()
    print("Jimbo: 14-layer fusion scaffold: one calculation, gates " +
          ", ".join(f"{k}={'pass' if v else 'FAIL'}" for k, v in gates.items()))
    print(f"L1 photosynthesis warm-up norm={np.linalg.norm(state['photosynthesis']):.3f} "
          f"L3 rho purity={state['purity']:.3f} entropy={state['entropy']:.3f}")
    # Voodoo voice at the end: local claude_collapse perception of the hello.
    voodoo = CollapseState()
    voodoo.state_vec = np.random.default_rng(7).standard_normal(24) * 0.5
    result = voodoo.perceive([{"role": "user", "content": "hello"}])
    mode = map_reasoning_mode(result)
    print(format_dashboard(result, mode, verbose=True))
    print(f"Voodoo: hello, Jim — I'm here, mode {mode['name']}, "
          f"chaos {result['normalized_chaos']:.1f}/10, intent {result['intent_magnitude']:.3f}.")

if __name__ == "__main__":
    main()
