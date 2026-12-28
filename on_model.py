"""用 AI 模型做的兩件事，都不做 DFT：

1. check_pass：已知的過渡態是不是真的接到反應式寫的反應物和產物。
2. search：只看反應式，用 tsfinder 從頭找過渡態。找的時候完全不看已知的答案。
"""
import time
from functools import lru_cache

import numpy as np

from saddle import EV, KCAL, SAME_PASS, Reaction, apart, landing, largest_force, lengths, moved, refine, said, slide, verdict

NAMES = {"esen": "eSEN", "uma": "UMA"}
NEAR = 0.30                                     # A; a pass further from the given structure is another one
SAME_START = 0.03                               # A; two guesses this close need not both be relaxed
TRIES = 24                                      # arrangements of the two molecules that search() starts from
# How long the bonds are held in a guess, times the summed covalent radii: (breaking, forming), for a reaction that is
# half way, early or late.
PATTERNS = ((1.17, 1.17), (1.10, 1.32), (1.32, 1.10))
SPRING, HELD_FMAX, HELD_STEPS = 1.0, 0.02, 200  # Ha/A^2; Ha/A; steps
BAND, MOST_DFT = 0.08, 3                        # eV above the best and number of passes for DFT, as in tsfind.certify


# --- the models -----------------------------------------------------------------------------------

@lru_cache(None)
def load_once():
    """Let every surface that tsfind makes share one copy of the model instead of reading it again."""
    from fairchem.core import pretrained_mlip

    pretrained_mlip.get_predict_unit = lru_cache(None)(pretrained_mlip.get_predict_unit)


class Model:
    """One of tsfind's learned surfaces for one molecule. It remembers the last structure it was asked about."""

    calls = 0                                   # of all of them together

    def __init__(self, key, symbols, device):
        from tsfind.surfaces import make_surface

        load_once()
        self.raw, self.at, self.curved_at = make_surface(key, symbols, device=device), None, None

    def both(self, x):
        """(energy in Ha, gradient in Ha/A)"""
        if self.at is None or not np.array_equal(self.at, x):
            self.value = float(self.raw.energy(x)), np.asarray(self.raw.gradient(x), float).reshape(-1)
            self.at, Model.calls = np.array(x, float), Model.calls + 1
        return self.value

    def energy(self, x):
        return self.both(x)[0]

    def gradient(self, x):
        return self.both(x)[1].copy()

    def hessian(self, x, h=0.01):
        """The curvature in Ha/A^2, from the gradients at 0.01 A to either side along every coordinate."""
        if self.curved_at is None or not np.array_equal(self.curved_at, x):
            rows = []
            for i in range(len(x)):
                step = np.zeros(len(x))
                step[i] = h
                rows.append((self.both(x + step)[1] - self.both(x - step)[1]) / (2 * h))
            self.curved, self.curved_at = (np.array(rows) + np.array(rows).T) / 2, np.array(x, float)
        return self.curved


def separated(case, key, device, note=None):
    """Energy in Ha of the reactant molecules of the files, each alone; relaxed on this model if there is a `note`."""
    from reading import bonded
    from saddle import Molecule

    total = 0.0
    for part in case["reactants"]:
        pes, x = Model(key, part["symbols"], device), np.ravel(part["x"])
        if note:
            total += refine(pes, Molecule(part["symbols"], bonded(part["symbols"], x)), x, note, climbing=False)["e"]
        else:
            total += pes.both(x)[0]
    return total if case["reactants"] else None


# --- 1. does the known transition state connect the two ends? -------------------------------------------

def check_pass(case, key, device, note):
    """Follow the known transition state down on both sides, in two ways that do not depend on each other."""
    rx, ts, began, calls = Reaction(case["rx"]), case["ts"], time.time(), Model.calls
    pes, x, mode = Model(key, rx.symbols, device), np.ravel(ts["x"]), np.ravel(ts["mode"])
    e, g = pes.both(x)
    q, zero = dict(name=case["name"], model=key, force=largest_force(g)), separated(case, key, device)
    q["barrier"] = None if zero is None else (e - zero) * KCAL      # at the very structures of the files
    note("  從檔案的結構，沿著檔案裡的虛頻往兩側")
    q["given"] = slide(pes, rx, x, mode, note)
    note(f"  找 {NAMES[key]} 自己在旁邊的山口")
    own = q["own"] = refine(pes, rx, x, note, follow=mode / np.linalg.norm(mode))
    own.update(moved=moved(x, own["x"]), apart=apart(rx.symbols, x, own["x"]), lengths=lengths(rx, own["x"]), sides=None)
    if own["settled"] and own["n_negative"] and own["apart"] < NEAR:
        own["sides"] = slide(pes, rx, own["x"], own["mode"], note)
    both = [verdict(sides) for sides in (q["given"], own["sides"]) if sides]
    clear = set(both) - {"open"}
    q["verdict"] = clear.pop() if len(clear) == 1 else "mixed" if clear else "open"
    q.update(calls=Model.calls - calls, seconds=round(time.time() - began), finished=True)
    return q


# --- 2. from the SMILES alone -----------------------------------------------------------------------------

def guesses(rx, pes, note, tries=TRIES):
    """Structures near a pass, made from the SMILES: the two molecules put together in many ways.

    The bonds that change are pulled to lengths between made and broken while everything else relaxes on the model.
    tsfinder itself takes its guesses from RitS or from the restrained drive; this stands in for RitS.
    """
    from atomistic_foundation.saddle.minimize import fire_minimize
    from tsfind.drive import Restrained
    from tsfind.endpoints import embed_fragment, place_fragments

    left, right = (side.split(".") for side in rx.smiles.split(">>"))
    parts, meet, part_of = (left, rx.forming, rx.breaking) if len(left) == 2 else (right, rx.breaking, rx.forming)
    if len(parts) != 2:
        note("  兩端都不是兩個分子，不能這樣湊")
        return []
    found = []
    for k in range(tries):
        early = PATTERNS[k % len(PATTERNS)]
        goal = {**dict.fromkeys(rx.breaking, early[0]), **dict.fromkeys(rx.forming, early[1])}
        goal = {pair: factor * rx.bond_scale(pair) for pair, factor in goal.items()}
        try:
            a, b = (dict(maps=maps, syms=syms, pos=dict(zip(maps, x)))
                    for maps, syms, x in (embed_fragment(smiles, seed=101 * k + 7) for smiles in parts))
            touch = [(i, j) if i in a["maps"] else (j, i) for i, j in meet]
            touch = [(i, j) for i, j in touch if i in a["maps"] and j in b["maps"]]
            d0 = np.array([goal[tuple(sorted(pair))] for pair in touch]) + 0.2
            pos, _, _ = place_fragments(a, b, touch, d0=d0, n_start=3, seed=k)
            place = {**a["pos"], **dict(zip(b["maps"], pos))}
            x = np.concatenate([place[i] for i in sorted(place)])
            x = fire_minimize(Restrained(pes, list(goal), list(goal.values()), SPRING), x, fmax_tol=HELD_FMAX,
                              max_iter=HELD_STEPS).x
        except Exception as exc:                # one arrangement that does not work out is no reason to stop
            note(f"  第 {k + 1} 種擺法做不出來（{type(exc).__name__}）")
            continue
        same = next((i for i, (_, y) in enumerate(found) if apart(rx.symbols, x, y) < SAME_PASS), None)
        note(f"  第 {k + 1} 種擺法" + ("" if same is None else "，和前面的一樣"))
        if same is None:
            found.append((pes.energy(x), x))
        elif pes.energy(x) < found[same][0]:
            found[same] = pes.energy(x), x
    return [x for _, x in sorted(found, key=lambda f: f[0])]


def search(q, device, folder, note, samples=None):
    """tsfinder's own stages on eSEN, from the reaction alone: both ends, guesses, refinement, screen, ranking.

    `q` is the reaction as reading.reaction() gives it, so nothing about the known answer can get in here. What
    survives tsfinder's screen is then relaxed completely and followed down once more with the strict test.
    """
    import warnings

    from tsfind import ensemble
    from tsfind.drive import run_drive
    from tsfind.endpoints import build_endpoints
    from tsfind.geometry import read_xyz_frames
    from tsfind.reactions import reaction_from_smiles
    from tsfind.run import Checkpoint
    from tsfind.surfaces import make_surface

    warnings.filterwarnings("ignore", message="fire_minimize did not converge")
    began, calls = time.time(), Model.calls
    rx, strict = reaction_from_smiles(q["name"], q["smiles"]), Reaction(q)
    pes, store = Model("esen", rx.symbols, device), Checkpoint(folder / "checkpoint.npz")
    note("  兩端：tsfind endpoints 的做法")
    ends = build_endpoints(lambda symbols: Model("esen", symbols, device), rx, checkpoint=store, log=note)
    out = dict(name=q["name"], binding={k: end.binding_eV for k, end in ends.items()},
               apart=ends["react"].energy_separated, drive=None)
    frames, source = [], []
    if samples:
        frames = [np.ravel(x) for x in read_xyz_frames(samples)]
        source = ["samples"] * len(frames)
    note("  猜測：tsfind drive")
    drive = run_drive(pes, rx, ends["react"].x, ends["prod"].x, checkpoint=store, log=note)
    out["drive"] = dict(kcal=drive.barrier_estimate / EV * KCAL, ok=drive.intermediate_ok,
                        converged=drive.refine_converged)
    if drive.refine_converged:
        frames.append(drive.x_seed)
        source.append("drive")
    note(f"  猜測：從反應式湊 {TRIES} 種擺法")
    made = store.get("guesses")
    if made is None:
        made = np.array(guesses(rx, pes, note))
        store.put("guesses", made)
    frames += list(made)
    source += ["guess"] * len(made)
    note(f"  一共 {len(frames)} 個不同的猜測，用 tsfind search 的方法精修和篩選")
    ranked = ensemble.run_ensemble(pes, rx, frames, ends["react"].x, x_prod=ends["prod"].x, checkpoint=store, log=note)
    kept = ensemble.survivors(ranked)
    out.update(tried=len(frames), converged=sum(c.converged for c in ranked), kept=len(kept), soft=0, passes=[])
    begun = []                                  # (where a relaxation began, the pass it led to)
    for c in kept:
        if c.unresolved and landing(strict, c.x)["how"] in ("same", "swapped"):
            note(f"  s{c.index}（{source[c.index]}）tsfind 說虛頻太弱看不清楚，而且一根鍵都沒動，不是這個反應的山口")
            out["soft"] += 1
            continue
        note(f"  s{c.index}（{source[c.index]}）放鬆到底")
        near = next((o for x, o in begun if apart(rx.symbols, c.x, x) < SAME_START), None)
        if near is None:
            p = refine(pes, strict, c.x, note)
            near = next((o for o in out["passes"] if apart(rx.symbols, p["x"], o["x"]) < SAME_PASS), None)
            begun.append((c.x, near or p))
        if near:
            near["from"].append(source[c.index])
            note("    和前面的是同一個山口")
            continue
        p.update({"from": [source[c.index]], "lengths": lengths(strict, p["x"]), "sides": None, "verdict": "open"})
        if p["settled"] and p["n_negative"]:
            p["sides"] = slide(pes, strict, p["x"], p["mode"], note)
            p["verdict"] = verdict(p["sides"])
            note("    " + "；".join(said(side) for side in p["sides"]))
        out["passes"].append(p)
    out["passes"].sort(key=lambda p: (p["verdict"] != "yes", p["e"]))
    out.update(calls=Model.calls - calls, seconds=round(time.time() - began), finished=True)
    return out


def for_dft(found):
    """The passes that DFT should look at: the best one and those too close to it for the model to tell."""
    good = [p for p in found["passes"] if p["verdict"] == "yes"]
    return [p for p in good if (p["e"] - good[0]["e"]) * EV <= BAND][:MOST_DFT]
