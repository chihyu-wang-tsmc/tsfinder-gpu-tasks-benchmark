"""用 AI 模型做的兩件事，都不做 DFT：

1. check_pass：已知的過渡態是不是真的接到反應式寫的反應物和產物。
2. search：只看反應式，用 tsfinder 從頭找過渡態。找的時候完全不看已知的答案。
"""
import hashlib
import time
from functools import lru_cache
from itertools import combinations

import numpy as np

from reading import bonded
from saddle import (EV, KCAL, SAME_PASS, Molecule, Reaction, apart, landing, largest_force, lengths, moved, refine, said,
                    slide, stretch, verdict)

NAMES = {"esen": "eSEN", "uma": "UMA"}
NEAR = 0.30                                     # A; a pass further from the given structure is another one
SAME_START = 0.03                               # A; two guesses this close need not both be relaxed
TRIES, MOST, BEST = 20, 4, 8                    # drawings for each pattern below, up to MOST times as many for molecules
                                                # that can turn, and how many of them search() keeps
# How long the bonds that change are held in a guess, times the summed covalent radii: (breaking, breaking with H,
# forming, forming with H). The certified transition states of this project are of the second and third kind, where the
# hydrogen moves before or after the heavy atoms have changed partners.
PATTERNS = ((1.17, 1.17, 1.17, 1.17), (1.05, 1.35, 1.18, 1.17), (1.22, 1.10, 1.00, 1.45))
SHARPEST, CLASH = 65, 0.85                      # degrees between two bonds of an atom that reacts; A between two atoms
SPRING = 1.0                                    # Ha/A^2, on the bonds that are held
ROUGH, CLOSE = (0.02, 100), (0.004, 150)        # force in Ha/A and steps: for every drawing, then for the lowest ones
BAND, MOST_DFT = 0.08, 3                        # eV above the best and number of passes for DFT, as in tsfind.certify
TOO_HIGH = 0.80                                 # eV above the best pass; relaxing completely gained at most 0.66 so far


# --- the models -----------------------------------------------------------------------------------

@lru_cache(None)
def prepare():
    """Let every surface that tsfind makes share one copy of the model instead of reading it again, and let tsfinder's
    own curvatures ask for all their gradients at once; it has a place for that."""
    from atomistic_foundation.saddle import refine, verify
    from fairchem.core import pretrained_mlip

    pretrained_mlip.get_predict_unit, plain = lru_cache(None)(pretrained_mlip.get_predict_unit), verify._fd_hessian

    def together(pes, x, h, *, gradient_map=None):
        return plain(pes, x, h, gradient_map=gradient_map or getattr(pes, "gradients", None))

    verify._fd_hessian = refine._fd_hessian = together


class Model:
    """One of tsfind's learned surfaces for one molecule. It remembers the last structure it was asked about."""

    calls, runs, group = 0, 0, 32               # structures, times the model ran, and how many structures it takes at once

    def __init__(self, key, symbols, device):
        from tsfind.surfaces import make_surface

        prepare()
        self.symbols = list(symbols)
        self.raw, self.at, self.curved_at = make_surface(key, symbols, device=device), None, None

    def both(self, x):
        """(energy in Ha, gradient in Ha/A)"""
        if self.at is None or not np.array_equal(self.at, x):
            self.value = float(self.raw.energy(x)), np.asarray(self.raw.gradient(x), float).reshape(-1)
            self.at, Model.calls, Model.runs = np.array(x, float), Model.calls + 1, Model.runs + 1
        return self.value

    def many(self, xs):
        """both() of several structures. The model takes a whole group of them at once: on a graphics card that is hardly
        slower than a single one."""
        from ase import Atoms
        from fairchem.core.datasets.atomic_data import atomicdata_list_to_batch

        size = Model.group                      # it can shrink on the way
        if len(xs) > size:
            return [y for k in range(0, len(xs), size) for y in self.many(xs[k:k + size])]
        if len(xs) < 2:
            return [self.both(x) for x in xs]
        try:
            calc = self.raw.calc
            q = calc.predictor.predict(atomicdata_list_to_batch([calc.a2g(Atoms(
                self.symbols, np.reshape(x, (-1, 3)), info=dict(charge=0, spin=1))) for x in xs]))
            e, f = (q[key].detach().cpu().numpy().astype(float) for key in ("energy", "forces"))
        except Exception:                       # most likely not enough memory: smaller groups from now on
            e = None
        if e is None:                           # only here, where what the failed attempt held has been let go
            Model.group = len(xs) // 2
            return self.many(xs)
        Model.calls, Model.runs = Model.calls + len(xs), Model.runs + 1
        return list(zip((e.reshape(-1) / EV).tolist(), -f.reshape(len(xs), -1) / EV))

    def energy(self, x):
        return self.both(x)[0]

    def gradient(self, x):
        return self.both(x)[1].copy()

    def gradients(self, xs):
        return [g for _, g in self.many(xs)]

    def hessian(self, x, h=0.01):
        """The curvature in Ha/A^2, from the gradients at 0.01 A to either side along every coordinate."""
        if self.curved_at is None or not np.array_equal(self.curved_at, x):
            steps = h * np.eye(len(x))
            ahead, behind = np.split(np.array(self.gradients([*(x + steps), *(x - steps)])), 2)
            rows = (ahead - behind) / (2 * h)
            self.curved, self.curved_at = (rows + rows.T) / 2, np.array(x, float)
        return self.curved


def separated(case, key, device, note=None):
    """Energy in Ha of the reactant molecules of the files, each alone; relaxed on this model if there is a `note`."""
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
    rx, ts, began, calls, runs = Reaction(case["rx"]), case["ts"], time.time(), Model.calls, Model.runs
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
    q.update(calls=Model.calls - calls, runs=Model.runs - runs, seconds=round(time.time() - began), finished=True)
    return q


# --- 2. from the SMILES alone -----------------------------------------------------------------------------

def skeleton(rx):
    """The transition state as a molecule of RDKit, with the bonds of both ends, and which atom of it has which number."""
    from rdkit import Chem

    how = Chem.SmilesParserParams()
    how.removeHs = False
    m = Chem.RWMol(Chem.MolFromSmiles(rx.smiles.split(">>")[0], how))
    at = {a.GetAtomMapNum(): a.GetIdx() for a in m.GetAtoms()}
    for i, j in rx.breaking:
        m.GetBondBetweenAtoms(at[i], at[j]).SetBondType(Chem.BondType.SINGLE)
    for i, j in rx.forming:
        m.AddBond(at[i], at[j], Chem.BondType.SINGLE)
    for i in {i for pair in rx.breaking + rx.forming for i in pair}:
        m.GetAtomWithIdx(at[i]).SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    m = m.GetMol()
    m.UpdatePropertyCache(strict=False)
    Chem.SanitizeMol(m, Chem.SANITIZE_SYMMRINGS | Chem.SANITIZE_SETCONJUGATION | Chem.SANITIZE_SETHYBRIDIZATION)
    return m, at


def turning(m):
    """How many bonds can turn: outside rings, and with another heavy atom at both ends."""
    def branches(atom):
        return sum(a.GetAtomicNum() > 1 for a in atom.GetNeighbors()) > 1

    return sum(not b.IsInRing() and branches(b.GetBeginAtom()) and branches(b.GetEndAtom()) for b in m.GetBonds())


def draw(m, at, goal, seed):
    """The whole transition state drawn at random by RDKit from the distances its atoms may have, or None.

    The bonds that change get the lengths in `goal`. The angles at the atoms that react are left open, so any neighbour
    of a silicon with five of them can end up opposite to what comes in or to what leaves.
    """
    from rdkit import DistanceGeometry
    from rdkit.Chem import rdDistGeom

    B, angles = rdDistGeom.GetMoleculeBoundsMatrix(m, doTriangleSmoothing=False), {}

    def bound(i, j, low, high):                 # above the diagonal the longest distance, below it the shortest
        B[min(i, j), max(i, j)], B[max(i, j), min(i, j)] = high, low

    for (i, j), length in goal.items():
        bound(at[i], at[j], length - 0.03, length + 0.03)
    for c in sorted({at[i] for pair in goal for i in pair}):
        near = [(a.GetIdx(), (B[c, a.GetIdx()] + B[a.GetIdx(), c]) / 2) for a in m.GetAtomWithIdx(c).GetNeighbors()]
        for (i, u), (j, v) in combinations(sorted(near), 2):
            if m.GetBondBetweenAtoms(i, j) is None:
                low, high = angles.get((i, j), (0, np.inf))                 # two atoms can share two neighbours
                shortest = np.sqrt(u * u + v * v - 2 * u * v * np.cos(np.radians(SHARPEST)))
                angles[i, j] = max(low, shortest), min(high, u + v)
    for (i, j), (low, high) in angles.items():
        bound(i, j, min(low, high - 0.1), high)
    DistanceGeometry.DoTriangleSmoothing(B)
    p = rdDistGeom.EmbedParameters()
    p.SetBoundsMat(B)
    p.randomSeed, p.useRandomCoords, p.maxIterations, p.ignoreSmoothingFailures = seed, True, 50, True
    p.embedFragmentsSeparately = False          # else RDKit objects to a silicon with five bonds
    if rdDistGeom.EmbedMolecule(m, p) < 0:
        return None
    return m.GetConformer().GetPositions()[[at[i] for i in sorted(at)]].reshape(-1)


def relax_all(pes, starts, goal, fmax, steps):
    """tsfinder's fire_minimize, step for step, but for many structures at once and with the bonds in `goal` held there
    by springs. (energy, structure) of each, the lowest first."""
    pairs, want = np.array(list(goal)) - 1, np.array(list(goal.values()))
    every = [dict(x=np.array(x, float), v=np.zeros(len(x)), dt=0.1, a=0.1, good=0, left=True) for x in starts]
    for _ in range(steps):
        now = [q for q in every if q["left"]]
        for q, g in zip(now, pes.gradients([q["x"] for q in now])):
            d, B = stretch(q["x"], pairs)
            F = -g - SPRING * (d - want) @ B
            q["left"] = largest_force(F) >= fmax                    # also no longer if the forces are not numbers
            if not q["left"]:
                continue
            if F @ q["v"] > 0:
                q["good"] += 1
                q["v"] = (1 - q["a"]) * q["v"] + q["a"] * np.linalg.norm(q["v"]) * F / (np.linalg.norm(F) + 1e-12)
                if q["good"] > 5:
                    q["dt"], q["a"] = min(q["dt"] * 1.1, 0.3), q["a"] * 0.99
            else:
                q.update(v=np.zeros(len(F)), good=0, dt=q["dt"] * 0.5, a=0.1)
            q["v"] = q["v"] + q["dt"] * F
            q["x"] = q["x"] + q["dt"] * q["v"]
    xs = [q["x"] for q in every]
    return sorted(((e, x) for (e, _), x in zip(pes.many(xs), xs) if np.isfinite(e)), key=lambda f: f[0])


def guesses(rx, strict, pes, note):
    """Structures near a pass, made from the SMILES alone: drawn at random, then relaxed on the model with the bonds that
    change held at the lengths of a pattern. The lowest ones of every pattern.

    tsfinder itself takes its guesses from RitS or from the restrained drive; this stands in for RitS.
    """
    from rdkit import rdBase

    quiet = rdBase.BlockLogs()                  # works as long as it exists
    m, at = skeleton(rx)
    tries, react = TRIES * min(1 + turning(m), MOST), {i for pair in rx.breaking + rx.forming for i in pair}

    def others(pairs):                          # the bonds that are no part of the reaction
        return {pair for pair in pairs if not pair <= react}

    def crowded(x, goal):
        p = x.reshape(-1, 3)
        d = np.linalg.norm(p[:, None] - p[None], axis=-1) + np.diag([np.inf] * len(p))
        for i, j in goal:
            d[i - 1, j - 1] = d[j - 1, i - 1] = np.inf
        return d.min() < CLASH

    def relaxed(starts, goal, fmax, steps):
        """(energy, structure) of the different ones that are still this reaction, the lowest first."""
        found = []
        for e, x in relax_all(pes, starts, goal, fmax, steps):
            if others(strict.bonded(x)) == others(strict.bonds["reactant"]) and not any(
                    apart(rx.symbols, x, y) < SAME_PASS for _, y in found):
                found.append((e, x))
        return found

    kept = []
    for n, held in enumerate(PATTERNS):
        goal, starts = {}, []
        for pairs, kind in ((rx.breaking, 0), (rx.forming, 2)):
            for i, j in pairs:
                goal[i, j] = held[kind + ("H" in (rx.symbols[i - 1], rx.symbols[j - 1]))] * rx.bond_scale((i, j))
        for k in range(5 * tries):              # a drawing takes no time; some have atoms on top of each other
            x = draw(m, at, goal, 1000 * n + k + 1) if len(starts) < tries else None
            if x is not None and not crowded(x, goal):
                starts.append(x)
        rough = relaxed(starts, goal, *ROUGH)
        found = relaxed([x for _, x in rough[:3 * BEST]], goal, *CLOSE)[:BEST]
        kept += [x for _, x in found]
        note(f"  第 {n + 1} 種鍵長：隨機畫 {len(starts)} 個，放鬆後有 {len(rough)} 個不同的，留最低的 {len(found)} 個")
    return kept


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
    began, calls, runs = time.time(), Model.calls, Model.runs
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
    note("  猜測：從反應式隨機畫")
    made = store.get("drawn")
    if made is None:
        made = np.array(guesses(rx, strict, pes, note))
        store.put("drawn", made)
    frames += list(made)
    source += ["guess"] * len(made)
    note(f"  一共 {len(frames)} 個不同的猜測，用 tsfind search 的方法精修和篩選")
    these = hashlib.sha1(np.round(frames, 6).tobytes()).hexdigest()[:8]         # other guesses, other file
    ranked = ensemble.run_ensemble(pes, rx, frames, ends["react"].x, x_prod=ends["prod"].x, log=note,
                                   checkpoint=Checkpoint(folder / f"refined_{these}.npz"))
    kept = ensemble.survivors(ranked)
    out.update(tried=len(frames), converged=sum(c.converged for c in ranked), kept=len(kept), soft=0, high=0, passes=[])
    begun = []                                  # (where a relaxation began, the pass it led to)
    for n, c in enumerate(kept):                # the lowest first
        if pes.energy(c.x) > min((p["e"] for p in out["passes"] if p["verdict"] == "yes"), default=np.inf) + TOO_HIGH / EV:
            out["high"] = len(kept) - n
            note(f"  剩下 {out['high']} 個比最好的高 {TOO_HIGH} eV 以上，不用再看")
            break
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
    out.update(calls=Model.calls - calls, runs=Model.runs - runs, seconds=round(time.time() - began), finished=True)
    return out


def for_dft(found):
    """The passes that DFT should look at: the best one and those too close to it for the model to tell."""
    good = [p for p in found["passes"] if p["verdict"] == "yes"]
    return [p for p in good if (p["e"] - good[0]["e"]) * EV <= BAND][:MOST_DFT]
