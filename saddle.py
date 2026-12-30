"""找山口、往兩側滑下去、認出停在哪裡。模型和 DFT 都用這一份，除了 numpy 和 tsfinder 不需要別的套件。

過渡態是反應路上的最高點，像翻山一定要過的山口，程式裡叫 pass。能量是 Ha，長度是 Å。
"""
from itertools import combinations

import numpy as np

from reading import bonded

EV, KCAL, CM = 27.211386245988, 627.5094740631, 521.47      # Ha -> eV, kcal/mol; sqrt(eV / A^2 / amu) -> cm^-1
MASS = {"H": 1.008, "B": 10.81, "C": 12.011, "N": 14.007, "O": 15.999, "F": 18.998, "Si": 28.085, "P": 30.974,
        "S": 32.06, "Cl": 35.45, "Br": 79.904, "I": 126.90}
SETTLED, TO_GAIN = 0.0005, 0.0005               # Ha/A; eV that the quadratic model still sees below
SOFT, UP, DOWN, MOST = 0.001, 0.10, 0.20, 80    # Ha/A^2; A that an atom moves at most in one step; steps
RENEW = 10                                      # steps on one exact Hessian
PUSHES, PUSH = 3, 0.25                          # rounds; A
EXPECTED = 0.003                                # Ha/A that the forces may be off after a step of full length
SIDE_STEP = 0.30                                # A to either side of a pass, as in tsfind
ACROSS = 1.10                                   # times the summed radii, for two atoms on the same third one
SAME_PASS = 0.08                                # A; copies of one pass were up to 0.05 apart, two passes at least 0.18


class Molecule:
    """What the relaxation has to know: the elements, the stiff distances and, for a reaction, the bonds that change."""

    def __init__(self, symbols, bonds, breaking=(), forming=()):
        self.symbols, self.changing, self.breaks = list(symbols), np.array([*breaking, *forming], int) - 1, len(breaking)
        bonds = set(map(frozenset, bonds))
        near = bonds | {a ^ b for a in bonds for b in bonds if len(a & b) == 1}
        self.stiff = np.array(sorted(map(sorted, near)), int).reshape(-1, 2) - 1    # bonded, or bonded to the same atom


class Reaction(Molecule):
    """A reaction as reading.reaction() gives it."""

    def __init__(self, q):
        self.name, self.smiles = q["name"], q["smiles"]
        self.bonds = {end: set(map(frozenset, pairs)) for end, pairs in q["bonds"].items()}
        super().__init__(q["symbols"], self.bonds["reactant"] | self.bonds["product"], q["breaking"], q["forming"])
        self.labels, stay = [self.label(pair) for pair in q["changing"]], self.bonds["reactant"] & self.bonds["product"]
        self.across = {a ^ b for a in stay for b in stay if len(a & b) == 1} - self.bonds["reactant"] - self.bonds["product"]

    def bonded(self, x):
        """The bonds in x. Two atoms on the same third one have to be closer than others to count, because a ring of four
        atoms holds them almost as near to each other as a bond would."""
        return bonded(self.symbols, x) - (self.across - bonded(self.symbols, x, ACROSS))

    def label(self, pair):
        return "-".join(f"{self.symbols[i - 1]}{i}" for i in sorted(pair))


# --- directions ---------------------------------------------------------------------------------

def largest_force(g):
    return float(np.linalg.norm(np.asarray(g).reshape(-1, 3), axis=1).max())


def shape_only(weight, centred):
    """An orthonormal basis of all ways to move the atoms except shifting and turning the whole molecule."""
    shifts = [np.tile(e, (len(centred), 1)) for e in np.eye(3)]
    turns = [np.cross(e, centred) for e in np.eye(3)]
    whole = np.array([(weight[:, None] * v).ravel() for v in shifts + turns]).T
    u, size, _ = np.linalg.svd(whole, full_matrices=True)
    return u[:, int((size > 1e-4 * size[0]).sum()):]        # a linear molecule turns in two ways only


def directions(H, x):
    """(curvature, direction) of every way to change the shape, from the most downward one up; directions in columns."""
    p = np.asarray(x).reshape(-1, 3)
    Q = shape_only(np.ones(len(p)), p - p.mean(0))
    lam, V = np.linalg.eigh(Q.T @ H @ Q)
    return lam, Q @ V


def frequencies(H, x, symbols):
    """All vibrations in cm^-1, imaginary ones as negative numbers, as Gaussian and PySCF work them out."""
    m, p = np.array([MASS[s] for s in symbols]), np.asarray(x).reshape(-1, 3)
    Q, w = shape_only(np.sqrt(m), p - m @ p / m.sum()), np.repeat(m, 3) ** -0.5
    lam = np.linalg.eigvalsh(Q.T @ (H * EV * np.outer(w, w)) @ Q)
    return np.sign(lam) * CM * np.sqrt(np.abs(lam))


def stretch(x, pairs):
    """The distances of these pairs of atoms, and the matrix that turns a small step into the change of each."""
    p, (i, j), rows = np.asarray(x).reshape(-1, 3), pairs.T, np.arange(len(pairs))
    d = np.linalg.norm(p[i] - p[j], axis=1)
    B = np.zeros((len(pairs), len(p), 3))
    B[rows, i], B[rows, j] = (p[i] - p[j]) / d[:, None], (p[j] - p[i]) / d[:, None]
    return d, B.reshape(len(pairs), -1)


def reaction_in(rx, x, U):
    """How much of the reaction is in each direction, A per A: bonds that break grow while those that form shrink."""
    change = stretch(x, rx.changing)[1] @ U
    return np.abs(change[:rx.breaks].sum(0) - change[rx.breaks:].sum(0))


def along_arcs(rx, x, s):
    """x + s, with the parts of the molecule that turn going along arcs.

    On a straight line their bonds would stretch, and the stiff forces from that would drown the weak ones that matter
    here. So every distance between two atoms that are bonded, or bonded to the same atom, changes by what s means to
    first order and by nothing more.
    """
    d, B = stretch(x, rx.stiff)
    want, y = d + B @ s, x + s
    for _ in range(30):
        d, B = stretch(y, rx.stiff)
        fix = np.linalg.pinv(B, rcond=0.03) @ (want - d)
        y = y + fix
        if np.abs(fix).max() < 1e-7:
            break
    return y


def felt(rx, H, g, x):
    """The curvature that steps along arcs feel: H without the part that comes from bonds under force turning."""
    p, H = np.asarray(x).reshape(-1, 3), H.copy()
    d, B = stretch(x, rx.stiff)
    for (i, j), r, f in zip(rx.stiff, d, np.linalg.pinv(B, rcond=0.03).T @ g):
        u = (p[i] - p[j]) / r
        turn, a, b = f / r * (np.eye(3) - np.outer(u, u)), slice(3 * i, 3 * i + 3), slice(3 * j, 3 * j + 3)
        H[a, a] -= turn
        H[b, b] -= turn
        H[a, b] += turn
        H[b, a] += turn
    return H


def updated(H, s, y):
    """Bofill's update of the curvature after a step s that changed the gradient by y."""
    e, ss = y - H @ s, float(s @ s)
    ee, es = float(e @ e), float(e @ s)
    if ss < 1e-12 or ee < 1e-12:
        return H
    phi = es * es / (ee * ss)
    one = np.outer(e, e) / es if abs(es) > 1e-12 else 0.0
    two = (np.outer(e, s) + np.outer(s, e)) / ss - es * np.outer(s, s) / ss ** 2
    H = H + phi * one + (1 - phi) * two
    return (H + H.T) / 2


# --- all the way down, or up to the pass itself ---------------------------------------------------

def tighten(pes, rx, x, climbing, note, follow=None):
    """Relax completely: down along every direction, except up along the reaction's own one if `climbing`.

    With `follow`, that is the direction that continues the one given. Without it, whenever there is an exact Hessian it
    is the one with most of the reaction in it among those that curve downward, and between two of them the one that
    continues the last. All others go down, also where the surface curves downward. A small force is not enough where
    the molecule is soft, so it also asks how much the quadratic model could still gain. An exact Hessian every RENEW
    steps and at the end, updates from the forces in between; the steps get shorter when the forces are not what the
    quadratic model said. Returns (x, the reaction's direction there, steps, whether it settled).
    """
    given = follow is not None
    (e, g), H, age, reach, step = pes.both(x), pes.hessian(x), 0, 0.5, 0
    while True:
        lam, U = directions(felt(rx, H, g, x), x)
        t, sinking = None, np.ones(len(lam), bool)
        if climbing:
            if age or given:
                t = int(np.argmax(np.abs(U.T @ follow)))
            else:
                t = int(np.argmax(reaction_in(rx, x, U[:, :max(int((lam < 0).sum()), 1)])))
            follow, sinking[t] = U[:, t], False
        q, k = U.T @ g, np.maximum(np.abs(lam), SOFT)
        left = float((q ** 2 / k).sum()) / 2 * EV
        if largest_force(g) < SETTLED and left < TO_GAIN and (t is None or lam[t] < 0):
            if not age:
                return x, follow, step, True
            H, age = pes.hessian(x), 0
            continue
        if step == MOST:
            return x, follow, step, False
        sink = U[:, sinking] @ (-q[sinking] / k[sinking])
        sink *= min(1.0, reach * DOWN / max(largest_force(sink), 1e-12))
        climb = np.zeros_like(x) if t is None else follow * (q[t] / k[t])
        climb *= min(1.0, reach * UP / max(largest_force(climb), 1e-12))
        x1, step = along_arcs(rx, x, sink + climb), step + 1
        s, (e1, g1) = x1 - x, pes.both(x1)
        climb = np.zeros_like(x) if t is None else follow * (follow @ s)
        got, off = (g + g1) @ (s - climb) / 2 * EV, largest_force(g1 - g - H @ s)
        note(f"    第 {step} 步：{(e1 - e) * EV:+.4f} eV，受力 {largest_force(g1):.5f}")
        H = updated(H, s, g1 - g)
        shrink = min(1.5, max(0.5, (EXPECTED / max(off, 1e-12)) ** 0.5))
        if got > 5e-4:                          # it went up where it should go down: go back, a bit wiser
            reach *= 0.5
            if age > 1:
                H, age = pes.hessian(x), 0
            continue
        reach = min(1.0, reach * shrink)
        x, e, g, age = x1, e1, g1, age + 1
        if age == RENEW:
            H, age = pes.hessian(x), 0


def refine(pes, rx, x, note, climbing=True, follow=None):
    """Tighten, count, push away from the imaginary modes that should not be there, and again.

    Returns dict(x, mode, e, settled, n_negative, cm, steps)."""
    x, steps = np.asarray(x, float).reshape(-1), []
    while True:
        x, mode, step, settled = tighten(pes, rx, x, climbing, note, follow)
        H = pes.hessian(x)
        cm, (lam, U) = frequencies(H, x, rx.symbols), directions(H, x)
        steps.append(step)
        extra = [i for i in range(len(lam)) if lam[i] < 0]
        if climbing:
            t = int(np.argmax(np.abs(U.T @ mode)))
            mode, extra = U[:, t], [i for i in extra if i != t]
        q = dict(x=x.tolist(), mode=None if mode is None else mode.tolist(), e=pes.both(x)[0], settled=settled,
                 fmax=largest_force(pes.both(x)[1]), n_negative=int((cm < 0).sum()), cm=cm[:4].tolist(), steps=steps)
        note(f"  {'停穩' if settled else '還沒停穩'}，走了 {step} 步，虛頻 {q['n_negative']} 個，最低 {cm[0]:.0f} cm-1")
        if not settled or not extra or len(steps) > PUSHES:
            return q
        note(f"  有 {len(extra)} 個和反應無關的方向還往下彎，推開再放鬆，第 {len(steps)} 輪")
        for i in extra:
            v = U[:, i] * PUSH / largest_force(U[:, i])
            x = min((x + v, x - v), key=lambda y: pes.both(y)[0])
        if follow is not None:
            follow = mode


# --- to either side, and where that ends -------------------------------------------------------------

def molecules(bonds, symbols):
    """A key for which molecules these bonds make, whatever the numbers of equivalent atoms."""
    around = {i: [] for i in range(1, len(symbols) + 1)}
    for i, j in map(sorted, bonds):
        around[i].append(j)
        around[j].append(i)
    kind = dict(enumerate(symbols, 1))
    for _ in symbols:
        kind = {i: hash((kind[i], tuple(sorted(hash(kind[j]) for j in around[i])))) for i in kind}
    return tuple(sorted(kind.values()))


def landing(rx, x):
    """Which end of the reaction this structure is: dict(end, how, less, more).

    end is "reactant", "product" or None. how is "same" when every bond is as the SMILES says; "swapped" when the
    molecules are the right ones but equivalent atoms have changed places; "leaning" when some, but not all, of the
    bonds of the other end are there on top of its own. less and more: the bonds that differ from the closer end.
    """
    have = rx.bonded(x)
    differ = {end: (sorted(map(rx.label, bonds - have)), sorted(map(rx.label, have - bonds))) for end, bonds in rx.bonds.items()}
    near = min(differ, key=lambda end: len(differ[end][0]) + len(differ[end][1]))

    def found(end, how):
        less, more = differ[end or near]
        return dict(end=end, how=how, near=near, less=less, more=more)

    for end, bonds in rx.bonds.items():
        if have == bonds:
            return found(end, "same")
    for end, bonds in rx.bonds.items():
        if molecules(have, rx.symbols) == molecules(bonds, rx.symbols):
            return found(end, "swapped")
    ends = dict(reactant=(rx.bonds["reactant"], rx.bonds["product"]), product=(rx.bonds["product"], rx.bonds["reactant"]))
    for end, (own, other) in ends.items():
        if own < have < own | other:
            return found(end, "leaning")
    return found(None, "other")


class Arrived(Exception):
    """A side has come to one of the two ends; there is nothing left to follow."""


class Watched:
    """The surface as tsfinder's minimiser wants it. It remembers the last structure and stops at an end."""

    def __init__(self, pes, rx, e_pass, arrive, note):
        self.pes, self.rx, self.e_pass, self.arrive, self.note = pes, rx, e_pass, arrive, note
        self.steps, self.last = 0, None

    def energy(self, x):
        return self.pes.both(x)[0]

    def gradient(self, x):
        e, g = self.pes.both(x)
        self.last, self.steps = (np.array(x, float), e, largest_force(g)), self.steps + 1
        if self.steps % 25 == 0:
            self.note(f"      {self.steps} 步，{(e - self.e_pass) * EV:+.3f} eV，受力 {self.last[2]:.4f}")
        if self.last[2] < self.arrive and e < self.e_pass and landing(self.rx, x)["how"] in ("same", "swapped"):
            raise Arrived
        return g.copy()


def slide(pes, rx, x, mode, note, e_pass=None, arrive=0.002, limits=(0.002, 0.0005), most=1500):
    """0.30 A to either side of the pass at x along `mode`, then down until it is clear where that leads.

    It stops once every bond is as one of the two ends has it and the force is below `arrive`; anything else has to
    settle to the last of `limits`. Returns a list of two dicts, one for each side.
    """
    import warnings

    from atomistic_foundation.saddle.minimize import fire_minimize

    x, v = np.asarray(x, float).reshape(-1), np.asarray(mode, float).reshape(-1)
    v, e_pass, sides = v * SIDE_STEP / largest_force(v), pes.both(x)[0] if e_pass is None else e_pass, []
    for sign, side in ((1, "前"), (-1, "後")):
        at, settled, steps = x + sign * v, False, 0
        for limit in limits:
            watched = Watched(pes, rx, e_pass, arrive, note)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    settled = bool(fire_minimize(watched, at, fmax_tol=limit, max_iter=most).converged)
            except Arrived:
                settled = True
            at, e, fmax = watched.last
            steps, where = steps + watched.steps, landing(rx, at)
            if where["how"] in ("same", "swapped") or not settled:
                break
        settled = settled and e < e_pass
        sides.append(dict(where, settled=settled, steps=steps, eV=(e - e_pass) * EV, fmax=fmax, x=at.tolist()))
        note(f"    往{side}：{steps} 步，比山口低 {-sides[-1]['eV']:.2f} eV，{said(sides[-1])}")
    return sides


def said(side):
    """Where one side ended, in words."""
    if not side["settled"]:
        return "還沒停"
    name = {"reactant": "反應物", "product": "產物"}
    if side["end"]:
        return name[side["end"]] + {"same": "", "swapped": "（換了等價的原子）", "leaning": "（還靠在一起）"}[side["how"]]
    less, more = ("、".join(side[key]) for key in ("less", "more"))
    return f"不是反應物也不是產物，和{name[side['near']]}比" + "，".join(
        text for text in (f"少 {less}" if less else "", f"多 {more}" if more else "") if text)


def verdict(sides):
    """"yes": one side is the reactant and the other the product. "no": both are the same end. "other", "open"."""
    if not all(side["settled"] for side in sides):
        return "open"
    ends = [side["end"] for side in sides]
    return "other" if None in ends else "yes" if set(ends) == {"reactant", "product"} else "no"


# --- are two structures the same? --------------------------------------------------------------------

def distances(symbols, x):
    """All distances in the molecule, sorted within each pair of elements.

    Two structures with the same list are the same pass. Equivalent atoms that have changed places do not matter, and
    neither does a mirror image, which has the same energy.
    """
    p, kinds = np.reshape(np.asarray(x, float), (-1, 3)), {}
    for i, j in combinations(range(len(p)), 2):
        kinds.setdefault(tuple(sorted((symbols[i], symbols[j]))), []).append(float(np.linalg.norm(p[i] - p[j])))
    return np.concatenate([np.sort(kinds[k]) for k in sorted(kinds)])


def apart(symbols, x, y):
    """How different two structures are, in A, from those lists."""
    return float(np.sqrt(((distances(symbols, x) - distances(symbols, y)) ** 2).mean()))


def moved(a, b):
    """RMSD in A between two structures of the same molecule after the best fit, every atom to itself."""
    a, b = (np.asarray(q, float).reshape(-1, 3) for q in (a, b))
    a, b = a - a.mean(0), b - b.mean(0)
    u, _, vt = np.linalg.svd(a.T @ b)
    turn = u @ np.diag([1, 1, np.sign(np.linalg.det(u @ vt))]) @ vt
    return float(np.sqrt(((a @ turn - b) ** 2).sum(1).mean()))


def lengths(rx, x):
    """The bonds that change, in A."""
    return stretch(np.asarray(x, float).reshape(-1), rx.changing)[0].tolist()
