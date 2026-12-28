"""用 DFT 比兩件事：從頭找到的過渡態和已知的是不是同一個，能障差多少。

能障都從分開的反應物算起，用 SCF 能量，分三種算：

- 檔案的設定：ωB97X-D，基組照輸出檔寫的。先用檔案裡的結構重算一次，看能不能重現表格的能障；能重現，其他的比較才有意義。
- 專案的設定：tsfind.surfaces.REFERENCE_LEVEL，也就是 tsfind certify 用的。過渡態和反應物都在這個設定下重新放鬆。
- 檔案的設定，配上專案的設定放鬆出來的過渡態：這樣從頭找到的可以直接和表格比。

每次受力和曲率都存在 out/ 裡，中斷了再執行一次會接著算。
"""
import hashlib
import json
import os
import re
import time

import numpy as np

from reading import bonded
from saddle import KCAL, SAME_PASS, Molecule, Reaction, apart, lengths, refine, said, slide, verdict

BOHR = 0.529177210903
# Grimme's D2 parameters (J. Comput. Chem. 2006, 27, 1787): C6 in J nm^6 / mol, radius in A.
C6 = {"H": 0.14, "B": 3.13, "C": 1.75, "N": 1.23, "O": 0.70, "F": 0.75, "Si": 9.23, "P": 7.84, "S": 5.57, "Cl": 5.07,
      "Br": 12.47, "I": 31.50}
R0 = {"H": 1.001, "B": 1.485, "C": 1.452, "N": 1.397, "O": 1.342, "F": 1.287, "Si": 1.716, "P": 1.705, "S": 1.683,
      "Cl": 1.639, "Br": 1.749, "I": 1.892}
C6_UNIT = 1e6 / (4.3597447222071e-18 * 6.02214076e23 * BOHR ** 6)      # J nm^6 / mol -> Ha bohr^6
ARRIVE, SIDE_LIMITS, SIDE_STEPS = 0.006, (0.006, 0.002), 300            # Ha/A, as in tsfind.certify.irc; steps


def dispersion(symbols, x):
    """The part of wB97X-D that PySCF leaves out, in Ha: D2 with the damping 1 / (1 + 6 (R / R0)^-12).

    The same number as "Grimme-D2 Dispersion energy" in a Gaussian output with wB97XD.
    """
    p, (i, j) = np.reshape(np.asarray(x, float), (-1, 3)), np.triu_indices(len(symbols), 1)
    c, radius = np.array([C6[s] for s in symbols]) * C6_UNIT, np.array([R0[s] for s in symbols])
    r = np.linalg.norm(p[i] - p[j], axis=1)
    return -float((np.sqrt(c[i] * c[j]) / (r / BOHR) ** 6 / (1 + 6 * (r / (radius[i] + radius[j])) ** -12)).sum())


def level_of_files(route):
    """The setting of the files as tsfinder's MethodConfig takes it, or a text that says why it cannot be compared."""
    if "scrf" in route:
        return "檔案裡用了溶劑"
    found = re.search(r"wb97xd\s*/\s*(\S+)", route)
    if not found:
        return "檔案用的不是 wB97XD/基組 這種寫法"
    return dict(functional="HYB_GGA_XC_WB97X_D", basis=found[1], disp=None, df=True)


def raw_surface(symbols, level):
    """tsfinder's own DFT surface on the GPU, at any level."""
    from atomistic_foundation.saddle.dft_pes import CachedDFTPES
    from ts_finder.method.backends import get_backend
    from ts_finder.method.config import MethodConfig

    return CachedDFTPES(tuple(symbols), MethodConfig(**level), get_backend("gpu"))


class Surface:
    """DFT for one molecule. Every result goes to disk and is read back when the same structure is asked for again."""

    def __init__(self, symbols, level, folder, note):
        self.symbols, self.level, self.folder, self.note = list(symbols), level, folder, note
        self.salt = (json.dumps(level, sort_keys=True) + " ".join(symbols)).encode()
        self.raw = raw_surface(symbols, level)
        folder.mkdir(parents=True, exist_ok=True)

    def _stored(self, kind, x, compute):
        # Rounded to 1e-9 A, so that a run picked up on another kind of CPU still finds what is stored; + 0.0 drops -0.
        same = (np.round(np.asarray(x, float), 9) + 0.0).tobytes()
        path = self.folder / f"{kind}_{hashlib.sha1(self.salt + same).hexdigest()[:20]}.npz"
        if not path.exists():
            part = path.with_name(path.stem + ".part.npz")      # never leave a half-written file behind
            np.savez(part, x=np.asarray(x, float), **compute())
            os.replace(part, path)
        return np.load(path)

    def energy(self, x):
        """The energy alone, for a setting whose forces are not needed; with the dispersion where PySCF leaves it out."""
        extra = dispersion(self.symbols, x) if self.level["functional"].upper().endswith("WB97X_D") else 0.0
        return float(self._stored("energy", x, lambda: dict(e=float(self.raw.energy(np.ravel(x)))))["e"]) + extra

    def both(self, x):
        """(energy in Ha, gradient in Ha/A)"""
        d = self._stored("gradient", x, lambda: dict(e=float(self.raw.energy(x)), g=np.ravel(self.raw.gradient(x))))
        return float(d["e"]), d["g"]

    def hessian(self, x):
        def compute():
            began = time.time()
            try:
                H = np.asarray(self.raw.hessian(x), float)
            except Exception as exc:            # it refuses when the result breaks a rule that must hold
                self.note(f"    這個環境算不出解析的曲率（{type(exc).__name__}），改用受力的差，會久很多")
                rows, h = [], 0.01
                for i in range(len(x)):
                    step = np.zeros(len(x))
                    step[i] = h
                    rows.append((self.both(x + step)[1] - self.both(x - step)[1]) / (2 * h))
                H = (np.array(rows) + np.array(rows).T) / 2
            self.note(f"    算了一次曲率，{time.time() - began:.0f} 秒")
            return dict(H=H)

        return self._stored("hessian", x, compute)["H"]


def compare(case, found, folder, note, keep):
    """The known transition state and those of the search at the same settings and from the same reactants.

    `found` are the passes that on_model.for_dft() picked, the best one first. `keep(q)` is called after every step.
    """
    from tsfind.surfaces import REFERENCE_LEVEL

    rx, ts, store = Reaction(case["rx"]), case["ts"], folder / "store"
    q = dict(name=case["name"], level=dict(REFERENCE_LEVEL), files=None, why=None, reactants=None, passes=[], finished=False)
    q["passes"] = [dict(who="known")] + [dict(who=f"found{i}") for i in range(1, len(found) + 1)]
    known, theirs, zero = q["passes"][0], level_of_files(ts["route"]), None

    def single(symbols, x):
        return Surface(symbols, theirs, store, note).energy(np.ravel(x))

    if isinstance(theirs, str):
        q["why"] = theirs
    elif not case["reactants"]:
        q["why"], theirs = "找不到反應物的檔案", None
    else:
        note("  先用檔案的設定和檔案裡的結構，重算表格的能障")
        try:
            zero = sum(single(part["symbols"], part["x"]) for part in case["reactants"])
            e = single(rx.symbols, ts["x"])
            q["files"] = dict(barrier=(e - zero) * KCAL, table=case["barrier"], off_Ha=e - ts["scf"])
            note(f"  重算是 {q['files']['barrier']:.2f}，表格是 {case['barrier']:.2f} kcal/mol")
        except Exception as exc:                # the rest does not need it
            q["why"], theirs = f"檔案的設定在這個環境算不出來（{type(exc).__name__}）", None
        keep(q)

    note("  反應物，每個分子單獨，用專案的設定放鬆")
    total = 0.0
    for part in case["reactants"]:
        pes, x = Surface(part["symbols"], REFERENCE_LEVEL, store, note), np.ravel(part["x"])
        total += refine(pes, Molecule(part["symbols"], bonded(part["symbols"], x)), x, note, climbing=False)["e"]
    q["reactants"] = total if case["reactants"] else None
    keep(q)

    pes = Surface(rx.symbols, REFERENCE_LEVEL, store, note)
    starts = [(ts["x"], ts["mode"])] + [(p["x"], p["mode"]) for p in found]
    for p, (x, mode) in zip(q["passes"], starts):
        note(f"  {'已知的' if p is known else '從頭找到的'}過渡態，用專案的設定放鬆")
        p.update(refine(pes, rx, np.ravel(x), note, follow=np.ravel(mode) / np.linalg.norm(mode)))
        p["lengths"], p["from_start"] = lengths(rx, p["x"]), apart(rx.symbols, x, p["x"])
        p["barrier"] = None if q["reactants"] is None else (p["e"] - q["reactants"]) * KCAL
        if p is not known:
            p["apart"] = apart(rx.symbols, known["x"], p["x"])
        if theirs and zero is not None:
            p["barrier_files"] = (single(rx.symbols, p["x"]) - zero) * KCAL
        keep(q)
    for p in q["passes"]:
        if p.get("apart", 1) < SAME_PASS and "sides" in known:
            p["sides"], p["verdict"] = known["sides"], known["verdict"]     # the same pass leads to the same places
        elif p["settled"] and p["n_negative"]:
            note(f"  {'已知的' if p is known else '從頭找到的'}過渡態，往兩側滑下去")
            p["sides"] = slide(pes, rx, p["x"], p["mode"], note, arrive=ARRIVE, limits=SIDE_LIMITS, most=SIDE_STEPS)
            p["verdict"] = verdict(p["sides"])
            note("  " + "；".join(said(side) for side in p["sides"]))
        keep(q)
    q["finished"] = True
    keep(q)
    return q
