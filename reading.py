"""讀有答案的資料：一張表格和 Gaussian 的輸出檔，再把檔案裡的原子和反應式的編號對起來。

只讀，不會改到原來的檔案。檔名和資料夾怎麼排都可以，因為過渡態和反應物的檔案是照能量找的：最後的 SCF 能量要和表格
寫的一樣，原子的種類和數目也要一樣。名稱裡有 backup 的資料夾，別的地方找不到才會用。
"""
import csv
import os
import re
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np

SYMBOL = {1: "H", 5: "B", 6: "C", 7: "N", 8: "O", 9: "F", 14: "Si", 15: "P", 16: "S", 17: "Cl", 35: "Br", 53: "I"}
RADIUS = {"H": 0.31, "B": 0.84, "C": 0.76, "N": 0.71, "O": 0.66, "F": 0.57, "Si": 1.11, "P": 1.07, "S": 1.05,
          "Cl": 1.02, "Br": 1.20, "I": 1.39}    # A; the same as in tsfind.reactions
BONDED = 1.25                                   # times the summed radii; closer than that counts as a bond
SAME_ENERGY = 2e-5                              # Ha; the table and the file mean the same calculation
MOST_ODD = 2                                    # pairs of atoms that may look different from the SMILES in the file
COLUMNS = {"rxn_name": "name", "full_mapped_reaction": "smiles", "e_reactant_scf": "reactant", "e_ts_scf": "ts",
           "ea_f_scf": "barrier"}               # in the table, without the unit; only these are used


# --- the table -----------------------------------------------------------------------------------

def files(folder, *suffixes):
    """The files with these endings, those that are no backup first, then those closest to the top."""
    found = [Path(at) / name for at, _, names in os.walk(folder) for name in names if name.lower().endswith(suffixes)]

    def rank(path):
        inside = str(path.relative_to(folder)).lower()
        return "backup" in inside, len(path.parts), inside

    return sorted(found, key=rank)


def table(folder):
    """The rows of the summary table as dicts with the names in COLUMNS. Raises ValueError if there is none."""
    for path in files(folder, ".csv", ".tsv", ".txt"):
        with open(path, encoding="utf-8-sig", errors="replace", newline="") as f:
            first = f.readline()
            words = re.split(r"[\t,;]", first.strip().replace('"', ""))
            heads = [re.sub(r"\(.*", "", word).strip().lower() for word in words]
            if not set(COLUMNS) <= set(heads):
                continue
            mark = max("\t,;", key=first.count)
            rows = [dict(zip(heads, row)) for row in csv.reader(f, delimiter=mark) if any(cell.strip() for cell in row)]
        out = []
        for row in rows:
            q = {new: row.get(old, "").strip() for old, new in COLUMNS.items()}
            for key in ("reactant", "ts", "barrier"):
                try:
                    q[key] = float(q[key])
                except ValueError:
                    q[key] = None
            out.append(q)
        return out
    raise ValueError("找不到表格。要有一個 .csv 或 .tsv，第一列有這些欄位：" + "、".join(COLUMNS))


# --- one output file of Gaussian ------------------------------------------------------------------

def read_log(path):
    """What the last step of this file says: dict(symbols, x, scf, frequencies, mode, ...), or None if it is not one.

    Gaussian gives the vibrations in the frame of the last "Standard orientation", or of the last "Input orientation"
    where symmetry is switched off, so the geometry is read from there.
    """
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    energy = re.match(r"SCF Done:\s+E\((\S+?)\)\s*=\s*(-?\d+\.\d+)", text[max(text.rfind("SCF Done:"), 0):][:200])
    at = text.rfind("Standard orientation:")
    if at < 0:
        at = max(text.rfind("Input orientation:"), text.rfind("Z-Matrix orientation:"))
    if not energy or at < 0:
        return None
    symbols, x = [], []
    for line in text[at:at + 80 * 1000].split("\n")[5:]:
        words = line.split()
        if len(words) != 6:
            break
        symbols.append(SYMBOL.get(int(words[1]), words[1]))
        x.append([float(v) for v in words[3:]])
    route = re.search(r"\n -{3,}\n (#.*?)\n -{3,}\n", text, re.S)
    q = dict(symbols=symbols, x=x, scf=float(energy[2]), functional=energy[1], frequencies=[], mode=None,
             route=re.sub(r"\n ", "", route[1]).lower() if route else "",
             finished="Normal termination" in text[-400:])
    at = text.rfind("and normal coordinates:")
    if at >= 0:
        lines = text[at:].split("\n")
        q["frequencies"] = [float(v) for line in lines if line.startswith(" Frequencies -- ")
                            for v in line.split("--")[1].split()]
        top = next((i for i, line in enumerate(lines) if line.split()[:2] == ["Atom", "AN"]), None)
        rows = [line.split() for line in lines[top + 1:top + 1 + len(symbols)]] if top else []
        if len(rows) == len(symbols) and all(len(row) >= 5 for row in rows):
            q["mode"] = [[float(v) for v in row[2:5]] for row in rows]
    return q


# --- which atom of the file is which number of the SMILES -------------------------------------------

def bonded(symbols, x, factor=BONDED):
    """Every pair of atoms (numbers from 1) that is close enough for a bond."""
    p, r = np.reshape(np.asarray(x, float), (-1, 3)), np.array([RADIUS[s] for s in symbols])
    d = np.linalg.norm(p[:, None] - p[None], axis=-1)
    close = np.triu(d < factor * (r[:, None] + r[None]), 1)
    return {frozenset((int(i) + 1, int(j) + 1)) for i, j in zip(*np.nonzero(close))}


def odd_pairs(rx, x):
    """The pairs that are bonded where the SMILES says no, or the other way round, apart from those that change."""
    return (bonded(rx["symbols"], x) ^ set(map(frozenset, rx["bonds"]["reactant"]))) - set(map(frozenset, rx["changing"]))


def by_graph(rx, symbols, x):
    """The order of the atoms from the bonds alone: heavy atoms and moving hydrogens first, then the other hydrogens.

    Of all ways that fit, the one with the fewest odd pairs, and of those the one where the bonds that change are the
    shortest.
    """
    from rdkit import Chem

    def molecule(names, pairs):
        m = Chem.RWMol()
        for s in names:
            atom = Chem.Atom(s)
            atom.SetNoImplicit(True)
            m.AddAtom(atom)
        for i, j in pairs:
            m.AddBond(i, j, Chem.BondType.SINGLE)
        m.UpdatePropertyCache(strict=False)
        Chem.FastFindRings(m)
        return m

    p, moving = np.reshape(np.asarray(x, float), (-1, 3)), {i for pair in rx["changing"] for i in pair}
    changing = set(map(frozenset, rx["changing"]))
    kept = [i for i, s in enumerate(rx["symbols"], 1) if s != "H" or i in moving]
    stay = [tuple(sorted(pair)) for pair in set(map(frozenset, rx["bonds"]["reactant"])) - changing]
    want = molecule([rx["symbols"][i - 1] for i in kept],
                    [(kept.index(i), kept.index(j)) for i, j in stay if i in kept and j in kept])
    have = molecule(symbols, [tuple(i - 1 for i in pair) for pair in bonded(symbols, x)])
    parent = {i: j for pair in stay for i, j in (pair, pair[::-1]) if i not in kept}
    best = None
    for match in have.GetSubstructMatches(want, uniquify=False, maxMatches=200000):
        order, free = dict(zip(kept, match)), [i for i, s in enumerate(symbols) if s == "H" and i not in match]
        for i, j in parent.items():             # each remaining hydrogen goes to the nearest one of its own atom
            if not free:
                break
            order[i] = min(free, key=lambda k: np.linalg.norm(p[k] - p[order[j]]))
            free.remove(order[i])
        if len(order) == len(symbols):
            order = [order[i] for i in range(1, len(symbols) + 1)]
            length = sum(np.linalg.norm(p[order[i - 1]] - p[order[j - 1]]) for i, j in rx["changing"])
            best = min(best or (np.inf,), (len(odd_pairs(rx, p[order])), float(length), order))
    return best[2] if best else None


def order_of(rx, symbols, x):
    """(order, how, odd pairs): atom order[k] of the file is number k + 1 of the SMILES. order is None if nothing fits."""
    if Counter(symbols) != Counter(rx["symbols"]):
        return None, "原子的種類或數目和反應式不同", []
    p, found = np.reshape(np.asarray(x, float), (-1, 3)), []
    ways = [("照編號", lambda: list(range(len(symbols)))), ("照反應式的順序", lambda: list(np.argsort(rx["written"][0]))),
            ("照反應式的順序", lambda: list(np.argsort(rx["written"][1]))), ("照鍵結比對", lambda: by_graph(rx, symbols, x))]
    for how, way in ways:
        order = way()
        if order is None or [symbols[i] for i in order] != list(rx["symbols"]):
            continue
        odd = odd_pairs(rx, p[order])
        found.append((len(odd), how, [int(i) for i in order], odd))
        if not odd:
            break
    if not found or min(found, key=lambda f: f[0])[0] > MOST_ODD:
        return None, "原子的順序對不起來", []
    _, how, order, odd = min(found, key=lambda f: f[0])
    return order, how, ["-".join(f"{rx['symbols'][i - 1]}{i}" for i in sorted(pair)) for pair in odd]


# --- everything together ---------------------------------------------------------------------------

def reaction(name, smiles):
    """What the mapped SMILES says, from tsfinder's own reader, as plain lists. Numbers start at 1."""
    from tsfind.reactions import _bond_map, reaction_from_smiles

    smiles = "".join(smiles.split())
    rx, sides = reaction_from_smiles(name, smiles), smiles.split(">>")
    bonds = {end: sorted(sorted(pair) for pair in _bond_map(side)[0]) for end, side in zip(("reactant", "product"), sides)}
    # The number behind the last colon of every atom in brackets, in the order they are written.
    written = [[int(n) for n in re.findall(r"\[[^\]]*:(\d+)\]", side)] for side in sides]
    return dict(name=name, smiles=smiles, symbols=list(rx.symbols), bonds=bonds, written=written,
                breaking=[list(pair) for pair in rx.breaking], forming=[list(pair) for pair in rx.forming],
                changing=[list(pair) for pair in rx.changing],
                molecules=[sorted(int(n) for n in re.findall(r"\[[^\]]*:(\d+)\]", part)) for part in sides[0].split(".")])


def nearest_name(name, logs):
    """The files whose name has the reaction's name in it first; for the case that two have the same energy."""
    return sorted(logs, key=lambda q: name.lower() not in q["file"].lower())


def case(row, logs):
    """One reaction of the table with its files. "problem" says what is missing, if anything is."""
    q = dict(name=row["name"], barrier=row["barrier"], problem=None)
    try:
        rx = q["rx"] = reaction(row["name"], row["smiles"])
    except Exception as exc:
        return dict(q, problem=f"反應式讀不出來：{exc}"[:120])
    if None in (row["ts"], row["reactant"], row["barrier"]):
        return dict(q, problem="表格裡少了能量")
    atoms = Counter(rx["symbols"])
    same = [g for g in logs if Counter(g["symbols"]) == atoms]
    ts = [g for g in nearest_name(row["name"], same) if abs(g["scf"] - row["ts"]) < SAME_ENERGY]
    ts = [g for g in ts if g["mode"]] or ts
    if not ts:
        return dict(q, problem=f"找不到能量和表格一樣的過渡態檔案（原子數一樣的有 {len(same)} 個）")
    g = ts[0]
    order, how, odd = order_of(rx, g["symbols"], g["x"])
    if order is None:
        return dict(q, problem=f"過渡態的檔案：{how}")
    if not g["mode"]:
        return dict(q, problem="過渡態的檔案裡沒有頻率")
    q["ts"] = dict(x=[g["x"][i] for i in order], mode=[g["mode"][i] for i in order], cm=g["frequencies"][0],
                   n_imaginary=sum(v < 0 for v in g["frequencies"]), scf=g["scf"], functional=g["functional"],
                   route=g["route"], file=g["file"], finished=g["finished"], order=how, odd=odd)
    parts = []
    for molecule in rx["molecules"]:
        kinds = Counter(rx["symbols"][i - 1] for i in molecule)
        parts.append([g for g in logs if Counter(g["symbols"]) == kinds])
    fits = [group for group in product(*parts) if abs(sum(g["scf"] for g in group) - row["reactant"]) < SAME_ENERGY]
    q["reactants"] = [{key: g[key] for key in ("symbols", "x", "scf", "file")} for g in fits[0]] if fits else []
    return q


def cases(folder, note=print):
    """Every reaction of the table in this folder."""
    folder = Path(folder).expanduser().resolve()
    if not folder.is_dir():
        raise ValueError("沒有這個資料夾，請檢查 --data")
    rows, logs, seen = table(folder), [], 0
    for path in files(folder, ".log", ".out"):
        seen += 1
        try:
            g = read_log(path)
        except (OSError, ValueError, IndexError) as exc:
            note(f"  讀不懂 {path.name}，先跳過（{type(exc).__name__}）")
            continue
        if g and all(s in RADIUS for s in g["symbols"]):
            logs.append(dict(g, file=path.name))
    note(f"表格有 {len(rows)} 個反應；.log 和 .out 有 {seen} 個，其中 {len(logs)} 個是 Gaussian 算完的結構")
    return [case(row, logs) for row in rows]
