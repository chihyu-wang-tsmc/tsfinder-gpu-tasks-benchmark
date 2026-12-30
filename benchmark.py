"""拿一批有答案的反應來考 tsfinder：先檢查答案可不可信，再挑一個從頭找，看找不找得到同一個過渡態、能障差多少。

在 tsfinder 資料夾裡執行，KIT 是這個檔案所在的資料夾：

    python KIT/benchmark.py check --data 資料夾     讀表格和 Gaussian 的輸出檔，核對能不能用。不用顯示卡，幾分鐘
    python KIT/benchmark.py model                 用 eSEN 檢查每個已知的過渡態，再從頭找一個反應。要顯示卡
    python KIT/benchmark.py dft                   用 DFT 比找到的和已知的。要顯示卡，和 model 用不同的 Python 環境
    python KIT/benchmark.py show                  把全部結果印在一個畫面，隨時可以看

三個步驟要照順序。中斷了就再執行同一行，算完的不會重算。結果存在這個檔案旁邊的 out/，裡面有你們的資料，請不要上傳。
"""
import argparse
import hashlib
import json
import logging
import os
import re
import sys
import time
import traceback
import unicodedata
import warnings
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")    # the model files are on this machine; do not look for them on the net
warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)                # fairchem says something harmless each time it loads UMA

import numpy as np

try:
    import tsfind  # noqa: F401
except ImportError:
    sys.path.insert(0, os.getcwd())

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from saddle import EV, KCAL, SAME_PASS, Reaction, apart  # noqa: E402

MODELS = {"esen": "eSEN", "uma": "UMA"}
RIGHT = {"yes": "接對", "no": "兩側相同", "other": "停在別處", "open": "沒停穩", "mixed": "看不清楚"}
SAME_KCAL = {"esen": 0.05, "uma": 0.05, "files": 0.10, "project": 0.10}     # further from our numbers: something differs
SAME_TABLE = 0.30                               # kcal/mol between Gaussian's barrier and PySCF's in the same setting


# --- what is on the disk ----------------------------------------------------------------------------

def save(path, q):
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")  # never leave a half-written file behind
    part.write_text(json.dumps(q, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(part, path)


def read(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def folder_of(case):
    """A name for the results of this reaction that changes when its SMILES or its file does."""
    text = case["rx"]["smiles"] + f"{case['ts']['scf']:.8f}"
    return re.sub(r"[^\w.-]", "_", case["name"]) + "_" + hashlib.sha1(text.encode()).hexdigest()[:8]


class Results:
    """What has been computed for one reaction so far."""

    def __init__(self, out, case):
        self.case, self.at = case, None if case["problem"] else folder_of(case)
        paths = {key: out / key / f"{self.at}.json" for key in MODELS}
        paths.update({key: out / key / str(self.at) / "result.json" for key in ("search", "dft")})
        self.paths = paths

    def __getitem__(self, key):
        return read(self.paths[key]) if self.at else {}


def clean(exc):
    """The error in one line, without the paths of this machine: it is shown on the screen that is passed on."""
    return re.sub(r"[^\s'\"]*[/\\][^\s'\"]*", "…", " ".join(f"{type(exc).__name__}: {exc}".split()))[:200]


def load(out):
    q = read(out / "cases.json")
    if not q:
        raise SystemExit("還沒讀過資料。請先執行 check --data 資料夾")
    return q["cases"]


def smallest(cases):
    """The reaction for the trial: the one with the fewest atoms."""
    return min((c for c in cases if not c["problem"]), key=lambda c: len(c["rx"]["symbols"]), default=None)


def pick(cases, name):
    """The reaction called `name`, or the smallest one. None if not a single one can be used."""
    if name is None:
        return smallest(cases)
    found = [c for c in cases if c["name"].lower() == name.lower()]
    if not found:
        raise SystemExit(f"表格裡沒有 {name}。有的是：" + "、".join(c["name"] for c in cases))
    if found[0]["problem"]:
        raise SystemExit(f"{name} 不能用：{found[0]['problem']}")
    return found[0]


# --- printing -----------------------------------------------------------------------------------

def width(text):
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)


def row(*cells):
    """(text, width) pairs, a Chinese character being two wide; a negative width aligns to the right."""
    out = []
    for text, wide in cells:
        gap = " " * (abs(wide) - width(text))
        out.append(text + gap if wide > 0 else gap + text)
    print("  ".join(out).rstrip())


def number(v, digits=2):
    return "" if v is None else f"{round(v, digits) + 0.0:.{digits}f}"         # + 0.0 turns -0.0 into 0.0


def ends(sides):
    """Both ends in a few words, the reactant first."""
    def word(side):
        if not side["settled"]:
            return "沒停"
        if not side["end"]:
            return "別處"
        return {"reactant": "反應物", "product": "產物"}[side["end"]] + {"same": "", "swapped": "(換位)", "leaning": "(相連)"}[side["how"]]

    order = {"reactant": 0, "product": 2}
    return "、".join(word(side) for side in sorted(sides, key=lambda s: order.get(s["end"], 1)))


def leads(p):
    """The same for a relaxed structure, or why nothing was followed from there."""
    return ends(p["sides"]) if p.get("sides") else "沒停穩" if not p["settled"] else "還沒查" if p["n_negative"] else "不是山口"


# --- is this the same method as ours? ---------------------------------------------------------------

def same_method(which, compute, out):
    """Compare the barrier of a small made-up reaction with ours. True if it agrees; remembered for the screen."""
    known, path = read(HERE / "known.json"), out / "known.json"
    done = read(path)
    if which not in done:
        zero = sum(compute(part["symbols"], np.ravel(part["x"])) for part in known["reactants"])
        done[which] = (compute(known["ts"]["symbols"], np.ravel(known["ts"]["x"])) - zero) * KCAL
        save(path, done)
    off = abs(done[which] - known["barrier"][which])
    print(f"核對環境：小例子的能障是 {done[which]:.2f}，我們算的是 {known['barrier'][which]:.2f} kcal/mol，"
          f"{'相符' if off <= SAME_KCAL[which] else '不符'}", flush=True)
    return off <= SAME_KCAL[which]


def fingerprint(path):
    """The same for a file with Windows line ends."""
    return hashlib.sha1(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:12] if path.exists() else None


def other_code():
    """The files of this tsfinder, among those used here, that differ from the ones this was tested with."""
    import tsfind

    root, ours = Path(tsfind.__file__).resolve().parents[1], read(HERE / "known.json")["code"]
    return [Path(name).name for name, value in ours.items() if fingerprint(root / name) != value]


# --- the steps ------------------------------------------------------------------------------------

def step_check(a):
    try:
        import rdkit  # noqa: F401
    except ImportError:
        print("這個 Python 沒有 rdkit。請用 README 步驟 2 的那一行，裡面有 --with rdkit")
        return 1
    import reading

    if not a.data:
        raise SystemExit("請加上 --data 和資料夾的位置")
    try:
        cases = reading.cases(a.data)
    except ValueError as exc:
        print(exc)
        return 1
    save(a.out / "cases.json", dict(cases=cases))
    other = other_code()
    save(a.out / "versions.json", dict(read(a.out / "versions.json"), other_code=other))
    if other:
        print(f"這個 tsfinder 有 {len(other)} 個檔案和我們測試時用的不同：{'、'.join(other)}。先照常往下，把這一行一起拍給我們")
    form = (12, -4, -9, 6, 14, 14, 1)
    row(*zip(("反應", "原子", "虛頻", "個數", "原子的順序", "反應物的檔案", "備註"), form))
    for c in cases:
        if c["problem"]:
            row(*zip((c["name"], "", "", "", "", "", c["problem"]), form))
            continue
        ts, notes = c["ts"], []
        if ts["odd"]:
            notes.append("和反應式不同的鍵：" + "、".join(ts["odd"]))
        if not ts["finished"]:
            notes.append("檔案沒有正常結束")
        if not c["reactants"]:
            notes.append("找不到能量加起來和表格一樣的反應物，沒辦法比能障")
        row(*zip((c["name"], str(len(c["rx"]["symbols"])), f"{ts['cm']:.1f}", str(ts["n_imaginary"]), ts["order"],
                  f"{len(c['reactants'])} 個分子" if c["reactants"] else "沒有", "；".join(notes)), form))
    good, small = [c for c in cases if not c["problem"]], smallest(cases)
    print(f"{len(cases)} 個反應裡有 {len(good)} 個可以用" + (f"。從頭找的那一個選 {small['name']}，原子最少" if small else ""))
    return 0 if len(good) == len(cases) else 1


def logger(path):
    """A note() that writes to a file, with the time since the start."""
    path.parent.mkdir(parents=True, exist_ok=True)
    began, file = time.time(), open(path, "a", encoding="utf-8")
    return lambda text: print(f"{time.time() - began:7.0f} 秒 {text}", file=file, flush=True)


def attempt(what, path, compute):
    """Compute one result and save it. An error in it does not stop the ones after it."""
    try:
        q = compute()
    except Exception as exc:
        traceback.print_exc()                   # on the screen only: it shows the paths of this machine
        q = dict(finished=False, error=clean(exc))
        print(f"{what} 中途出錯，先跳過：{q['error']}", flush=True)
    save(path, q)
    return q


def step_model(a):
    import torch

    import on_model

    cases = load(a.out)
    failed, trial = 0, pick(cases, a.trial)
    if a.device.startswith("cuda") and not torch.cuda.is_available():
        print("這個 Python 看不到顯示卡。沒有顯示卡也能算，請加 --device cpu，會慢很多")
        return 1
    from importlib.metadata import version

    save(a.out / "versions.json", dict(read(a.out / "versions.json"), fairchem=version("fairchem-core"), torch=torch.__version__,
                                       gpu=torch.cuda.get_device_name(0) if a.device.startswith("cuda") else "CPU"))
    for key in MODELS:
        try:
            if not same_method(key, lambda symbols, x: on_model.Model(key, symbols, a.device).energy(x), a.out):
                print("模型檔或 fairchem-core 的版本和我們的不同。請先停下來，把這個畫面告訴我們")
                return 1
        except Exception as exc:
            traceback.print_exc()
            print(f"\n{MODELS[key]} 沒有載入成功：{clean(exc)}\n請看 README 的「模型檔」")
            return 1
    for i, case in enumerate(cases, 1):
        if case["problem"]:
            continue
        results = Results(a.out, case)
        for key in MODELS:                      # UMA only looks at those that eSEN does not find in order
            if key == "uma" and results["esen"].get("verdict") == "yes":
                break
            q = results[key]
            if not q.get("finished"):
                note = logger(results.paths[key].with_suffix(".log"))
                q = attempt(f"{case['name']} {MODELS[key]}", results.paths[key],
                            lambda: on_model.check_pass(case, key, a.device, note))
            if not q.get("finished"):
                failed += 1
                break
            print(f"[{i}/{len(cases)}] {case['name']}  {MODELS[key]}  {RIGHT[q['verdict']]}：{ends(q['given'])}；{q['seconds']} 秒", flush=True)
    if trial and not a.no_search:
        results = Results(a.out, trial)
        q, samples = results["search"], a.samples and fingerprint(a.samples)
        if not q.get("finished") or samples and q.get("samples") != samples:
            folder = results.paths["search"].parent
            print(f"從頭找 {trial['name']}，只看反應式。細節寫在 out/ 的 log.txt，要一段時間", flush=True)
            q = attempt(f"從頭找 {trial['name']}", results.paths["search"], lambda: dict(on_model.search(
                trial["rx"], a.device, folder, logger(folder / "log.txt"), samples=a.samples), samples=samples))
        if q.get("finished"):
            good = sum(p["verdict"] == "yes" for p in q["passes"])
            print(f"從頭找 {trial['name']}：{q['tried']} 個猜測，{good} 個不同的山口兩側接對；{q['seconds']} 秒")
        failed += not q.get("finished")
    if not failed and trial and not a.no_search and trial["reactants"]:
        path = a.out / "search" / Results(a.out, trial).at / "apart.json"
        if not read(path):                      # both barriers start from the reactants of the files, relaxed on eSEN
            save(path, dict(e=on_model.separated(trial, "esen", a.device, note=lambda text: None)))
    print(f"有 {failed} 個中途出錯。請再執行同一行，只會重算那幾個；還是一樣就把畫面告訴我們" if failed else
          "模型的部分算完了。接著執行 dft（README 步驟 4）")
    return 1 if failed else 0


def step_dft(a):
    import on_dft
    import on_model
    from tsfind.surfaces import REFERENCE_LEVEL

    cases = load(a.out)
    case = pick(cases, a.trial)
    if case is None:
        print("沒有可以用的反應。請看步驟 2 印的備註")
        return 1
    results = Results(a.out, case)
    if results["dft"].get("finished"):
        print(f"{case['name']} 的 DFT 已經算完了。請執行 show")
        return 0
    if not results["search"].get("finished") and not a.no_search:
        print(f"{case['name']} 還沒從頭找過，請先做完步驟 3。只想用 DFT 檢查已知的過渡態，就加 --no-search")
        return 1
    found = [] if a.no_search else on_model.for_dft(results["search"])
    folder = results.paths["dft"].parent
    write = logger(folder / "log.txt")

    def note(text):
        write(text)
        print(f"{time.strftime('%H:%M:%S')} {text}", flush=True)

    print(f"{case['name']}，{len(case['rx']['symbols'])} 個原子：已知的過渡態，和從頭找到的 {len(found)} 個", flush=True)
    levels = dict(project=REFERENCE_LEVEL, files=dict(functional="HYB_GGA_XC_WB97X_D", basis="6-311+g(d,p)", disp=None, df=True))
    for which, level in levels.items():
        try:
            good = same_method(which, lambda symbols, x: on_dft.Surface(symbols, level, a.out / "dft" / "known", note).energy(x), a.out)
        except Exception as exc:
            traceback.print_exc()
            if which == "files":                # everything else can be compared without it
                print(f"檔案的設定（wB97XD）在這個環境算不出來：{clean(exc)}\n先用專案的設定往下算", flush=True)
                continue
            print(f"DFT 沒有跑起來：{clean(exc)}\n請確認用的是 README 步驟 4 的那一行")
            return 1
        if not good and which == "project":
            print("和我們的 DFT 不同。請先停下來，把這個畫面告訴我們")
            return 1
    q = attempt(f"{case['name']} 的 DFT", results.paths["dft"],
                lambda: on_dft.compare(case, found, folder, note, lambda q: save(results.paths["dft"], q)))
    if not q.get("finished"):
        print("請再執行同一行，會接著算；還是一樣就把畫面告訴我們")
        return 1
    print("DFT 算完了。請執行 show，把畫面拍給我們")
    return 0


# --- one screen --------------------------------------------------------------------------------------

def show_known(cases, results):
    """Where each known transition state leads. Returns the names of those in doubt, and how many were looked at."""
    form, doubt, seen = (10, -4, -8, -7, -6, 27, 9, -8, -7, -6), [], 0
    print("\n一、已知的過渡態接到哪裡。能障是 kcal/mol，從分開的反應物算起，兩邊用同樣的結構")
    row(*zip(("反應", "原子", "檔案虛頻", "模型", "移動 Å", "往兩側滑下去", "結論", "檔案能障", "模型", "差"), form))
    for case, r in zip(cases, results):
        if case["problem"]:
            row((case["name"], 10), (f"不能用：{case['problem']}", 1))
            continue
        for key, name in MODELS.items():
            q, first = r[key], key == "esen"
            if not q.get("finished"):
                if first:
                    row((case["name"], 10), (f"中途出錯：{q['error']}" if q else "還沒算", 1))
                break
            own, seen = q["own"], seen + first
            clear = q["given"] if q["verdict"] == "yes" or not own["sides"] else own["sides"]
            row(*zip((case["name"] if first else f"  {name}", str(len(case["rx"]["symbols"])) if first else "",
                      f"{case['ts']['cm']:.0f}" if first else "", f"{own['cm'][0]:.0f}" if own["settled"] else "沒停",
                      number(own["moved"]), ends(q["given"]), RIGHT[q["verdict"]], number(case["barrier"]) if first else "",
                      number(q["barrier"]), number(q["barrier"] and q["barrier"] - case["barrier"], 1)), form))
            if q["verdict"] != "yes":
                text = [f"{ends([s])} 和{ {'reactant': '反應物', 'product': '產物'}[s['near']]}比，" + "，".join(
                    word + " ".join(s[k]) for word, k in (("少 ", "less"), ("多 ", "more")) if s[k])
                    for s in clear if s["settled"] and s["how"] in ("other", "leaning")]
                if own["sides"] and q["verdict"] == "mixed":
                    text.insert(0, f"從模型自己的山口：{ends(own['sides'])}")
                if text:
                    print("            " + "；".join(text)[:100])
        if r["esen"].get("finished") and r["esen"]["verdict"] != "yes":
            doubt.append(case["name"] + ("（UMA 說接對）" if r["uma"].get("verdict") == "yes" else ""))
    return doubt, seen


def show_search(case, r, out):
    """What the search from scratch found next to the known answer. Returns the line for the conclusion."""
    q, zero = r["search"], read(out / "search" / str(r.at) / "apart.json").get("e")
    if not q.get("finished"):
        print(f"\n二、從頭找 {case['name']}：" + (f"中途出錯：{q['error']}" if q else "還沒算"))
        return None
    rx, known, drive = Reaction(case["rx"]), r["esen"].get("own"), q["drive"]
    skipped = [f"{q[key]} 個{why}" for key, why in (("soft", "一根鍵都沒動"), ("high", "能量高太多")) if q.get(key)]
    print(f"\n二、從頭找 {case['name']}（{len(rx.symbols)} 個原子，eSEN）：{q['tried']} 個猜測，tsfinder 篩選後剩 {q['kept']} 個"
          + (f"（{'、'.join(skipped)}，不算）" if skipped else "")
          + f"，放鬆到底有 {len(q['passes'])} 個不同的結構，{sum(p['verdict'] == 'yes' for p in q['passes'])} 個兩側接對")
    print(f"推進法（tsfind drive）爬到 {drive['kcal']:.0f} kcal/mol，{'通過' if drive['ok'] else '沒通過'}它自己的檢查")
    form = (10, -8, -8, -6, 27, *(-max(len(label), 5) for label in rx.labels))
    row(*zip(("", "能障", "差 Å", "虛頻", "往兩側滑下去", *rx.labels), form))
    lines = ([("已知的", known, None)] if known else []) + [
        (f"找到 {i}", p, known and apart(rx.symbols, known["x"], p["x"])) for i, p in enumerate(q["passes"][:5], 1)]
    for name, p, gap in lines:
        row(*zip((name, number(None if zero is None else (p["e"] - zero) * KCAL), number(gap), f"{p['cm'][0]:.0f}",
                  leads(p), *(f"{d:.3f}" for d in p["lengths"])), form))
    good = [p for p in q["passes"] if p["verdict"] == "yes"]
    if not known:
        return None
    if not good:
        return f"{case['name']} 從頭找沒有找到兩側接對的過渡態"
    same = [apart(rx.symbols, known["x"], p["x"]) < SAME_PASS for p in good]
    lower = (good[0]["e"] - known["e"]) * KCAL
    return f"{case['name']} 從頭找" + (
        "，最低的就是已知的那一個" if same[0] else f"，有找到已知的，另外還有低 {-lower:.1f} kcal/mol 的" if any(same) and lower < 0 else
        f"，沒找到已知的，但找到低 {-lower:.1f} kcal/mol 的" if lower < 0 else f"，沒找到已知的，最低的高 {lower:.1f} kcal/mol")


def show_dft(case, r):
    q = r["dft"]
    if not q.get("passes"):
        print(f"\n三、{case['name']} 的 DFT：" + (f"中途出錯：{q['error']}" if q.get("error") else "還沒算"))
        return None
    level, f = q["level"], q["files"]
    print(f"\n三、{case['name']} 的 DFT，能障是 kcal/mol，從分開的反應物算起，SCF" + ("" if q["finished"] else "（還沒算完）"))
    if f:
        print(f"用檔案的設定重算檔案的結構：{f['barrier']:.2f}，表格是 {f['table']:.2f}，"
              f"{'相符' if abs(f['barrier'] - f['table']) <= SAME_TABLE else '不符'}")
    elif q["why"]:
        print(f"沒有用檔案的設定比：{q['why']}")
    labels = Reaction(case["rx"]).labels
    form = (10, -10, -10, -8, -8, 6, 27, *(-max(len(label), 5) for label in labels))
    row(*zip(("", "檔案的設定", "專案的設定", "差 Å", "虛頻", "個數", "往兩側滑下去", *labels), form))
    for i, p in enumerate(q["passes"]):
        if "cm" in p:
            row(*zip(("已知的" if not i else f"找到 {i}", number(p.get("barrier_files")), number(p.get("barrier")), number(p.get("apart")),
                      f"{p['cm'][0]:.0f}", str(p["n_negative"]), leads(p),
                      *(f"{d:.3f}" for d in p["lengths"])), form))
    print(f"專案的設定是 {level['functional']}+{level['disp']}/{level['basis']}，過渡態和反應物都用它放鬆過")
    known, found = q["passes"][0], q["passes"][1:]
    if not q["finished"] or not found:
        return None
    which = "barrier_files" if "barrier_files" in known else "barrier"
    best = min(found, key=lambda p: p["e"])
    if known.get(which) is None:
        return None
    gap = best[which] - known[which]
    return (f"DFT 說最低的{'和已知的是同一個' if best['apart'] < SAME_PASS else '和已知的不同'}，"
            f"能障{'差' if abs(gap) < 0.005 else '高' if gap > 0 else '低'} {abs(gap):.2f} kcal/mol（{'檔案' if which == 'barrier_files' else '專案'}的設定）")


def step_show(a):
    cases = load(a.out)
    results, trial, v = [Results(a.out, c) for c in cases], pick(cases, a.trial), read(a.out / "versions.json")
    known, agreed = read(HERE / "known.json")["barrier"], read(a.out / "known.json")
    words = dict(esen="eSEN", uma="UMA", project="DFT 專案的設定", files="DFT 檔案的設定")
    same = ["程式相符" if not v.get("other_code") else "程式不同 " + " ".join(v["other_code"])]
    same += [f"{words[k]}{'相符' if abs(agreed[k] - known[k]) <= SAME_KCAL[k] else '不符'}" for k in words if k in agreed]
    print(f"tsfinder 考題　{time.strftime('%m-%d %H:%M')}　" + "、".join(same)
          + (f"　fairchem-core {v['fairchem']}、{v['gpu']}" if "gpu" in v else ""))
    doubt, seen = show_known(cases, results)
    said = [f"已知的過渡態查了 {seen} 個，{seen - len(doubt)} 個接對" + (f"，有疑問的是 {'、'.join(doubt)}" if doubt else "")] if seen else []
    if trial:
        r = Results(a.out, trial)
        said += [text for text in (show_search(trial, r, a.out), show_dft(trial, r)) if text]
    print("\n結論：" + ("；\n　　　".join(said) if said else "還沒有結果"))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="拿有答案的反應考 tsfinder，說明在檔案開頭")
    ap.add_argument("step", choices=["check", "model", "dft", "show"], help="做哪一步，照這個順序")
    ap.add_argument("--data", type=Path, help="有答案的資料在哪個資料夾，只有 check 要給")
    ap.add_argument("--trial", metavar="反應", help="從頭找和做 DFT 的是哪一個反應，不給就選原子最少的")
    ap.add_argument("--no-search", action="store_true", help="model 和 dft 只看已知的過渡態，不從頭找")
    ap.add_argument("--samples", type=Path, metavar="XYZ", help="RitS 給的猜測，原子照反應式的編號排；沒有就不用給")
    ap.add_argument("--out", type=Path, default=HERE / "out", help="結果放哪裡，預設是這個檔案旁邊的 out/")
    ap.add_argument("--device", default="cuda", help="model 用的裝置，cuda 或 cpu，預設 cuda")
    a = ap.parse_args()
    try:
        return dict(check=step_check, model=step_model, dft=step_dft, show=step_show)[a.step](a)
    except KeyboardInterrupt:
        print("\n停下來了。再執行同一行會接著算")
        return 130


if __name__ == "__main__":
    sys.exit(main())
