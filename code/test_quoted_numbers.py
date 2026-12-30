"""The numbers quoted in the notes must agree with results/*.json.   Run after the scripts."""
import json
from pathlib import Path
R = lambda n: json.loads((Path(__file__).parent.parent / "results" / f"{n}.json").read_text())
r = round

def test_numbers():
    a, b, c, d = R("statevector"), R("noise"), R("evolution"), R("clifford")
    assert a["paths"][-1] == 262144 and a["gap"] < 1e-12 and 1.7 < a["growth"] < 2.5
    assert (r(b["exact"], 3), r(b["mean"], 3), r(b["error"], 3)) == (-.373, -.367, .008) and abs(b["z"]) < 3
    assert (r(c["slope1"], 2), r(c["slope2"], 2), r(c["err1"]["64"], 3), r(c["err2"]["64"], 4)) == (-.98, -2.0, .074, .0046) and c["lanczos"]["40"] < 5e-12
    assert d["ghz_n"] == 1000 and d["words_max"] < 2**28
    m, n, f = R("mps"), R("network"), R("fermions")
    assert (r(m["predicted"][3], 3), r(m["true"][3], 3)) == (.910, .909)
    assert (n["time_width"], r(n["time_work"], 1), n["width"], r(n["work"], 1), n["w100"], n["gates100"]) == (16, 23.4, 8, 13.2, 10, 180) and f"{n['p100']:.1e}" == "2.2e-33"
    assert n["trade"][0][1] - n["trade"][2][1] == 2 and 1.7 < 2 ** (n["trade"][2][2] - n["trade"][0][2]) < 2.2 and n["slice_gap"] < 1e-12
    assert [r(f["speeds"][k], 2) for k in ("0.3", "0.1", "0.03", "0.01")] == [1.93, 1.96, 1.98, 2.0] and f["outside"] < 1e-10
    p, o, x = R("pauli"), R("one_circuit"), R("complexity")
    assert [float(f"{p['errors'][k]:.2g}") for k in ("0.01", "0.001", "0.0001")] == [.15, .046, .0034] and p["words"]["0.0001"] // 10**5 == 13
    i = p["weights"].index(7); assert [r(100 * p["noise"][k][i]) for k in ("0.0", "0.1", "0.2")] == [57, 8, 1]
    assert r(o["reference"], 5) == .21880 and f"{o['mps']['4']:.0e}" == "4e-03" and f"{o['mps']['8']:.0e}" == "2e-07" and f"{o['pauli']['0.01']:.0e}" == "3e-02" and f"{o['pauli']['1e-05']:.0e}" == "2e-05"
    assert all(v is None or v[0] < 1e-13 for case in o["table"].values() for v in case.values())
    assert all(q[2] == q[3] for q in x["rows"]) and x["rows"][-1][:3] == [12, 24, 2032] and all(abs(x["rate"][k] - 2) < .1 for k in ("state", "mps", "network")) and x["deep"][5]["pauli"] == 4**9 - 1

def test_examples_worked_by_hand():
    h = R("by_hand"); assert len(h["checks"]) >= 45 and all(h["checks"].values())
    e, t = h["exact"], h["trotter"]; assert (r(e, 3), [r(t[k], 3) for k in "1248"]) == (.144, [.257, .204, .175, .159])
    assert [r(abs(t[k] - e), 3) for k in "1248"] == [.114, .060, .031, .016] and r(h["entropy"], 2) == .94

def test_quantum_advantage():
    import numpy as np
    a = R("advantage"); device, mps = np.array(a["device"]), np.array(a["mps"]); n = a["circuits"]; se = lambda x: x.std(ddof=1) / n**.5
    assert a["right"] and a["gates"] == 63 and n == 24 and (r(a["quantum"][-1]), r(a["classical"][-1], -1)) == (15, 180)
    d, c4, c8, f4 = device[:, a["errors"].index(.02)], mps[:, 1, 0], mps[:, 2, 0], mps[:, 1, 1]; assert a["chis"][:3] == [2, 4, 8]
    assert [(r(x.mean(), 2), r(se(x), 2)) for x in (d, c4, c8)] == [(.34, .01), (.38, .03), (.64, .02)] and r(f4.mean(), 2) == .16
    assert (c4 > d).sum() == 14 == a["wins"][1] and (c8 > d).sum() == 24 == a["wins"][2]
