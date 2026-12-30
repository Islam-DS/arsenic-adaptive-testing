"""Build src/phone_test/phone_test.html: a single offline page that replays the learning policy on a phone and times it.

    python -X utf8 src/phone_test/build_phone_test.py

The page holds the largest census block and the largest upazila block (open data, CC BY 4.0; positions relative to the block)
with the fitted parameters, and the order of wells chosen by the Python simulator, which the phone must reproduce.
"""
import json, pathlib, sys
import numpy as np
H = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(H.parent / "f1"))
from data import load_wells, load_kit
from data_ext import load_bd2012
from sim2 import Campaign, KitModel, Field
from sim4 import run4
from experiment import build_models
from gp_variants import IncGP


class Order(IncGP):
    def update(self, camp, tested):
        self.seq = getattr(self, "seq", [])
        self.seq += [int(t) for t in np.setdiff1d(tested, self.seq)]
        super().update(camp, tested)


def main():
    out = []
    for area, d, kit in (("2000-01 census", load_wells(), KitModel(load_kit())), ("2012-13 upazila survey", load_bd2012(), None)):
        name = d.block.value_counts().index[0]
        blk = d[d.block == name].reset_index(drop=True)
        half = d[d.split != blk.split.iat[0]]
        prior, m = build_models([g.reset_index(drop=True) for _, g in half.groupby("block")], 50, 0, ["gp"])
        blk["x"], blk["y"] = (blk.x - blk.x.min()).round(1), (blk.y - blk.y.min()).round(1)
        camp = Campaign(blk, prior, 100, 50, np.random.default_rng(1), kit=kit)
        reading = np.where(camp.kit_log == 0, 0, np.round(10 ** camp.kit_log)).astype(int)
        g, rng = m["gp"], np.random.default_rng(2)
        start = camp.X[np.random.default_rng(2).integers(camp.n)]
        gp = Order((g.sill, g.range_m, g.nugget))
        run4(camp, "learning", gp, rng, Field(test_min=20), days=20, lam=0.1, marks_days=(20,))
        out.append(dict(name=f"Largest block, {area}", x=camp.X[:, 0].tolist(), y=camp.X[:, 1].tolist(), layer=camp.layer.tolist(),
                        m0=camp.m0.round(12).tolist(), sd0=camp.sd0.round(12).tolist(), kit=reading.tolist(), thr=50, sill=g.sill,
                        range=g.range_m, nugget=g.nugget, start=start.tolist(), order=gp.seq))
        print(name, camp.n, "wells", len(gp.seq), "tests")
    t = (H / "template.html").read_text(encoding="utf-8")
    (H / "phone_test.html").write_text(t.replace("__DATA__", json.dumps(out, separators=(",", ":"))), encoding="utf-8")


if __name__ == "__main__":
    main()
