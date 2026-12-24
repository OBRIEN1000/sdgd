"""Lecture des jeux de spatstat.data (.rda) sans R, via la bibliotheque rdata."""
import sys
import numpy as np
import rdata


def _get(obj, key):
    if isinstance(obj, dict):
        return obj.get(key)
    return getattr(obj, key, None)


def to_ppp(obj):
    x = np.asarray(_get(obj, "x"), float); y = np.asarray(_get(obj, "y"), float)
    win = _get(obj, "window")
    wtype = _get(win, "type")
    wtype = wtype[0] if isinstance(wtype, (list, np.ndarray)) else wtype
    xr = np.asarray(_get(win, "xrange"), float); yr = np.asarray(_get(win, "yrange"), float)
    polys = []
    if str(wtype) == "polygonal":
        for b in _get(win, "bdry"):
            polys.append(np.column_stack([np.asarray(_get(b, "x"), float), np.asarray(_get(b, "y"), float)]))
    marks = _get(obj, "marks")
    units = _get(win, "units")
    return dict(x=x, y=y, wtype=str(wtype), xrange=xr, yrange=yr, polys=polys, marks=marks, units=units)


def load(path, name):
    parsed = rdata.parser.parse_file(path)
    cmap = dict(rdata.conversion.DEFAULT_CLASS_MAP)
    cmap["factor"] = lambda obj, attrs: np.asarray(obj)
    cmap["ordered"] = lambda obj, attrs: np.asarray(obj)
    conv = rdata.conversion.convert(parsed, cmap, default_encoding="latin1")
    return conv


if __name__ == "__main__":
    for name in sys.argv[2:]:
        try:
            conv = load(f"{sys.argv[1]}/{name}.rda", name)
        except Exception as e:
            print(f"{name}: could not parse ({type(e).__name__})"); continue
        for k, v in conv.items():
            try:
                p = to_ppp(v)
                m = p["marks"]
                mdesc = type(m).__name__
                print(f"{k}: n={len(p['x'])} win={p['wtype']} x={p['xrange']} y={p['yrange']} npoly={len(p['polys'])} marks={mdesc} units={p['units']}")
            except Exception as e:
                print(f"{k}: not a ppp ({type(v).__name__}) keys={list(v.keys())[:8] if isinstance(v, dict) else ''} err={e}")
