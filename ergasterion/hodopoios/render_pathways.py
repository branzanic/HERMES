#!/usr/bin/env python3
"""Render Psychopompos pathway scenes to PNG.

Deliberately a WRAPPER, not a Psychopompos flag. The router writes a .pml that
sets up an interactive scene; turning that into a good still image needs
orientation and framing choices that do not generalise across geometries -- a
default view that suits a linear D-B-A system will not suit a porphyrin dimer.
Keeping it outside means a bad view is a bad figure, not a bad release.

Usage
-----
  python3 render_pathways.py SCENE.pml OUT.png [--width W] [--height H]
                             [--turn-x DEG] [--turn-y DEG] [--zoom BUF]
                             [--no-ray] [--keep-labels]

The .pml is sourced as-is, so whatever representation the router chose is
preserved; only camera, background and output are added. The donor is always
placed on the left of the frame and the acceptor on the right, so panels of
different systems can be read without decoding each one.
"""
import argparse, os, shutil, subprocess, sys, tempfile

PYMOL = (shutil.which("pymol")
         or "pymol")

def render(scene, out_png, width=1600, height=1000, turn_x=-20.0, turn_y=0.0,
           zoom=3.0, ray=True, keep_labels=False, quiet=True,
           src_sel='path_1_source', tgt_sel='path_1_target'):
    scene = os.path.abspath(scene); out_png = os.path.abspath(out_png)
    if not os.path.exists(scene):
        raise FileNotFoundError(scene)
    # PyMOL resolves '@' relative to its working directory, so drive it from
    # the scene's own directory and give the PNG an absolute path.
    workdir = os.path.dirname(scene)
    body = [f"@{os.path.basename(scene)}"]
    if not keep_labels:
        body.append("hide labels")
    body += ["bg_color white",
             "set ray_opaque_background, 1",
             "set antialias, 2"]
    # Build the camera frame directly rather than calling orient() and flipping.
    #
    # orient() picks a principal-axis frame whose sign is arbitrary, so the donor
    # lands on either side from one system to the next. The obvious repair --
    # detect the bad case and 'turn y, 180' -- does not work: PyMOL composes that
    # rotation such that the screen-x separation changes magnitude rather than
    # sign (measured: 6.51 -> 0.95 on one scene, 0.94 -> 15.88 on another), so a
    # flip can leave the donor on the right or merely squash the view.
    #
    # get_view()'s nine rotation floats are COLUMN-major, so the frame must be
    # written transposed. Verifying this with a hand-rolled screen-x formula is
    # circular -- the same wrong convention in both places reports success while
    # the render comes out rotated. Check it against the image.
    #
    # Pass the donor and acceptor SETS here, not the route endpoints. Different
    # scoring modes reach different atoms of the same acceptor group, so framing
    # on a route's own endpoints gives each panel of a system a different axis
    # and the panels cannot be compared. The sets are common to every panel of a
    # system, so the frame is too. Centroids are used, which reduces to the atom
    # itself for a single-atom selection.
    #
    # Instead: take the camera's x axis along donor -> acceptor, which puts the
    # donor on the left by construction; choose the screen-up axis as the
    # direction of greatest spread perpendicular to it, so the molecule fills the
    # frame; and complete a right-handed frame. Deterministic for every geometry.
    body += [
        "python",
        "from pymol import cmd as _c",
        "import numpy as _np",
        f"_src, _tgt = '{src_sel}', '{tgt_sel}'",
        "try:",
        "    _s = _np.array(_c.get_coords(_src)).mean(axis=0)",
        "    _t = _np.array(_c.get_coords(_tgt)).mean(axis=0)",
        "    _x = _t - _s; _x = _x / _np.linalg.norm(_x)",
        "    _P = _np.array(_c.get_coords('mol'))",
        "    _Q = _P - _P.mean(axis=0)",
        "    _Q = _Q - _np.outer(_Q @ _x, _x)",          # strip the x component
        "    _w, _V = _np.linalg.eigh(_Q.T @ _Q)",
        "    _y = _V[:, -1]",                            # greatest remaining spread
        "    _y = _y - (_y @ _x) * _x; _y = _y / _np.linalg.norm(_y)",
        "    _z = _np.cross(_x, _y)",
        "    _R = _np.vstack([_x, _y, _z])",
        "    _v = list(_c.get_view())",
        "    _v[0:9] = [float(a) for a in _R.T.flatten()]",
        "    _c.set_view(_v)",
        "except Exception as _e:",
        "    print('render_pathways: donor-left framing skipped (%s); using orient' % _e)",
        "    _c.orient('mol')",
        "python end",
    ]
    if turn_x: body.append(f"turn x, {turn_x}")
    if turn_y: body.append(f"turn y, {turn_y}")
    body.append(f"zoom mol, {zoom}")
    body.append(f"png {out_png}, width={width}, height={height}, dpi=200, "
                f"ray={1 if ray else 0}")
    with tempfile.NamedTemporaryFile("w", suffix=".pml", dir=workdir,
                                     delete=False) as fh:
        fh.write("\n".join(body) + "\n"); driver = fh.name
    try:
        subprocess.run([PYMOL, "-cq", os.path.basename(driver)], cwd=workdir,
                       stdout=subprocess.DEVNULL if quiet else None,
                       stderr=subprocess.DEVNULL if quiet else None, check=True)
    finally:
        os.unlink(driver)
    if not os.path.exists(out_png):
        raise RuntimeError(f"PyMOL produced no image for {scene}")
    return out_png

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scene"); ap.add_argument("out_png")
    ap.add_argument("--width", type=int, default=1600)
    ap.add_argument("--height", type=int, default=1000)
    ap.add_argument("--turn-x", type=float, default=-20.0)
    ap.add_argument("--turn-y", type=float, default=0.0)
    ap.add_argument("--zoom", type=float, default=3.0)
    ap.add_argument("--no-ray", action="store_true")
    ap.add_argument("--keep-labels", action="store_true")
    ap.add_argument("--src-sel", default="path_1_source",
                    help="selection placed on the LEFT; pass the whole donor set for\n                         panels that must share an orientation")
    ap.add_argument("--tgt-sel", default="path_1_target",
                    help="selection placed on the RIGHT; pass the whole acceptor set")
    a = ap.parse_args()
    p = render(a.scene, a.out_png, a.width, a.height, a.turn_x, a.turn_y,
               a.zoom, not a.no_ray, a.keep_labels,
               src_sel=a.src_sel, tgt_sel=a.tgt_sel)
    print(f"wrote {p} ({os.path.getsize(p)} bytes)")

if __name__ == "__main__":
    main()
