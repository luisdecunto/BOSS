"""Shared plotting, video and solver helpers for the limit tests."""
import json
import os
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.tri import Triangulation

OUT = os.environ.get("BLOSS_OUT", os.getcwd())       # results go to the work folder
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED = "#191919", "#666666"
SEQ = LinearSegmentedColormap.from_list(
    "seq", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
HEAT = LinearSegmentedColormap.from_list(
    "heat", ["#fff6f0", "#fbc7a8", "#f47230", "#b4460f", "#5e2205"])
DIV = LinearSegmentedColormap.from_list(
    "div", ["#0e3d7e", "#257de0", "#efefef", "#ec4647", "#7e1516"])
plt.rcParams.update({
    "font.size": 11, "axes.edgecolor": "#cccccc", "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#eeeeee", "axes.axisbelow": True,
    "lines.linewidth": 2, "figure.facecolor": "white"})


def p2_triangles(V):
    """Split each P2 triangle in four so matplotlib sees every node."""
    c = V.dofmap.list
    return np.vstack([c[:, [0, 5, 4]], c[:, [5, 1, 3]], c[:, [4, 3, 2]], c[:, [5, 3, 4]]])


def triangulation(V, shift=None):
    x = V.tabulate_dof_coordinates()[:, :2]
    if shift is not None:
        x = x + shift
    t = p2_triangles(V) if V.dofmap.list.shape[1] == 6 else V.dofmap.list
    return Triangulation(x[:, 0], x[:, 1], t)


class Video:
    """Stream matplotlib figures to an H.264 file."""

    def __init__(self, name, fps=25):
        self.path, self.fps, self.proc = os.path.join(OUT, name), fps, None

    def add_rgb(self, rgb):
        h, w = rgb.shape[0] // 2 * 2, rgb.shape[1] // 2 * 2
        if self.proc is None:
            self.proc = subprocess.Popen(
                ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                 "-s", f"{w}x{h}", "-r", str(self.fps), "-i", "-", "-c:v", "libx264",
                 "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", self.path],
                stdin=subprocess.PIPE)
        self.proc.stdin.write(np.ascontiguousarray(rgb[:h, :w, :3]).tobytes())

    def add(self, fig):
        fig.canvas.draw()
        self.add_rgb(np.asarray(fig.canvas.buffer_rgba())[:, :, :3])

    def close(self):
        self.proc.stdin.close()
        assert self.proc.wait() == 0, "ffmpeg failed"


def save(name, data):
    with open(os.path.join(OUT, name + ".json"), "w") as f:
        json.dump(data, f, indent=1)


def node_map(source, target):
    """Index array p so that values_on_source[p] is ordered like the nodes of target."""
    from scipy.spatial import cKDTree
    dist, p = cKDTree(source.tabulate_dof_coordinates()).query(target.tabulate_dof_coordinates())
    assert dist.max() < 1e-10, "spaces do not share nodes"
    return p
