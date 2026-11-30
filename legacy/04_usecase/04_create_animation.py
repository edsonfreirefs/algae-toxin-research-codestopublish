"""
Docstring for 04_usecase.04_create_animation

Creates a light video of the daily toxin probability maps for a given year and toxin.
The daily NetCDF files written by 03_usecase_maps.py are read from NC_DIR (external project folder) and shown
in chronological order at 3 frames per second.

Usage (from 03_model_development):
    python 04_create_animation.py --year 2021 --toxin DSP
"""

# Library
import argparse
import glob
import os
import re
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter, FuncAnimation
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "00_utils"))
from paths import ANIMATION_DIR, NC_DIR  # noqa: E402


# 0 INPUT
MODEL_STRATEGY = "norkyst"
LEAD = "0"
FPS = 3
DPI = 100
PATH_NC = NC_DIR
PATH_OUT = ANIMATION_DIR
os.makedirs(PATH_OUT, exist_ok=True)


# 1 FUNCTIONS
def list_daily_files(toxin, year):
    """Return sorted NetCDF files of a toxin for a year, as written by 03_usecase_maps.py."""
    pattern = os.path.join(PATH_NC, f"{toxin}_{MODEL_STRATEGY}_{LEAD}_{year}-*.nc")
    files = glob.glob(pattern)
    date_re = re.compile(r"(\d{4}-\d{2}-\d{2})\.nc$")
    dated = []
    for f_i in files:
        match = date_re.search(f_i)
        if match:
            dated.append((match.group(1), f_i))
    return [f_i for _, f_i in sorted(dated)]


def load_frames(files, var_name):
    """Load the probability field and its date for each file."""
    frames = []
    for f_i in files:
        with xr.open_dataset(f_i, engine="h5netcdf") as ds:
            date_str = os.path.basename(f_i).split("_")[-1].replace(".nc", "")
            data = ds[var_name].squeeze(drop=True).load()
            frames.append({
                "date": date_str,
                "data": data.values,
                "X": ds["X"].values,
                "Y": ds["Y"].values,
            })
    return frames


def create_animation(frames, toxin, year, out_path):
    """Animate the daily probability maps at FPS frames per second."""
    x_coords = frames[0]["X"]
    y_coords = frames[0]["Y"]
    fig, ax = plt.subplots(figsize=(7, 6))
    mesh = ax.pcolormesh(x_coords, y_coords, frames[0]["data"],
                         vmin=0, vmax=1, cmap="viridis", shading="auto")
    cbar = fig.colorbar(mesh, ax=ax, label=f"{toxin} probability")
    ax.set_aspect("equal")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    title = ax.set_title("")
    plt.tight_layout()

    def update(i):
        mesh.set_array(frames[i]["data"].ravel())
        title.set_text(f"{toxin} probability | {frames[i]['date']}")
        return mesh, title

    anim = FuncAnimation(fig, update, frames=len(frames), interval=1000 / FPS, blit=False)
    writer = FFMpegWriter(fps=FPS, bitrate=800)
    anim.save(out_path, writer=writer, dpi=DPI)
    plt.close(fig)


# 2 RUN
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create a toxin probability video for a year.")
    parser.add_argument("--year", type=int, required=True, help="year, e.g. 2021")
    parser.add_argument("--toxin", type=str, required=True, choices=["DSP", "PSP"])
    args = parser.parse_args()

    files = list_daily_files(args.toxin, args.year)
    if not files:
        raise SystemExit(f"No NetCDF files found for {args.toxin} in {args.year} at {PATH_NC}")
    print(f"Found {len(files)} daily files for {args.toxin} {args.year}")

    frames = load_frames(files, f"{args.toxin}_prob")
    out_path = os.path.join(PATH_OUT, f"12b_{args.toxin}_{args.year}_animation.mp4")
    create_animation(frames, args.toxin, args.year, out_path)
    print(f"Saved {out_path}")
