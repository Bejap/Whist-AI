"""Readable, bounded-memory timelines from flushed training metrics."""
from __future__ import annotations

import argparse
import csv
import os
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import psutil

from whist_ai.resources import _gpu_status


ROLE_LABELS = {"declarer": "Melder", "partner": "Makker", "defender": "Forsvarer", "individual": "Individuel spiller"}


def format_episode(value, _position):
    if abs(value) < 1:
        return "0"
    number, unit = (value / 1_000_000, "mio.") if value >= 1_000_000 else (value / 1000, "tusind")
    return f"{number:g}".replace(".", ",") + " " + unit


class Timeline:
    """Keep sums by non-overlapping episode window, role and contract."""
    def __init__(self, window=50000):
        if window <= 0:
            raise ValueError("window must be positive")
        self.window = window
        self.groups = defaultdict(lambda: [0, 0.0, 0.0, 0.0, 0])
        self.family = None
        self.latest = 0

    def add(self, row):
        episode = int(row["episode"])
        contract = str(row["contract"])
        role = row["learner_role"]
        if episode <= 0 or role not in ROLE_LABELS:
            raise ValueError("invalid episode or learner role")
        family = "numeric" if contract.isdigit() else "nolo"
        if self.family is not None and family != self.family:
            raise ValueError("numeric and nolo objectives need separate graphs")
        self.family = family
        success = float(row["success"])
        if success not in (0.0, 1.0):
            raise ValueError("success must be 0 or 1")
        # Numeric defender success is the opposite of the declarer's contract.
        actual_success = 1.0 - success if family == "numeric" and role == "defender" else success
        value = float(row["own_team_tricks"]) if family == "numeric" else float(row["reward"])
        key = ((episode - 1) // self.window, role, contract)
        group = self.groups[key]
        group[0] += 1
        group[1] += value
        group[2] += actual_success
        group[3] += episode
        group[4] = max(group[4], episode)
        self.latest = max(self.latest, episode)

    def role_points(self, role):
        combined = defaultdict(lambda: [0, 0.0, 0.0, 0])
        for (bucket, item_role, _), (count, value, _, episodes, last) in self.groups.items():
            if item_role == role:
                result = combined[bucket]
                result[0] += count
                result[1] += value
                result[2] += episodes
                result[3] = max(result[3], last)
        return [(bucket, values[3], values[1] / values[0], values[0])
                for bucket, values in sorted(combined.items())]

    def contract_points(self, role, contract):
        return [(bucket, group[4], 100 * group[2] / group[0], group[0])
                for (bucket, item_role, item_contract), group in sorted(self.groups.items())
                if item_role == role and item_contract == contract]


class MetricsReader:
    """Incrementally read complete rows present at each snapshot boundary."""
    def __init__(self, path, window=50000):
        self.path = Path(path)
        self.data = Timeline(window)
        self.offset = 0
        self.header = None
        self.identity = None

    def read(self, check=None):
        with self.path.open("rb") as stream:
            stat = os.fstat(stream.fileno())
            limit = stat.st_size
            identity = (stat.st_dev, stat.st_ino)
            if self.identity is not None and (identity != self.identity or limit < self.offset):
                raise ValueError("metrics file was replaced or truncated")
            self.identity = identity
            if self.header is None:
                header_bytes = stream.readline()
                if not header_bytes.endswith(b"\n"):
                    raise ValueError("metrics header is incomplete")
                self.header = next(csv.reader([header_bytes.decode("utf-8-sig")]))
                self.offset = stream.tell()
            stream.seek(self.offset)
            last_check = time.monotonic()
            while self.offset < limit:
                line = stream.readline()
                if not line or stream.tell() > limit or not line.endswith(b"\n"):
                    break
                values = next(csv.reader([line.decode("utf-8")]))
                if len(values) != len(self.header):
                    raise ValueError("malformed complete metrics row")
                self.data.add(dict(zip(self.header, values)))
                self.offset = stream.tell()
                if check and time.monotonic() - last_check >= 2:
                    check()
                    last_check = time.monotonic()
        return self.data


def read_snapshot(path, window=50000, check=None):
    return MetricsReader(path, window).read(check)


def _atomic_figure(figure, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=destination.parent, prefix=".graf-", suffix=".png")
    os.close(fd)
    try:
        figure.savefig(temporary, dpi=130, bbox_inches="tight")
        os.replace(temporary, destination)
    finally:
        Path(temporary).unlink(missing_ok=True)
        plt.close(figure)


def plot_timeline(data, output_dir):
    if not data.groups:
        raise ValueError("no completed training rows")
    output_dir = Path(output_dir)
    roles = [role for role in ROLE_LABELS if any(key[1] == role for key in data.groups)]
    fig, axes = plt.subplots(len(roles), 1, figsize=(11, 3 * len(roles)), sharex=True, squeeze=False)
    numeric = data.family == "numeric"
    for ax, role in zip(axes[:, 0], roles):
        points = data.role_points(role)
        ax.plot([p[1] for p in points], [p[2] for p in points], color="#1469a5", marker="o", markersize=3)
        if points[-1][0] == (data.latest - 1) // data.window and data.latest % data.window:
            ax.plot(points[-1][1], points[-1][2], marker="o", markerfacecolor="white", markeredgecolor="#1469a5")
        ax.set_title(ROLE_LABELS[role], loc="left", fontweight="bold")
        ax.set_ylabel("Egne holdstik" if numeric else "Træningsreward")
        if numeric:
            ax.set_ylim(0, 13)
        ax.grid(alpha=.22)
    axes[-1, 0].set_xlabel("Færdigspillede spil")
    axes[-1, 0].xaxis.set_major_formatter(FuncFormatter(format_episode))
    latest = f"{data.latest:,}".replace(",", ".")
    window = f"{data.window:,}".replace(",", ".")
    title = "Udvikling: stik til eget hold" if numeric else "Udvikling: træningsreward"
    fig.suptitle(f"{title} — til spil {latest}", fontsize=16)
    fig.text(.5, .012, f"Hvert punkt er gennemsnittet for op til {window} spil (roller vises hver for sig). "
             "Åben prik: igangværende interval. Træningsdata, ikke en test mod baseline.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .04, 1, .95))
    primary = output_dir / "traening_egne_stik.png" if numeric else output_dir / "traening_reward.png"
    _atomic_figure(fig, primary)

    fig, axes = plt.subplots(len(roles), 1, figsize=(11, 3.2 * len(roles)), sharex=True, squeeze=False)
    contracts = sorted({key[2] for key in data.groups}, key=lambda x: int(x) if x.isdigit() else x)
    colors = {contract: plt.get_cmap("tab10")(index) for index, contract in enumerate(contracts)}
    for ax, role in zip(axes[:, 0], roles):
        for contract in contracts:
            points = data.contract_points(role, contract)
            if points:
                partial = points[-1][0] == (data.latest - 1) // data.window and data.latest % data.window
                complete = points[:-1] if partial else points
                label = {"bordlaegger": "Bordlægger", "ren sol": "Ren sol", "sol": "Sol", "paskrig": "Paskrig"}.get(contract, contract)
                line, = ax.plot([p[1] for p in complete], [p[2] for p in complete], label=label,
                                color=colors[contract], linewidth=1.5)
                if partial:
                    ax.plot(points[-1][1], points[-1][2], marker="o", markersize=4,
                            color=line.get_color(), markerfacecolor="white",
                            markeredgecolor=line.get_color(), linestyle="none")
        ax.set_title(ROLE_LABELS[role], loc="left", fontweight="bold")
        ax.set_ylabel("Kontrakt opfyldt (%)" if numeric else "Rollens succes (%)")
        ax.set_ylim(0, 100)
        ax.grid(alpha=.22)
    legend = {}
    for ax in axes[:, 0]:
        handles, labels = ax.get_legend_handles_labels()
        legend.update(zip(labels, handles))
    axes[0, 0].legend(legend.values(), legend.keys(), title="Kontrakt",
                      ncol=min(len(contracts), 7), fontsize=8, loc="upper right")
    axes[-1, 0].set_xlabel("Færdigspillede spil")
    axes[-1, 0].xaxis.set_major_formatter(FuncFormatter(format_episode))
    title = "Opfyldte kontrakter under træning" if numeric else "Rollens succes under træning"
    fig.suptitle(f"{title} — til spil {latest}", fontsize=16)
    fig.text(.5, .012, f"Hvert punkt: spil i et interval på op til {window}. "
             + ("For forsvarere vises også melderholdets opfyldelse. " if numeric else "")
             + "Åben prik: igangværende interval. Ikke en test mod baseline.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .04, 1, .95))
    secondary = output_dir / "traening_kontrakter.png"
    _atomic_figure(fig, secondary)
    return primary, secondary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--window", type=int, default=50000)
    parser.add_argument("--watch-seconds", type=float, default=0, help="refresh while running; Ctrl+C stops the watcher")
    parser.add_argument("--stop-pid", type=int, help="stop after this process exits, after one final refresh")
    args = parser.parse_args()
    if os.name == "nt":
        try:
            psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        except psutil.Error:
            pass
    def check():
        ram = psutil.virtual_memory().percent
        temp, vram = _gpu_status()
        # Leave headroom for an independently running trainer.
        if ram >= 75 or temp >= 80 or vram >= 90:
            raise RuntimeError(f"Ressourcegrænse: RAM={ram:.1f}%, GPU={temp:.1f} C, VRAM={vram:.1f}%")
    if args.watch_seconds < 0:
        parser.error("watch interval cannot be negative")
    tracked = psutil.Process(args.stop_pid) if args.stop_pid else None
    process_started = tracked.create_time() if tracked else None
    reader = MetricsReader(args.metrics, args.window)
    def alive():
        if tracked is None:
            return True
        try:
            return tracked.is_running() and tracked.create_time() == process_started
        except psutil.NoSuchProcess:
            return False
    try:
        while True:
            check()
            data = reader.read(check)
            check()
            paths = plot_timeline(data, args.output_dir)
            print(f"episode={data.latest} metrics={args.metrics} graphs={paths}", flush=True)
            if not args.watch_seconds:
                break
            if not alive():
                # The trainer may have appended rows during the previous read/render.
                previous = data.latest
                check()
                reader.read(check)
                if data.latest != previous:
                    paths = plot_timeline(data, args.output_dir)
                    print(f"episode={data.latest} metrics={args.metrics} graphs={paths}", flush=True)
                break
            deadline = time.monotonic() + args.watch_seconds
            while alive() and time.monotonic() < deadline:
                time.sleep(min(5, max(0, deadline - time.monotonic())))
                check()
    except KeyboardInterrupt:
        print("Grafopdatering stoppet.", flush=True)


if __name__ == "__main__":
    main()
