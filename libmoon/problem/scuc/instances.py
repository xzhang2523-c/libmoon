"""Pinned, opt-in benchmark inputs. Only these two hourly schemas are supported."""

from dataclasses import dataclass
import gzip
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np


# Source and citation details in docs/problems/scuc.md.
SOURCES = {
    "SCUC-UCJL30": (
        "ucjl-case30-2017-01-01.json.gz",
        "https://axavier.org/UnitCommitment.jl/0.4/instances/matpower/case30/2017-01-01.json.gz",
        "e9708d4fb441bdd066fe44dc42ac4f25f89b739f3e87bff6ad727d2f9b642487",
    ),
    "PGLIB-UC-RTS": (
        "pglib-rts-2020-01-27.json",
        "https://raw.githubusercontent.com/power-grid-lib/pglib-uc/"
        "39a7f38cf4703de92f0291f0c873c2e98c789301/rts_gmlc/2020-01-27.json",
        "c6d81435e84898b71d0253aed0fb87449b957129f441d45b776d041e3eba9058",
    ),
}


def _checked(data, digest):
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("UC benchmark SHA-256 mismatch. Check the source and use a clean directory.")
    return data


def fetch_uc_data(data_dir, names=None):
    """Explicitly download missing input files, checking hashes before writing or reusing."""
    directory = Path(data_dir)
    directory.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name in (SOURCES if names is None else names):
        filename, url, digest = SOURCES[name]
        path = directory / filename
        if path.exists():
            _checked(path.read_bytes(), digest)
        else:
            with urlopen(url, timeout=30) as response:
                data = _checked(response.read(200_000), digest)
            with path.open("xb") as out:
                out.write(data)
        paths[name] = path
    return paths


@dataclass(frozen=True)
class Unit:
    name: str
    mw: tuple
    cost: tuple
    startup: tuple  # sorted (minimum hours offline, USD) pairs
    up: int
    down: int
    ramp_up: float
    ramp_down: float
    start_limit: float
    stop_limit: float
    status: int  # signed duration at the end of hour zero
    initial: float
    must_run: bool = False
    eligible: bool = True


@dataclass(frozen=True)
class Grid:
    # One matrix per topology, starting with the intact grid. Bus 1 is the reference.
    incidence: np.ndarray
    susceptance: np.ndarray
    generators: np.ndarray
    loads: np.ndarray

    def factors(self):
        """Map non-reference bus injections to preventive DC branch flows."""
        branch = self.susceptance[:, :, None] * self.incidence
        return branch @ np.linalg.inv(self.incidence.T @ branch)


@dataclass(frozen=True)
class Case:
    units: tuple
    demand: np.ndarray
    reserve: np.ndarray
    renewable_min: np.ndarray
    renewable_max: np.ndarray
    grid: Grid | None = None


def _ucjl(data):
    hours = data["Parameters"]["Time horizon (h)"]
    buses = list(data["Buses"])
    loads = np.column_stack([np.broadcast_to(bus["Load (MW)"], (hours,))
                             for bus in data["Buses"].values()])
    units = []
    nodes = []
    reserve, = data["Reserves"]
    for name, g in data["Generators"].items():
        nodes.append(buses.index(g["Bus"]))
        units.append(Unit(
            name, tuple(g["Production cost curve (MW)"]), tuple(g["Production cost curve ($)"]),
            tuple(zip(g["Startup delays (h)"], g["Startup costs ($)"], strict=True)),
            g["Minimum uptime (h)"], g["Minimum downtime (h)"], g["Ramp up limit (MW)"],
            g["Ramp down limit (MW)"], g["Startup limit (MW)"], g["Shutdown limit (MW)"],
            g["Initial status (h)"], g["Initial power (MW)"],
            eligible=reserve in g["Reserve eligibility"],
        ))
    eye = np.eye(len(buses))
    lines = data["Transmission lines"]
    incidence = np.array([eye[buses.index(v["Source bus"])] - eye[buses.index(v["Target bus"])]
                          for v in lines.values()])
    susceptance = [np.array([v["Susceptance (S)"] for v in lines.values()])]
    for outage in data["Contingencies"].values():
        line, = outage["Affected lines"]
        state = susceptance[0].copy()
        state[list(lines).index(line)] = 0
        susceptance.append(state)
    grid = Grid(incidence[:, 1:], np.stack(susceptance), eye[nodes, 1:].T, loads[:, 1:])
    empty = np.empty((hours, 0))
    return Case(tuple(units), loads.sum(1), np.asarray(data["Reserves"][reserve]["Amount (MW)"]),
                empty, empty, grid)


def _pglib(data):
    units = []
    for name, g in data["thermal_generators"].items():
        curve = g["piecewise_production"]
        units.append(Unit(
            name, tuple(v["mw"] for v in curve), tuple(v["cost"] for v in curve),
            tuple((s["lag"], s["cost"]) for s in g["startup"]),
            g["time_up_minimum"], g["time_down_minimum"], g["ramp_up_limit"],
            g["ramp_down_limit"], g["ramp_startup_limit"], g["ramp_shutdown_limit"],
            g["time_up_t0"] if g["unit_on_t0"] else -g["time_down_t0"],
            g["power_output_t0"], bool(g["must_run"]),
        ))
    renewable = data["renewable_generators"].values()
    return Case(tuple(units), np.asarray(data["demand"]), np.asarray(data["reserves"]),
                np.column_stack([r["power_output_minimum"] for r in renewable]),
                np.column_stack([r["power_output_maximum"] for r in renewable]))


def load_case(name, data_dir):
    """Read and authenticate compressed or plain upstream bytes without network access."""
    filename, _, digest = SOURCES[name]
    path = Path(data_dir) / filename
    if not path.is_file():
        raise FileNotFoundError(f"Missing {filename}. Run fetch_uc_data(data_dir) first.")
    raw = _checked(path.read_bytes(), digest)
    if name == "SCUC-UCJL30":
        return _ucjl(json.loads(gzip.decompress(raw)))
    return _pglib(json.loads(raw))
