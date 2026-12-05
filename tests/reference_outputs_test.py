# SPDX-FileCopyrightText: Copyright (c) 2026 Arbeitsbereich Nachrichtentechnik
# SPDX-License-Identifier: MIT
#
# This file is a characterization test. It compares the outputs of the channel models
# for fixed seeds on the CPU with reference outputs stored in reference_outputs/*.npz.
# The references were produced by the implementation itself, so they do not prove
# conformance with TR 38.811; they make every change of numerical results visible.
# A change that alters these outputs must come with a documented explanation, and the
# references are rebuilt with the following command, with openntn importable (in a
# source checkout, set PYTHONPATH to the repository root):
#
#     python <path to this file> --regenerate
#
# It writes the references of the dense urban, urban and sub-urban scenarios and
# reference_outputs/environment.json. The references of one scenario are rebuilt alone
# with its name, for example those of the rural scenario with
#
#     python <path to this file> --regenerate rural
#
# which writes reference_outputs/rural.npz only and refuses to write in an environment
# other than that of environment.json, so that the file describes every reference.
#
# Environment: reference_outputs/environment.json records the Python, PyTorch, Sionna
# and NumPy versions, the CPU, the CPU capability of PyTorch (the instruction set of its
# vectorized kernels) and the thread count with which the references were produced.
# PyTorch does not guarantee identical results across releases or platforms, and a
# different random number stream changes every output, so the comparison is only
# meaningful with those versions; elsewhere a failure does not by itself indicate a
# model change.
#
# Precision: the outputs are computed in double precision. In single precision the
# phase 2 pi d3d / lambda_0 of the LOS component (TR 38.901, eq. (7.5-29)) is not
# resolved at satellite distances: at d3d = 600 km, one unit in the last place of d3d
# is 6.25 cm, 0.42 wavelengths at 2 GHz, and one unit in the last place of the phase is
# 2 rad at 2 GHz and 16 to 32 rad in the Ka band. A change of d3d by one unit in the
# last place then changes the LOS-dependent powers far beyond any useful tolerance.
# Single precision is close to the tolerance even without such a change: the rounding
# differences between the AVX2 and the default kernels of PyTorch use half of it, and
# on a CPU with AVX-512 kernels LOS-dependent powers failed the comparison. In double
# precision, one unit in the last place of d3d moves the phase by less than 1e-6 rad.
#
# Tolerance: |actual - reference| <= RTOL * |reference| + ATOL_SCALE * max|reference|,
# evaluated per stored array, with RTOL = 1e-5 and ATOL_SCALE = 1e-6. In double
# precision (machine epsilon 2.2e-16), the differences between the AVX2 and the default
# kernels of PyTorch stay ten orders of magnitude below the tolerance, the thread count
# does not change the results, and a change of every d3d by one unit in the last place
# uses less than 1 % of the tolerance. A model change still fails: a shift of 0.002 dB
# in a 180 dB path loss, or of 0.001 % in a delay, exceeds RTOL. The absolute term only
# matters for entries that are close to zero, such as the powers of unused clusters;
# for the normalized time correlations, which are bounded by 1, it is ATOL_SCALE
# itself. The delays tau hold placeholders for the paths of the clusters that a link
# state does not have: the generation of the rays sets the delay of such a cluster to
# 1 s before the normalization, scales it by 1/C_tau of TR 38.901, eq. (7.5-3), on LOS
# links, and gives the cluster no power. In the stored references the placeholders
# reach 12.76 s and the other delays 2.4e-6 s, so an absolute term taken from the
# largest delay would let a delay of a path with power change by its own size. The
# delays above PLACEHOLDER_DELAY are therefore compared on their own, and the absolute
# term of the other delays comes from the largest of them. LoS states must be equal.
import json
import os
import platform
import sys
import unittest
from importlib import metadata

import numpy as np
import pytest
import torch
from sionna.phy import config

from openntn import Antenna, AntennaArray, DenseUrban, Rural, SubUrban, Urban
from openntn import utils

REFERENCE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reference_outputs")
ENVIRONMENT_FILE = os.path.join(REFERENCE_DIR, "environment.json")

RTOL = 1e-5
ATOL_SCALE = 1e-6
# Delays above this [s] are the placeholders of the paths without power (see
# "Tolerance" above); the other delays are of the order of microseconds
PLACEHOLDER_DELAY = 0.1
# See "Precision" above.
PRECISION = "double"

# Lets CI run this test only in the environment of the references.
pytestmark = pytest.mark.reference

# Small topologies keep the reference files small; the coverage comes from the grid of
# scenarios, bands, directions and elevation angles.
BATCH_SIZE = 2
NUM_UT = 3
BS_HEIGHT = 600000.0
NUM_TIME_SAMPLES = 14
SAMPLING_FREQUENCY = 30e3

# The seeds are fixed per stage so that a change in the number of random draws of one
# stage (for example the topology) does not shift the random streams of the next one.
SEED_TOPOLOGY = 7
SEED_CHANNEL = 11

SCENARIOS = {
    "dense_urban": (DenseUrban, "dur"),
    "urban": (Urban, "urb"),
    "sub_urban": (SubUrban, "sur"),
    "rural": (Rural, "rur"),
}
# Same carrier frequencies as the other tests of the suite.
CARRIER_FREQUENCY = {
    ("s", "downlink"): 2.2e9,
    ("s", "uplink"): 2.0e9,
    ("ka", "downlink"): 20.0e9,
    ("ka", "uplink"): 30.0e9,
}
BANDS = ("s", "ka")
DIRECTIONS = ("downlink", "uplink")
ELEVATION_ANGLES = (10.0, 30.0, 60.0, 90.0)

LSP_NAMES = ("ds", "asd", "asa", "sf", "k_factor", "zsa", "zsd")

# Link states. With the seeds above, the links of some configurations are all in one
# state, so the other state, with its own parameters and number of clusters, would not
# be characterized there. Rule: every configuration of the grid whose stored links are
# all in one state is stored once more with the other state forced through
# set_topology(..., los=...), with the same seeds. Its keys carry the suffix "_nlos" or
# "_los" after the case key. The configurations of the grid without this suffix are
# computed as before.
# (scenario, band, direction, elevation angle) -> (forced LoS state, number of clusters
# of that state)
FORCED_STATES = {
    ("dense_urban", band, direction, 90.0): (False, 4)
    for band in BANDS for direction in DIRECTIONS
}
FORCED_STATES.update({
    ("urban", band, direction, 90.0): (False, 2)
    for band in BANDS for direction in DIRECTIONS
})
FORCED_STATES.update({
    ("sub_urban", band, direction, elevation_angle): (False, num_clusters)
    for band in BANDS for direction in DIRECTIONS
    for elevation_angle, num_clusters in ((30.0, 4), (60.0, 3), (90.0, 3))
})
FORCED_STATES.update({
    ("rural", band, direction, elevation_angle): (False, 2)
    for band in BANDS for direction in DIRECTIONS
    for elevation_angle in (30.0, 60.0, 90.0)
})


def _case_key(band, direction, elevation_angle, los=None):
    key = f"{band}_{'dl' if direction == 'downlink' else 'ul'}_{int(elevation_angle)}"
    if los is not None:
        key += "_los" if los else "_nlos"
    return key


def _arrays(carrier_frequency):
    ut_array = Antenna(polarization="single",
                       polarization_type="V",
                       antenna_pattern="38.901",
                       carrier_frequency=carrier_frequency)
    bs_array = AntennaArray(num_rows=1,
                            num_cols=4,
                            polarization="dual",
                            polarization_type="VH",
                            antenna_pattern="38.901",
                            carrier_frequency=carrier_frequency)
    return ut_array, bs_array


def _np(x):
    return x.detach().cpu().numpy()


def compute_case(scenario, band, direction, elevation_angle, los=None, num_clusters=None):
    """Return the characterization outputs of one configuration as NumPy arrays.

    With ``los`` set, all links are forced into that state, and the number of clusters
    of the state must be ``num_clusters``."""
    model_class, scenario_key = SCENARIOS[scenario]
    carrier_frequency = CARRIER_FREQUENCY[(band, direction)]

    config.seed = SEED_TOPOLOGY
    ut_array, bs_array = _arrays(carrier_frequency)
    model = model_class(carrier_frequency=carrier_frequency,
                        ut_array=ut_array,
                        bs_array=bs_array,
                        direction=direction,
                        elevation_angle=elevation_angle,
                        enable_pathloss=True,
                        enable_shadow_fading=True)
    topology = utils.gen_single_sector_topology(batch_size=BATCH_SIZE,
                                                num_ut=NUM_UT,
                                                scenario=scenario_key,
                                                elevation_angle=elevation_angle,
                                                bs_height=BS_HEIGHT)
    if los is None:
        model.set_topology(*topology)
    else:
        model.set_topology(*topology, los=los)

    sc = model._scenario
    if los is not None:
        assert bool((sc.los == los).all()), \
            f"{scenario} {band} {direction} {elevation_angle}: not every link is in the forced state"
        clusters = sc.num_clusters_los if los else sc.num_clusters_nlos
        assert clusters == num_clusters, \
            f"{scenario} {band} {direction} {elevation_angle}: {clusters} clusters, expected {num_clusters}"
    out = {
        "los": _np(sc.los),
        "distance_3d": _np(sc.distance_3d),
        "pl_free_space": _np(sc.free_space_pathloss),
        "pl_basic": _np(sc.basic_pathloss),
        "pl_gas": _np(sc.gas_pathloss),
        "pl_scintillation": _np(sc.scintillation_pathloss),
        "pl_entry": _np(sc.entry_pathloss),
        "pl_total": _np(model._lsp_sampler.sample_pathloss()),
    }
    for name in LSP_NAMES:
        out["lsp_" + name] = _np(getattr(model._lsp, name))

    config.seed = SEED_CHANNEL
    h, tau = model(NUM_TIME_SAMPLES, SAMPLING_FREQUENCY)
    # h: [batch, num_rx, num_rx_ant, num_tx, num_tx_ant, num_paths, num_time_samples]
    power = torch.abs(h.to(torch.complex128)) ** 2
    out["tau"] = _np(tau)
    # Mean power per path over antennas and time: the power delay profile, path loss
    # included.
    out["path_power"] = _np(power.mean(dim=(2, 4, 6)))
    # Power per antenna pair, summed over paths and averaged over time: depends on the
    # antenna patterns, the polarization and the angles.
    out["antenna_power"] = _np(power.sum(dim=5).mean(dim=-1))
    # Complex correlation between the last and the first time sample of each link,
    # normalized: its phase depends on the Doppler shifts. Real and imaginary parts are
    # stored instead of the phase, which would jump at +-pi.
    h64 = h.to(torch.complex128)
    first = h64[..., 0]
    last = h64[..., -1]
    corr = (last * first.conj()).sum(dim=(2, 4, 5))
    norm = torch.sqrt((torch.abs(first) ** 2).sum(dim=(2, 4, 5))
                      * (torch.abs(last) ** 2).sum(dim=(2, 4, 5)))
    out["time_correlation_re"] = _np((corr / norm).real)
    out["time_correlation_im"] = _np((corr / norm).imag)
    return out


def compute_all(scenario):
    """Characterization outputs of all configurations of one scenario."""
    previous_device = config.device
    previous_precision = config.precision
    config.device = "cpu"
    config.precision = PRECISION
    try:
        results = {}
        for band in BANDS:
            for direction in DIRECTIONS:
                for elevation_angle in ELEVATION_ANGLES:
                    case = _case_key(band, direction, elevation_angle)
                    for name, value in compute_case(scenario, band, direction,
                                                    elevation_angle).items():
                        results[f"{case}__{name}"] = value
                    forced = FORCED_STATES.get((scenario, band, direction, elevation_angle))
                    if forced is not None:
                        los, num_clusters = forced
                        case = _case_key(band, direction, elevation_angle, los)
                        for name, value in compute_case(scenario, band, direction,
                                                        elevation_angle, los,
                                                        num_clusters).items():
                            results[f"{case}__{name}"] = value
        return results
    finally:
        config.device = previous_device
        config.precision = previous_precision


def _cpu_model():
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _sionna_version():
    # From the metadata of the distribution: sionna-rt ships a sionna/__init__.py of its
    # own without __version__, and which of the two files an installation keeps depends
    # on the installer
    try:
        return metadata.version("sionna")
    except metadata.PackageNotFoundError:
        return metadata.version("sionna-no-rt")


def environment():
    """The software and hardware that determine the reference outputs."""
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "sionna": _sionna_version(),
        "numpy": np.__version__,
        "cpu": _cpu_model(),
        "machine": platform.machine(),
        "system": f"{platform.system()} {platform.release()}",
        "torch_num_threads": torch.get_num_threads(),
        "cpu_capability": torch.backends.cpu.get_cpu_capability(),
        "device": "cpu",
        "precision": PRECISION,
    }


def _describe(env):
    return ", ".join(f"{k} {v}" for k, v in env.items())


def regenerate():
    """Write the references of the dense urban, urban and sub-urban scenarios and the
    environment in which they were produced."""
    os.makedirs(REFERENCE_DIR, exist_ok=True)
    for scenario in ("dense_urban", "urban", "sub_urban"):
        results = compute_all(scenario)
        path = os.path.join(REFERENCE_DIR, scenario + ".npz")
        np.savez_compressed(path, **results)
        print(f"wrote {path} ({len(results)} arrays)")
    with open(ENVIRONMENT_FILE, "w", encoding="utf-8") as f:
        json.dump(environment(), f, indent=1)
        f.write("\n")
    print(f"wrote {ENVIRONMENT_FILE}")


def regenerate_scenario(scenario):
    """Write the references of one scenario alone, in the environment of
    environment.json only."""
    with open(ENVIRONMENT_FILE, encoding="utf-8") as f:
        recorded = json.load(f)
    if environment() != recorded:
        sys.exit(f"not written: the environment ({_describe(environment())}) is not "
                 f"that of {ENVIRONMENT_FILE} ({_describe(recorded)})")
    results = compute_all(scenario)
    path = os.path.join(REFERENCE_DIR, scenario + ".npz")
    np.savez_compressed(path, **results)
    print(f"wrote {path} ({len(results)} arrays)")


class ReferenceOutputs(unittest.TestCase):

    def _check_scenario(self, scenario):
        path = os.path.join(REFERENCE_DIR, scenario + ".npz")
        with np.load(path) as stored:
            reference = {k: stored[k] for k in stored.files}
        with open(ENVIRONMENT_FILE, encoding="utf-8") as f:
            produced_with = _describe(json.load(f))
        actual = compute_all(scenario)
        self.assertEqual(sorted(actual), sorted(reference),
                         "the set of stored arrays changed")
        for key in sorted(reference):
            with self.subTest(array=key):
                ref = reference[key]
                act = actual[key]
                self.assertEqual(act.shape, ref.shape)
                if ref.dtype == bool:
                    np.testing.assert_array_equal(act, ref)
                    continue
                if key.endswith("__tau"):
                    # The placeholders of the paths without power and the other delays,
                    # each with the absolute term of its own largest value (see
                    # "Tolerance" above)
                    placeholder = ref > PLACEHOLDER_DELAY
                    for part in (~placeholder, placeholder):
                        if not part.any():
                            continue
                        finite = np.abs(ref[part][np.isfinite(ref[part])])
                        atol = ATOL_SCALE * (finite.max() if finite.size else 0.0)
                        np.testing.assert_allclose(
                            act[part], ref[part], rtol=RTOL, atol=atol, equal_nan=True,
                            err_msg=(f"{scenario}/{key} differs from the reference "
                                     f"(produced with {produced_with}; now "
                                     f"{_describe(environment())})"))
                    continue
                if key.endswith(("_re", "_im")):
                    # Normalized correlations are bounded by 1, which sets their scale.
                    scale = 1.0
                else:
                    finite = np.abs(ref[np.isfinite(ref)])
                    scale = finite.max() if finite.size else 0.0
                atol = ATOL_SCALE * scale
                np.testing.assert_allclose(
                    act, ref, rtol=RTOL, atol=atol, equal_nan=True,
                    err_msg=(f"{scenario}/{key} differs from the reference "
                             f"(produced with {produced_with}; now {_describe(environment())})"))

    def test_forced_states_follow_the_rule(self):
        # The forced configurations are exactly the configurations of the grid whose
        # stored links are all in one state, each forced into the other state.
        uniform = {}
        for scenario in SCENARIOS:
            with np.load(os.path.join(REFERENCE_DIR, scenario + ".npz")) as stored:
                for band in BANDS:
                    for direction in DIRECTIONS:
                        for elevation_angle in ELEVATION_ANGLES:
                            los = stored[_case_key(band, direction, elevation_angle) + "__los"]
                            if los.all() or not los.any():
                                uniform[(scenario, band, direction, elevation_angle)] = \
                                    not bool(los.all())
        self.assertEqual(uniform, {k: v[0] for k, v in FORCED_STATES.items()})

    def test_dense_urban(self):
        self._check_scenario("dense_urban")

    def test_urban(self):
        self._check_scenario("urban")

    def test_sub_urban(self):
        self._check_scenario("sub_urban")

    def test_rural(self):
        self._check_scenario("rural")


if __name__ == "__main__":
    if "--regenerate" in sys.argv:
        names = sys.argv[sys.argv.index("--regenerate") + 1:]
        if not names:
            regenerate()
        elif len(names) == 1 and names[0] in SCENARIOS:
            regenerate_scenario(names[0])
        else:
            sys.exit(f"--regenerate takes no scenario or one of {', '.join(SCENARIOS)}")
    else:
        unittest.main()
