# SPDX-FileCopyrightText: Copyright (c) 2026 Arbeitsbereich Nachrichtentechnik
# SPDX-License-Identifier: MIT
#
# Tests of the outputs of the rural scenario at low elevation angles.
#
# The rural LOS tables of TR 38.811 V15.4.0 give at 10 degrees a log-mean of ASA of
# -9.45 (Table 6.7.2-7a, S band) and -9.74 (Table 6.7.2-7b, Ka band) with standard
# deviations of 7.83 and 7.52, and wide spreads of ZSA as well, at 10 and 20 degrees.
# The draws of ASA and ZSA then spread over many decades: many are limited to 104 and 52
# degrees by step 4 of TR 38.901 V16.1.0, clause 7.5, and in single precision about one
# ASA value in 10 000 of LOS links at 10 degrees is smaller than the smallest normal
# number. The path coefficients, the delays and the large scale parameters stay finite,
# in single and in double precision, on LOS and NLOS links, in both bands and
# directions, at 10 and 20 degrees. With 256 links per case the draws of the LOS cases
# reach both limits; values below the smallest normal number are too rare to occur in
# them.
import pytest
import torch

from openntn import Antenna, AntennaArray, Rural
from openntn.utils import gen_single_sector_topology

LINKS = (("downlink", 2.2e9), ("uplink", 2.0e9), ("downlink", 20.0e9),
         ("uplink", 30.0e9))
LSPS = ("ds", "asd", "asa", "sf", "k_factor", "zsa", "zsd")


@pytest.mark.parametrize("precision", ["single", "double"])
@pytest.mark.parametrize("direction,carrier_frequency", LINKS)
@pytest.mark.parametrize("elevation_angle", [10.0, 20.0])
@pytest.mark.parametrize("los", [True, False])
def test_outputs_finite(precision, direction, carrier_frequency, elevation_angle, los):
    ut_array = Antenna(polarization="single", polarization_type="V",
                       antenna_pattern="38.901", carrier_frequency=carrier_frequency,
                       precision=precision)
    bs_array = AntennaArray(num_rows=1, num_cols=4, polarization="dual",
                            polarization_type="VH", antenna_pattern="38.901",
                            carrier_frequency=carrier_frequency, precision=precision)
    model = Rural(carrier_frequency=carrier_frequency, ut_array=ut_array,
                  bs_array=bs_array, direction=direction,
                  elevation_angle=elevation_angle, precision=precision)
    topology = gen_single_sector_topology(batch_size=16, num_ut=16, scenario="rur",
                                          elevation_angle=elevation_angle,
                                          bs_height=600e3, precision=precision)
    model.set_topology(*topology, los=los)
    a, tau = model(4, 30e3)
    outputs = {"a": torch.view_as_real(a), "tau": tau}
    outputs.update({name: getattr(model._lsp, name) for name in LSPS})
    not_finite = sorted(name for name, value in outputs.items()
                        if not bool(torch.isfinite(value).all()))
    assert not not_finite, f"not finite: {', '.join(not_finite)}"
