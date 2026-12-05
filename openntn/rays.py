#
# SPDX-FileCopyrightText: Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Modified by the Dept. of Communications Engineering of the University of Bremen.
# The code is based on implementations provided by the NVIDIA CORPORATION & AFFILIATES
# in Sionna.
#
"""
Class for sampling rays following 3GPP TR38.811 specifications and giving a
channel simulation scenario and LSPs. The process is defined mainly in Section 6
and especially 6.5 of 3GPP TR38.811. The process is based on 3GPP TR38.901, with
TR38.811 serving mainly as an extension.
"""

from typing import TYPE_CHECKING

import torch

from sionna.phy.object import Object
from sionna.phy.channel.utils import deg_2_rad, wrap_angle_0_360
from sionna.phy.utils import normal, rand, randint

if TYPE_CHECKING:
    from .lsp import LSP

__all__ = ["Rays", "RaysGenerator"]


class Rays:
    # pylint: disable=line-too-long
    r"""
    Class for conveniently storing rays

    Parameters
    -----------

    delays : [batch size, number of BSs, number of UTs, number of clusters], `torch.float`
        Paths delays [s]

    powers : [batch size, number of BSs, number of UTs, number of clusters], `torch.float`
        Normalized path powers

    aoa : (batch size, number of BSs, number of UTs, number of clusters, number of rays], `torch.float`
        Azimuth angles of arrival [radian]

    aod : [batch size, number of BSs, number of UTs, number of clusters, number of rays], `torch.float`
        Azimuth angles of departure [radian]

    zoa : [batch size, number of BSs, number of UTs, number of clusters, number of rays], `torch.float`
        Zenith angles of arrival [radian]

    zod : [batch size, number of BSs, number of UTs, number of clusters, number of rays], `torch.float`
        Zenith angles of departure [radian]

    xpr [batch size, number of BSs, number of UTs, number of clusters, number of rays], `torch.float`
        Coss-polarization power ratios.

    strongest_cluster_indices : [batch size, number of BSs, number of UTs, 2], `torch.int64` or `None`
        Indices of the two strongest clusters, whose rays are coupled within the
        sub-clusters of TR 38.901 Table 7.5-5 and which step 11 splits into
        sub-clusters. If `None`, step 11 selects the two clusters with the largest
        powers. Defaults to `None`.
    """

    def __init__(self, delays, powers, aoa, aod, zoa, zod, xpr,
                 strongest_cluster_indices=None):
        self.delays = delays
        self.powers = powers
        self.aoa = aoa
        self.aod = aod
        self.zoa = zoa
        self.zod = zod
        self.xpr = xpr
        self.strongest_cluster_indices = strongest_cluster_indices


class RaysGenerator(Object):
    """
    Sample rays according to a given channel scenario and large scale
    parameters (LSP).

    This class implements steps 6 to 9 from the TR 38.901 specifications,
    (section 7.5).

    Note that a global scenario is set for the entire batches when instantiating
    this class (DenseUrban, Urban, SubUrban, or Rural). However, each UT-BS link can
    have its specific state (LoS or NLoS; the models accept outdoor UTs only).

    The batch size is set by the ``scenario`` given as argument when
    constructing the class.

    Parameters
    ----------
    scenario : :class:`~openntn.SystemLevelScenario`
        Scenario used to generate LSPs

    Input
    -----
    lsp : :class:`~openntn.LSP`
        LSPs samples

    Output
    ------
    rays : :class:`~openntn.Rays`
        Rays samples
    """

    def __init__(self, scenario):
        super().__init__(precision=scenario.precision, device=scenario.device)

        # Scenario
        self._scenario = scenario

        # For AoA, AoD, ZoA, and ZoD, offset to add to cluster angles to get ray
        # angles. This is hardcoded from table 7.5-3 for 3GPP 38.901
        # specification.
        # Register as buffer for CUDAGraph compatibility
        self.register_buffer("_ray_offsets", torch.tensor(
            [
                0.0447, -0.0447,
                0.1413, -0.1413,
                0.2492, -0.2492,
                0.3715, -0.3715,
                0.5129, -0.5129,
                0.6797, -0.6797,
                0.8844, -0.8844,
                1.1481, -1.1481,
                1.5195, -1.5195,
                2.1551, -2.1551,
            ],
            dtype=self.dtype,
            device=self.device,
        ))

        # Rays of the sub-clusters R1, R2 and R3 of the two strongest clusters,
        # TR 38.901 V16.1.0, Table 7.5-5 (rays 1 to 20 as indices 0 to 19)
        self.register_buffer("_subcluster_1_indices", torch.tensor(
            [0, 1, 2, 3, 4, 5, 6, 7, 18, 19], dtype=torch.int64, device=self.device))
        self.register_buffer("_subcluster_2_indices", torch.tensor(
            [8, 9, 10, 11, 16, 17], dtype=torch.int64, device=self.device))
        self.register_buffer("_subcluster_3_indices", torch.tensor(
            [12, 13, 14, 15], dtype=torch.int64, device=self.device))

    #########################################
    # Public methods and properties
    #########################################

    def __call__(self, lsp: "LSP") -> Rays:
        # Sample cluster delays
        delays, delays_unscaled = self._cluster_delays(lsp.ds, lsp.k_factor)

        # Sample cluster powers
        powers, powers_for_angles_gen = self._cluster_powers(lsp.ds,
                                            lsp.k_factor, delays_unscaled)

        # Sample AoA
        aoa = self._azimuth_angles_of_arrival(lsp.asa, lsp.k_factor,
                                                powers_for_angles_gen)

        # Sample AoD
        aod = self._azimuth_angles_of_departure(lsp.asd, lsp.k_factor,
                                                powers_for_angles_gen)

        # Sample ZoA
        zoa = self._zenith_angles_of_arrival(lsp.zsa, lsp.k_factor,
                                                powers_for_angles_gen)

        # Sample ZoD
        zod = self._zenith_angles_of_departure(lsp.zsd, lsp.k_factor,
                                                powers_for_angles_gen)

        # XPRs
        xpr = self._cross_polarization_power_ratios()

        # Random coupling. The rays of the two strongest clusters, by the powers
        # of eq. (7.5-6) after the cluster elimination, are coupled within the
        # sub-clusters of Table 7.5-5 (TR 38.901 V16.1.0, clause 7.5, step 8);
        # step 11 splits the same two clusters.
        strongest_cluster_indices = torch.topk(
            powers, k=min(2, powers.shape[-1]), dim=-1).indices
        aoa, aod, zoa, zod = self._random_coupling(aoa, aod, zoa, zod,
                                                   strongest_cluster_indices)

        # Convert angles of arrival and departure from degree to radian
        aoa = deg_2_rad(aoa)
        aod = deg_2_rad(aod)
        zoa = deg_2_rad(zoa)
        zod = deg_2_rad(zod)

        # Storing and returning rays
        rays = Rays(delays = delays,
                    powers = powers,
                    aoa    = aoa,
                    aod    = aod,
                    zoa    = zoa,
                    zod    = zod,
                    xpr    = xpr,
                    strongest_cluster_indices = strongest_cluster_indices)

        return rays

    def topology_updated_callback(self):
        """
        Updates internal quantities. Must be called at every update of the
        scenario that changes the state of UTs or their locations.

        Input
        ------
        None

        Output
        ------
        None
        """
        self._compute_clusters_mask()

    ########################################
    # Internal utility methods
    ########################################

    def _compute_clusters_mask(self):
        """
        Given a scenario (DenseUrban, Urban, SubUrban, or Rural), the number of clusters
        is different for different state of UT-BS links (LoS, NLoS, indoor).

        Because we use tensors with predefined dimension size (not ragged), the
        cluster dimension is always set to the maximum number of clusters the
        scenario requires. A mask is then used to discard not required tensors,
        depending on the state of each UT-BS link.

        This function computes and stores this mask of size
        [batch size, number of BSs, number of UTs, maximum number of cluster]
        where an element equals 0 if the cluster is used, 1 otherwise.
        """

        scenario = self._scenario
        num_clusters_los = int(scenario.num_clusters_los)
        num_clusters_nlos = int(scenario.num_clusters_nlos)
        #Currently their are no O2i cases. However, in future implementations including HAPS that may change.
        #Thus, we set the number of O2I clusters here to 0 and replace it with a meaningful implementation in the future
        num_clusters_o2i = num_clusters_nlos - num_clusters_nlos
        num_clusters_max = max(num_clusters_los, num_clusters_nlos,
            num_clusters_o2i)
        num_clusters_max = max(num_clusters_los, num_clusters_nlos)

        # Initialize an empty mask
        mask = torch.zeros(
            scenario.batch_size,
            scenario.num_bs,
            scenario.num_ut,
            num_clusters_max,
            dtype=self.dtype,
            device=self.device,
        )

        # Indoor mask
        # Despite the indoor state currently not being supported, the code remains for future developments
        mask_indoor = torch.cat(
            [
                torch.zeros(num_clusters_o2i, dtype=self.dtype, device=self.device),
                torch.ones(
                    num_clusters_max - num_clusters_o2i,
                    dtype=self.dtype,
                    device=self.device,
                ),
            ],
            dim=0,
        ).reshape(1, 1, 1, num_clusters_max)

        indoor = scenario.indoor.unsqueeze(1)  # Broadcasting with BS
        o2i_slice_mask = indoor.to(self.dtype).unsqueeze(3)
        mask = mask + o2i_slice_mask * mask_indoor

        # LoS
        mask_los = torch.cat(
            [
                torch.zeros(num_clusters_los, dtype=self.dtype, device=self.device),
                torch.ones(
                    num_clusters_max - num_clusters_los,
                    dtype=self.dtype,
                    device=self.device,
                ),
            ],
            dim=0,
        ).reshape(1, 1, 1, num_clusters_max)

        los_slice_mask = scenario.los.to(self.dtype).unsqueeze(3)
        mask = mask + los_slice_mask * mask_los

        # NLoS
        mask_nlos = torch.cat(
            [
                torch.zeros(num_clusters_nlos, dtype=self.dtype, device=self.device),
                torch.ones(
                    num_clusters_max - num_clusters_nlos,
                    dtype=self.dtype,
                    device=self.device,
                ),
            ],
            dim=0,
        ).reshape(1, 1, 1, num_clusters_max)

        nlos_slice_mask = (~scenario.los) & (~indoor)
        #nlos_slice_mask = ~scenario.los
        nlos_slice_mask = nlos_slice_mask.to(self.dtype).unsqueeze(3)
        mask = mask + nlos_slice_mask * mask_nlos

        # Save the mask
        self._update_buffer("_cluster_mask", mask)

    def _update_buffer(self, name: str, value: torch.Tensor) -> None:
        r"""Stores a tensor derived from the topology as the buffer ``name``

        The value is copied into the existing buffer when its shape stays the same and
        neither of the two requires gradients, so that the address of the buffer stays
        the same across topologies of the same shapes, as CUDA graphs need; otherwise it
        is registered anew, since copying into a buffer that carries the graph of an
        earlier call would chain the graphs of the two calls. The rule of
        ``LSPGenerator._update_buffer`` and ``SystemLevelScenario._update_attr``.

        :param name: Name of the buffer

        :param value: Value to store

        :output: `None`
        """
        existing = getattr(self, name, None)
        if (existing is not None and name in self._buffers and existing.shape == value.shape
                and not value.requires_grad and not existing.requires_grad):
            existing.copy_(value)
        else:
            if hasattr(self, name) and name not in self._buffers:
                delattr(self, name)
            self.register_buffer(name, value)

    def _cluster_delays(self, delay_spread, rician_k_factor):
        # pylint: disable=line-too-long
        """
        Generate cluster delays.
        See step 5 of section 7.5 from TR 38.901 specification.

        Input
        ------
        delay_spread : [batch size, num of BSs, num of UTs], torch.float
            RMS delay spread of each BS-UT link.

        rician_k_factor : [batch size, num of BSs, num of UTs], torch.float
            Rician K-factor of each BS-UT link. Used only for LoS links.

        Output
        -------
        delays : [batch size, num of BSs, num of UTs, maximum number of clusters], torch.float
            Path delays [s]

        unscaled_delays [batch size, num of BSs, num of UTs, maximum number of clusters], torch.float
            Unscaled path delays [s]
        """

        scenario = self._scenario

        batch_size = scenario.batch_size
        num_bs = scenario.num_bs
        num_ut = scenario.num_ut

        num_clusters_max = scenario.num_clusters_max

        # Getting scaling parameter according to each BS-UT link scenario
        delay_scaling_parameter = scenario.get_param("rTau").unsqueeze(3)

        # Generating random cluster delays. X_n of TR 38.901 eq. (7.5-1) is uniform on
        # (0, 1); here it lies in [1e-6, 1), which keeps ln X_n finite. The guard acts with
        # the probability 1e-6 per cluster: it cuts the unscaled delay at
        # -ln(1e-6) r_tau DS = 13.8 r_tau DS
        delay_spread = delay_spread.unsqueeze(3)
        x = (
            rand(
                (batch_size, num_bs, num_ut, num_clusters_max),
                dtype=self.dtype,
                device=self.device,
                generator=self.torch_rng,
            )
            * (1.0 - 1e-6)
            + 1e-6
        )

        # Moving to linear domain
        unscaled_delays = -delay_scaling_parameter * delay_spread * torch.log(x)

        # Forcing the cluster that should not exist to huge delays (1s)
        unscaled_delays = (unscaled_delays * (1.0 - self._cluster_mask)
            + self._cluster_mask)

        # Normalizing and sorting the delays
        unscaled_delays = unscaled_delays - unscaled_delays.min(dim=3, keepdim=True).values
        unscaled_delays = unscaled_delays.sort(dim=3).values

        # Additional scaling applied to LoS links
        rician_k_factor_db = 10.0 * torch.log10(rician_k_factor)  # to dB
        scaling_factor = (
            0.7705
            - 0.0433 * rician_k_factor_db
            + 0.0002 * rician_k_factor_db.square()
            + 0.000017 * rician_k_factor_db.pow(3.0)
        ).unsqueeze(3)
        delays = torch.where(
            scenario.los.unsqueeze(3),
            unscaled_delays / scaling_factor,
            unscaled_delays,
        )

        return delays, unscaled_delays

    def _cluster_powers(self, delay_spread, rician_k_factor, unscaled_delays):
        # pylint: disable=line-too-long
        """
        Generate cluster powers.
        See step 6 of section 7.5 from TR 38.901 specification.

        Input
        ------
        delay_spread : [batch size, num of BSs, num of UTs], torch.float
            RMS delay spread of each BS-UT link.

        rician_k_factor : [batch size, num of BSs, num of UTs], torch.float
            Rician K-factor of each BS-UT link. Used only for LoS links.

        unscaled_delays [batch size, num of BSs, num of UTs, maximum number of clusters], torch.float
            Unscaled path delays [s]. Required to compute the path powers.

        Output
        -------
        powers : [batch size, num of BSs, num of UTs, maximum number of clusters], torch.float
            Normalized path powers
        """

        scenario = self._scenario

        batch_size = scenario.batch_size
        num_bs = scenario.num_bs
        num_ut = scenario.num_ut

        num_clusters_max = scenario.num_clusters_max

        delay_scaling_parameter = scenario.get_param("rTau")
        cluster_shadowing_std_db = scenario.get_param("zeta")
        delay_spread = delay_spread.unsqueeze(3)
        cluster_shadowing_std_db = cluster_shadowing_std_db.unsqueeze(3)
        delay_scaling_parameter = delay_scaling_parameter.unsqueeze(3)

        # Generate unnormalized cluster powers
        z = (
            normal(
                (batch_size, num_bs, num_ut, num_clusters_max),
                dtype=self.dtype,
                device=self.device,
                generator=self.torch_rng,
            )
            * cluster_shadowing_std_db
        )

        # Moving to linear domain
        powers_unnormalized = torch.exp(
            -unscaled_delays
            * (delay_scaling_parameter - 1.0)
            / (delay_scaling_parameter * delay_spread)
        ) * torch.pow(torch.tensor(10.0, dtype=self.dtype, device=self.device), -z / 10.0)

        # Force the power of unused cluster to zero
        powers_unnormalized = powers_unnormalized * (1.0 - self._cluster_mask)

        # Normalizing cluster powers
        powers = powers_unnormalized / powers_unnormalized.sum(dim=3, keepdim=True)

        # Remove clusters with less than -25 dB power compared to the maximum
        # cluster power (TR 38.901 step 6), on the powers of eq. (7.5-6) for LoS
        # and NLoS links, as in Sionna 2.2.0. Removed clusters get zero power and
        # the tensor shapes stay fixed; the powers are not renormalized.
        power_threshold = (
            powers.max(dim=3, keepdim=True).values
            * torch.pow(torch.tensor(10.0, dtype=self.dtype, device=self.device), -2.5)
        )
        cluster_keep_mask = (
            (powers >= power_threshold)
            & (self._cluster_mask == 0.0)
        ).to(self.dtype)
        powers = powers * cluster_keep_mask

        # Additional specular component for LoS
        rician_k_factor = rician_k_factor.unsqueeze(3)
        p_nlos_scaling = 1.0 / (rician_k_factor + 1.0)
        p_1_los = rician_k_factor * p_nlos_scaling
        powers_1 = p_nlos_scaling * powers[:, :, :, :1] + p_1_los
        powers_n = p_nlos_scaling * powers[:, :, :, 1:]
        powers_for_angles_gen = torch.where(
            scenario.los.unsqueeze(3),
            torch.cat([powers_1, powers_n], dim=3),
            powers,
        )

        return powers, powers_for_angles_gen

    def _azimuth_angles(self, azimuth_spread, rician_k_factor, cluster_powers,
                        angle_type):
        # pylint: disable=line-too-long
        """
        Generate departure or arrival azimuth angles (degrees).
        See step 7 of section 7.5 from TR 38.901 specification.

        Input
        ------
        azimuth_spread : [batch size, num of BSs, num of UTs], torch.float
            Angle spread, (ASD or ASA) depending on ``angle_type`` [deg]

        rician_k_factor : [batch size, num of BSs, num of UTs], torch.float
            Rician K-factor of each BS-UT link. Used only for LoS links.

        cluster_powers : [batch size, num of BSs, num of UTs, maximum number of clusters], torch.float
            Normalized path powers

        angle_type : str
            Type of angle to compute. Must be 'aoa' or 'aod'.

        Output
        -------
        azimuth_angles : [batch size, num of BSs, num of UTs, maximum number of clusters, number of rays], torch.float
            Paths azimuth angles wrapped within (-180, 180) [degree]. Either the AoA or AoD depending on ``angle_type``.
        """

        scenario = self._scenario

        batch_size = scenario.batch_size
        num_bs = scenario.num_bs
        num_ut = scenario.num_ut

        num_clusters_max = scenario.num_clusters_max

        azimuth_spread = azimuth_spread.unsqueeze(3)

        # Loading the angle spread
        if angle_type == 'aod':
            azimuth_angles_los = scenario.los_aod
            cluster_angle_spread = scenario.get_param('cASD')
            # For a satellite the departure spread ASD is 0: the scenario applies NOTE 8
            # of TR 38.811 V15.4.0, Tables 6.7.2-1a to 6.7.2-8b (get_param); the
            # satellite is the departure end of the generated rays in both directions

        else:
            azimuth_angles_los = scenario.los_aoa
            cluster_angle_spread = scenario.get_param('cASA')
        # Adding cluster dimension for broadcasting
        azimuth_angles_los = azimuth_angles_los.unsqueeze(3)
        cluster_angle_spread = cluster_angle_spread.unsqueeze(3).unsqueeze(4)

        # Compute C-phi constant
        rician_k_factor = rician_k_factor.unsqueeze(3)
        rician_k_factor_db = 10.0 * torch.log10(rician_k_factor)  # to dB
        c_phi_nlos = scenario.get_param("CPhiNLoS").unsqueeze(3)
        c_phi_los = c_phi_nlos * (
            1.1035
            - 0.028 * rician_k_factor_db
            - 0.002 * rician_k_factor_db.square()
            + 0.0001 * rician_k_factor_db.pow(3.0)
        )
        c_phi = torch.where(scenario.los.unsqueeze(3), c_phi_los, c_phi_nlos)

        # Inverse Gaussian function
        z = cluster_powers / cluster_powers.max(dim=3, keepdim=True).values
        z = z.clamp(1e-6, 1.0)
        azimuth_angles_prime = (2.0 * azimuth_spread / 1.4) * (
            torch.sqrt(-torch.log(z)) / c_phi
        )

        # Introducing random variation. X_n is drawn per link, as the other
        # random variables of step 7 (TR 38.901 V16.1.0, clause 7.5).
        random_sign = randint(
            0,
            2,
            (batch_size, num_bs, num_ut, num_clusters_max),
            dtype=torch.int32,
            device=self.device,
            generator=self.torch_rng,
        )
        random_sign = (2 * random_sign - 1).to(self.dtype)
        random_comp = (
            normal(
                (batch_size, num_bs, num_ut, num_clusters_max),
                dtype=self.dtype,
                device=self.device,
                generator=self.torch_rng,
            )
            * azimuth_spread
            / 7.0
        )
        azimuth_angles = (random_sign * azimuth_angles_prime + random_comp
            + azimuth_angles_los)
        azimuth_angles = azimuth_angles - torch.where(
            scenario.los.unsqueeze(3),
            random_sign[:, :, :, :1] * azimuth_angles_prime[:, :, :, :1]
            + random_comp[:, :, :, :1],
            torch.zeros(1, dtype=self.dtype, device=self.device),
        )

        # Add offset angles to cluster angles to get the ray angles
        ray_offsets = self._ray_offsets[:scenario.rays_per_cluster]
        # Add dimensions for batch size, num bs, num ut, num clusters
        ray_offsets = ray_offsets.reshape(1, 1, 1, 1, scenario.rays_per_cluster)
        # Rays angles
        azimuth_angles = azimuth_angles.unsqueeze(4)
        azimuth_angles = azimuth_angles + cluster_angle_spread * ray_offsets

        # Wrapping to (-180, 180)
        azimuth_angles = wrap_angle_0_360(azimuth_angles)
        azimuth_angles = torch.where(azimuth_angles > 180.0,
            azimuth_angles - 360.0, azimuth_angles)

        return azimuth_angles

    def _azimuth_angles_of_arrival(self, azimuth_spread_arrival,
                                   rician_k_factor, cluster_powers):
        # pylint: disable=line-too-long
        """
        Compute the azimuth angle of arrival (AoA)
        See step 7 of section 7.5 from TR 38.901 specification.

        Input
        ------
        azimuth_spread_arrival : [batch size, num of BSs, num of UTs], torch.float
            Azimuth angle spread of arrival (ASA) [deg]

        rician_k_factor : [batch size, num of BSs, num of UTs], torch.float
            Rician K-factor of each BS-UT link. Used only for LoS links.

        cluster_powers : [batch size, num of BSs, num of UTs, maximum number of clusters], torch.float
            Normalized path powers

        Output
        -------
        aoa : [batch size, num of BSs, num of UTs, maximum number of clusters, number of rays], torch.float
            Paths azimuth angles of arrival (AoA) wrapped within (-180,180) [degree]
        """
        return self._azimuth_angles(azimuth_spread_arrival,
                                    rician_k_factor, cluster_powers, 'aoa')

    def _azimuth_angles_of_departure(self, azimuth_spread_departure,
                                     rician_k_factor, cluster_powers):
        # pylint: disable=line-too-long
        """
        Compute the azimuth angle of departure (AoD)
        See step 7 of section 7.5 from TR 38.901 specification.

        Input
        ------
        azimuth_spread_departure : [batch size, num of BSs, num of UTs], torch.float
            Azimuth angle spread of departure (ASD) [deg]

        rician_k_factor : [batch size, num of BSs, num of UTs], torch.float
            Rician K-factor of each BS-UT link. Used only for LoS links.

        cluster_powers : [batch size, num of BSs, num of UTs, maximum number of clusters], torch.float
            Normalized path powers

        Output
        -------
        aod : [batch size, num of BSs, num of UTs, maximum number of clusters, number of rays], torch.float
            Paths azimuth angles of departure (AoD) wrapped within (-180,180) [degree]
        """
        return self._azimuth_angles(azimuth_spread_departure,
                                    rician_k_factor, cluster_powers, 'aod')

    def _zenith_angles(self, zenith_spread, rician_k_factor, cluster_powers,
                       angle_type):
        # pylint: disable=line-too-long
        """
        Generate departure or arrival zenith angles (degrees).
        See step 7 of section 7.5 from TR 38.901 specification.

        Input
        ------
        zenith_spread : [batch size, num of BSs, num of UTs], torch.float
            Angle spread, (ZSD or ZSA) depending on ``angle_type`` [deg]

        rician_k_factor : [batch size, num of BSs, num of UTs], torch.float
            Rician K-factor of each BS-UT link. Used only for LoS links.

        cluster_powers : [batch size, num of BSs, num of UTs, maximum number of clusters], torch.float
            Normalized path powers

        angle_type : str
            Type of angle to compute. Must be 'zoa' or 'zod'.

        Output
        -------
        zenith_angles : [batch size, num of BSs, num of UTs, maximum number of clusters, number of rays], torch.float
            Paths zenith angles wrapped within (0,180) [degree]. Either the ZoA or ZoD depending on ``angle_type``.
        """

        scenario = self._scenario

        batch_size = scenario.batch_size
        num_bs = scenario.num_bs
        num_ut = scenario.num_ut

        # Tensors giving UTs states
        los = scenario.los
        indoor_uts = scenario.indoor.unsqueeze(1)
        los_uts = los & (~indoor_uts)
        nlos_uts = (~los) & (~indoor_uts)

        num_clusters_max = scenario.num_clusters_max

        # Adding cluster dimension for broadcasting
        zenith_spread = zenith_spread.unsqueeze(3)
        rician_k_factor = rician_k_factor.unsqueeze(3)
        indoor_uts = indoor_uts.unsqueeze(3)
        los_uts = los_uts.unsqueeze(3)
        nlos_uts = nlos_uts.unsqueeze(3)

        # Loading angle spread
        if angle_type == 'zod':
            zenith_angles_los = scenario.los_zod
            cluster_angle_spread = (3.0 / 8.0) * torch.pow(
                torch.tensor(10.0, dtype=self.dtype, device=self.device),
                scenario.lsp_log_mean[:, :, :, 6],
            )
            # For a satellite the departure spread ZSD and, with mu_lgZSD = -inf, the
            # intra-cluster spread (3/8) 10^mu_lgZSD of TR 38.901 V16.1.0, eq. (7.5-20),
            # are 0 (NOTE 8 of TR 38.811 V15.4.0, applied by the scenario in get_param)
        else:
            cluster_angle_spread = scenario.get_param('cZSA')
            zenith_angles_los = scenario.los_zoa
        zod_offset = scenario.zod_offset
        # Adding cluster dimension for broadcasting
        zod_offset = zod_offset.unsqueeze(3)
        zenith_angles_los = zenith_angles_los.unsqueeze(3)
        cluster_angle_spread = cluster_angle_spread.unsqueeze(3)

        # Compute the C_theta
        rician_k_factor_db = 10.0 * torch.log10(rician_k_factor)  # to dB
        c_theta_nlos = scenario.get_param("CThetaNLoS").unsqueeze(3)
        c_theta_los = c_theta_nlos * (
            1.3086
            + 0.0339 * rician_k_factor_db
            - 0.0077 * rician_k_factor_db.square()
            + 0.0002 * rician_k_factor_db.pow(3.0)
        )
        c_theta = torch.where(los_uts, c_theta_los, c_theta_nlos)

        # Inverse Laplacian function
        z = cluster_powers / cluster_powers.max(dim=3, keepdim=True).values
        z = z.clamp(1e-6, 1.0)
        zenith_angles_prime = -zenith_spread * torch.log(z) / c_theta

        # Random component. X_n is drawn per link, as the other random variables
        # of step 7 (TR 38.901 V16.1.0, clause 7.5).
        random_sign = randint(
            0,
            2,
            (batch_size, num_bs, num_ut, num_clusters_max),
            dtype=torch.int32,
            device=self.device,
            generator=self.torch_rng,
        )
        random_sign = (2 * random_sign - 1).to(self.dtype)
        random_comp = (
            normal(
                (batch_size, num_bs, num_ut, num_clusters_max),
                dtype=self.dtype,
                device=self.device,
                generator=self.torch_rng,
            )
            * zenith_spread
            / 7.0
        )

        # The center cluster angles depend on the UT scenario
        zenith_angles = random_sign * zenith_angles_prime + random_comp
        los_additional_comp = -(
            random_sign[:, :, :, :1] * zenith_angles_prime[:, :, :, :1]
            + random_comp[:, :, :, :1]
            - zenith_angles_los
        )
        if angle_type == 'zod':
            additional_comp = torch.where(
                los_uts, los_additional_comp, zenith_angles_los + zod_offset
            )
        else:
            additional_comp = torch.where(
                los_uts,
                los_additional_comp,
                torch.zeros(1, dtype=self.dtype, device=self.device),
            )
            additional_comp = torch.where(nlos_uts, zenith_angles_los,
                additional_comp)
            additional_comp = torch.where(
                indoor_uts,
                torch.tensor(90.0, dtype=self.dtype, device=self.device),
                additional_comp,
            )
        zenith_angles = zenith_angles + additional_comp

        # Generating rays for every cluster
        # Add offset angles to cluster angles to get the ray angles
        ray_offsets = self._ray_offsets[:scenario.rays_per_cluster]
        # # Add dimensions for batch size, num bs, num ut, num clusters
        ray_offsets = ray_offsets.reshape(1, 1, 1, 1, scenario.rays_per_cluster)
        # Adding ray dimension for broadcasting
        zenith_angles = zenith_angles.unsqueeze(4)
        cluster_angle_spread = cluster_angle_spread.unsqueeze(4)
        zenith_angles = zenith_angles + cluster_angle_spread * ray_offsets

        # Wrapping to (0, 180)
        zenith_angles = wrap_angle_0_360(zenith_angles)
        zenith_angles = torch.where(zenith_angles > 180.0,
            360.0 - zenith_angles, zenith_angles)

        return zenith_angles

    def _zenith_angles_of_arrival(self, zenith_spread_arrival, rician_k_factor,
        cluster_powers):
        # pylint: disable=line-too-long
        """
        Compute the zenith angle of arrival (ZoA)
        See step 7 of section 7.5 from TR 38.901 specification.

        Input
        ------
        zenith_spread_arrival : [batch size, num of BSs, num of UTs], torch.float
            Zenith angle spread of arrival (ZSA) [deg]

        rician_k_factor : [batch size, num of BSs, num of UTs], torch.float
            Rician K-factor of each BS-UT link. Used only for LoS links.

        cluster_powers : [batch size, num of BSs, num of UTs, maximum number of clusters], torch.float
            Normalized path powers

        Output
        -------
        zoa : [batch size, num of BSs, num of UTs, maximum number of clusters, number of rays], torch.float
            Paths zenith angles of arrival (ZoA) wrapped within (0,180) [degree]
        """
        return self._zenith_angles(zenith_spread_arrival, rician_k_factor,
                                   cluster_powers, 'zoa')

    def _zenith_angles_of_departure(self, zenith_spread_departure,
                                    rician_k_factor, cluster_powers):
        # pylint: disable=line-too-long
        """
        Compute the zenith angle of departure (ZoD)
        See step 7 of section 7.5 from TR 38.901 specification.

        Input
        ------
        zenith_spread_departure : [batch size, num of BSs, num of UTs], torch.float
            Zenith angle spread of departure (ZSD) [deg]

        rician_k_factor : [batch size, num of BSs, num of UTs], torch.float
            Rician K-factor of each BS-UT link. Used only for LoS links.

        cluster_powers : [batch size, num of BSs, num of UTs, maximum number of clusters], torch.float
            Normalized path powers

        Output
        -------
        zod : [batch size, num of BSs, num of UTs, maximum number of clusters, number of rays], torch.float
            Paths zenith angles of departure (ZoD) wrapped within (0,180) [degree]
        """
        return self._zenith_angles(zenith_spread_departure, rician_k_factor,
                                   cluster_powers, 'zod')

    def _shuffle_angles(self, angles, strongest_cluster_indices=None):
        # pylint: disable=line-too-long
        """
        Randomly shuffle a tensor carrying azimuth/zenith angles
        of arrival/departure.

        Input
        ------
        angles : [batch size, num of BSs, num of UTs, maximum number of clusters, number of rays], torch.float
            Angles to shuffle

        strongest_cluster_indices : [batch size, num of BSs, num of UTs, 2], torch.int64 or `None`
            Indices of the two strongest clusters, whose rays are shuffled within
            the sub-clusters of Table 7.5-5. If `None`, the rays of every cluster
            are shuffled across the whole cluster.

        Output
        -------
        shuffled_angles : [batch size, num of BSs, num of UTs, maximum number of clusters, number of rays], torch.float
            Shuffled ``angles``
        """

        scenario = self._scenario

        batch_size = scenario.batch_size
        num_bs = scenario.num_bs
        num_ut = scenario.num_ut

        # Create randomly shuffled indices by arg-sorting samples from a random
        # normal distribution, drawn per link: step 8 couples the rays of each
        # BS-UT link (TR 38.901 V16.1.0, clause 7.5)
        random_numbers = normal(
            (batch_size, num_bs, num_ut, scenario.num_clusters_max,
             scenario.rays_per_cluster),
            device=self.device,
            generator=self.torch_rng,
        )
        shuffled_indices = torch.argsort(random_numbers, dim=-1)

        if strongest_cluster_indices is not None:
            # The same random numbers, sorted within each sub-cluster of Table
            # 7.5-5, permute the rays of the two strongest clusters within their
            # sub-clusters
            ray_indices = torch.arange(scenario.rays_per_cluster, dtype=torch.int64,
                                       device=self.device)
            grouped_indices = ray_indices.reshape(
                *([1] * (random_numbers.dim() - 1)), -1
            ).expand_as(random_numbers).clone()
            for group in (self._subcluster_1_indices,
                          self._subcluster_2_indices,
                          self._subcluster_3_indices):
                within_group = torch.argsort(
                    random_numbers.index_select(-1, group), dim=-1)
                grouped_indices[..., group] = group[within_group]
            strongest = torch.zeros_like(random_numbers[..., 0], dtype=torch.bool)
            strongest = strongest.scatter(-1, strongest_cluster_indices, True)
            shuffled_indices = torch.where(strongest.unsqueeze(-1),
                                           grouped_indices, shuffled_indices)

        # Shuffling the angles
        shuffled_angles = torch.gather(angles, dim=4, index=shuffled_indices)
        return shuffled_angles

    def _random_coupling(self, aoa, aod, zoa, zod, strongest_cluster_indices=None):
        # pylint: disable=line-too-long
        """
        Randomly couples the angles within a cluster for both azimuth and
        elevation.

        Step 8 in TR 38.901 specification.

        Input
        ------
        aoa : [batch size, num of BSs, num of UTs, maximum number of clusters, number of rays], torch.float
            Paths azimuth angles of arrival [degree] (AoA)

        aod : [batch size, num of BSs, num of UTs, maximum number of clusters, number of rays], torch.float
            Paths azimuth angles of departure (AoD) [degree]

        zoa : [batch size, num of BSs, num of UTs, maximum number of clusters, number of rays], torch.float
            Paths zenith angles of arrival [degree] (ZoA)

        zod : [batch size, num of BSs, num of UTs, maximum number of clusters, number of rays], torch.float
            Paths zenith angles of departure [degree] (ZoD)

        strongest_cluster_indices : [batch size, num of BSs, num of UTs, 2], torch.int64 or `None`
            Indices of the two strongest clusters, whose rays are coupled within
            the sub-clusters of Table 7.5-5

        Output
        -------
        shuffled_aoa : [batch size, num of BSs, num of UTs, maximum number of clusters, number of rays], torch.float
            Shuffled `aoa`

        shuffled_aod : [batch size, num of BSs, num of UTs, maximum number of clusters, number of rays], torch.float
            Shuffled `aod`

        shuffled_zoa : [batch size, num of BSs, num of UTs, maximum number of clusters, number of rays], torch.float
            Shuffled `zoa`

        shuffled_zod : [batch size, num of BSs, num of UTs, maximum number of clusters, number of rays], torch.float
            Shuffled `zod`
        """
        shuffled_aoa = self._shuffle_angles(aoa, strongest_cluster_indices)
        shuffled_aod = self._shuffle_angles(aod, strongest_cluster_indices)
        shuffled_zoa = self._shuffle_angles(zoa, strongest_cluster_indices)
        shuffled_zod = self._shuffle_angles(zod, strongest_cluster_indices)

        return shuffled_aoa, shuffled_aod, shuffled_zoa, shuffled_zod

    def _cross_polarization_power_ratios(self):
        # pylint: disable=line-too-long
        """
        Generate cross-polarization power ratios.

        Step 9 in TR 38.901 specification.

        Input
        ------
        None

        Output
        -------
        cross_polarization_power_ratios : [batch size, num of BSs, num of UTs, maximum number of clusters, number of rays], torch.float
            Polarization power ratios
        """

        scenario = self._scenario

        batch_size = scenario.batch_size
        num_bs = scenario.num_bs
        num_ut = scenario.num_ut
        num_clusters = scenario.num_clusters_max
        num_rays_per_cluster = scenario.rays_per_cluster

        # Loading XPR mean and standard deviation
        mu_xpr = scenario.get_param("muXPR")
        std_xpr = scenario.get_param("sigmaXPR")
        # Expanding for broadcasting with clusters and rays dims
        mu_xpr = mu_xpr.unsqueeze(3).unsqueeze(4)
        std_xpr = std_xpr.unsqueeze(3).unsqueeze(4)

        # XPR are assumed to follow a log-normal distribution.
        # Generate XPR in log-domain
        x = (
            normal(
                (batch_size, num_bs, num_ut, num_clusters, num_rays_per_cluster),
                dtype=self.dtype,
                device=self.device,
                generator=self.torch_rng,
            )
            * std_xpr
            + mu_xpr
        )
        # To linear domain
        cross_polarization_power_ratios = torch.pow(
            torch.tensor(10.0, dtype=self.dtype, device=self.device), x / 10.0
        )
        return cross_polarization_power_ratios
