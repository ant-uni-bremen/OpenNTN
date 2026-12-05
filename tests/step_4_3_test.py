# SPDX-FileCopyrightText: Copyright (c) 2025 Arbeitsbereich Nachrichtentechnik
# SPDX-License-Identifier: MIT
#
# This file is very huge, as it effectively tests a significant portion of the values in the parametrization tables for all scenarios.
# The order of Large Scale parameters (LSPs) differs from the standard and is: DS ASD ASA SF K ZSA ZSD. This is to keep
# in line with the rest of the Sionna implementation. At the moment the proper distribution of all sampled parameters is evaluated.
# This file only tests the correlation between the LSP, whereas the correct distribution is tested in step_4_lsp_generation_test.py. The standard
# 3GPP TR38.811 uses the value N/A for a few correlations, which is interpreted as 0.0 in this implementation. 
# The spatial correlation is calculated as exp(d*c) for correlated parameters, in which d is the 2d distance and c is the correlation factor, which
# is equal to -1/the value in the corresponding table. 

import json
import os

from openntn import utils   # The code to test
import unittest   # The test framework

import pytest
from openntn import Antenna, AntennaArray, DenseUrban, Rural, SubUrban, Urban
import numpy as np
import torch
import math
#from sionna.utils import matrix_sqrt


# Every test of this file takes about a second or more.
pytestmark = pytest.mark.slow


def create_ut_ant(carrier_frequency):
    ut_ant = Antenna(polarization="single",
                    polarization_type="V",
                    antenna_pattern="38.901",
                    carrier_frequency=carrier_frequency)
    return ut_ant

def create_bs_ant(carrier_frequency):
    bs_ant = AntennaArray(num_rows=1,
                            num_cols=4,
                            polarization="dual",
                            polarization_type="VH",
                            antenna_pattern="38.901",
                            carrier_frequency=carrier_frequency)
    return bs_ant

def square_matrix(mat):
    return torch.matmul(mat,mat.adjoint())


with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "spec_tables",
                       "tr38811_v15.4.0.json"), encoding="ascii") as _f:
    TABLES = json.load(_f)["tables"]
# The parameter tables of the rural scenario per band and link state (True for LOS)
RURAL_TABLES = {("s_band", True): "6.7.2-7a", ("ka_band", True): "6.7.2-7b",
                ("s_band", False): "6.7.2-8a", ("ka_band", False): "6.7.2-8b"}
# The LSPs in the order of the scenario
LSPS = ("DS", "ASD", "ASA", "SF", "K", "ZSA", "ZSD")


def _check_rural_spatial_correlation(direction, carrier_frequency, band):
    # The correlation distances of Tables 6.7.2-7a to 6.7.2-8b, read from the test
    # tables; the rural NLOS tables give that of K as N/A, for which the parameter files
    # hold 1 m, as the other NLOS files. The expected factor is computed as in Test_SUR.
    ut_array = create_ut_ant(carrier_frequency)
    bs_array = create_bs_ant(carrier_frequency)
    for index, elevation_angle in enumerate([10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0,
                                             80.0, 90.0]):
        distances = {}
        for los in (True, False):
            rows = TABLES[RURAL_TABLES[(band, los)]]["rows"]
            values = [rows[f"corr_dist_{lsp}"][index] for lsp in LSPS]
            distances[los] = [1.0 if v == "N/A" else float(v) for v in values]
        channel_model = Rural(carrier_frequency=carrier_frequency,
                              ut_array=ut_array,
                              bs_array=bs_array,
                              direction=direction,
                              elevation_angle=elevation_angle,
                              enable_pathloss=True,
                              enable_shadow_fading=True)
        topology = utils.gen_single_sector_topology(
            batch_size=100, num_ut=100, scenario="rur", elevation_angle=elevation_angle,
            bs_height=600000.0)
        channel_model.set_topology(*topology)
        scenario = channel_model._scenario
        indoor = torch.unsqueeze(scenario.indoor, 1).repeat(1, scenario.num_bs, 1)
        los_ut = scenario.los
        los_pair_bool = torch.logical_and(torch.unsqueeze(los_ut, 3),
                                          torch.unsqueeze(los_ut, 2))
        nlos_ut = torch.logical_and(torch.logical_not(los_ut),
                                    torch.logical_not(indoor))
        nlos_pair_bool = torch.logical_and(torch.unsqueeze(nlos_ut, 3),
                                           torch.unsqueeze(nlos_ut, 2))
        o2i_pair_bool = torch.logical_and(torch.unsqueeze(indoor, 3),
                                          torch.unsqueeze(indoor, 2))
        one = torch.tensor(1.0, dtype=scenario.dtype, device=scenario.device)
        filtering_matrices = []
        distance_scaling_matrices = []
        for k in range(len(LSPS)):
            filtering_matrix = torch.eye(
                scenario.num_ut, scenario.num_ut, dtype=scenario.dtype,
                device=scenario.device).expand(
                scenario.batch_size, scenario.num_bs, scenario.num_ut,
                scenario.num_ut).clone()
            distance_scaling_matrix = torch.where(los_ut, distances[True][k],
                                                  distances[False][k])
            distance_scaling_matrix = torch.unsqueeze(
                distance_scaling_matrix, 3).repeat(1, 1, 1, scenario.num_ut)
            distance_scaling_matrix = -1. / (distance_scaling_matrix + 1e-12)
            filtering_matrix = torch.where(los_pair_bool, one, filtering_matrix)
            filtering_matrix = torch.where(nlos_pair_bool, one, filtering_matrix)
            filtering_matrix = torch.where(o2i_pair_bool, one, filtering_matrix)
            filtering_matrices.append(filtering_matrix)
            distance_scaling_matrices.append(distance_scaling_matrix)
        filtering_matrices = torch.stack(filtering_matrices, dim=2)
        distance_scaling_matrices = torch.stack(distance_scaling_matrices, dim=2)
        ut_dist_2d = torch.unsqueeze(torch.unsqueeze(scenario.matrix_ut_distance_2d, 1),
                                     2)
        spatial_lsp_correlation = (torch.exp(ut_dist_2d * distance_scaling_matrices)
                                   * filtering_matrices)
        spatial_lsp_correlation = torch.linalg.cholesky_ex(spatial_lsp_correlation).L
        difference = (channel_model._lsp_sampler._spatial_lsp_correlation_matrix_sqrt
                      - spatial_lsp_correlation)
        assert torch.all(torch.abs(difference) < 1e-6), (
            f"{direction}, {band}, {elevation_angle} degrees")



class Test_URB(unittest.TestCase):
# Values taken from Table 6.7.2-4a: Channel model parameters for Urban Scenario (NLOS) at S band and 
# Table 6.7.2-3a: Channel model parameters for Urban Scenario (LOS) at S band
    def test_s_band_dl(self):
        
        direction = "downlink"
        scenario = "urb"
        carrier_frequency = 2.2e9
        ut_array = create_ut_ant(carrier_frequency)
        bs_array = create_bs_ant(carrier_frequency)
        num_ut = 100

        DS_los = 30.0
        ASD_los = 18.0
        ASA_los = 15.0
        SF_los = 37.0
        K_los = 12.0
        ZSA_los = 15.0
        ZSD_los = 15.0

        DS_nlos = 40.0
        ASD_nlos = 50.0
        ASA_nlos = 50.0
        SF_nlos = 50.0
        K_nlos = 1.0
        ZSA_nlos = 50.0
        ZSD_nlos = 50.0

        for elevation_angle in [10.0,20.0,30.0,40.0,50.0,60.0,70.0,80.0,90.0]:

            channel_model = Urban(carrier_frequency=carrier_frequency,
                                                ut_array=ut_array,
                                                bs_array=bs_array,
                                                direction=direction,
                                                elevation_angle=elevation_angle,
                                                enable_pathloss=True,
                                                enable_shadow_fading=True)
            
            topology = utils.gen_single_sector_topology(batch_size=100, num_ut=num_ut, scenario=scenario, elevation_angle=elevation_angle, bs_height=600000.0)
            channel_model.set_topology(*topology)
            indoor = torch.unsqueeze(channel_model._scenario.indoor, 1).repeat(
                         1, channel_model._scenario.num_bs, 1)
            # LoS
            los_ut = channel_model._scenario.los
            los_pair_bool = torch.logical_and(torch.unsqueeze(los_ut, 3),
                                        torch.unsqueeze(los_ut, 2))
            # NLoS
            nlos_ut = torch.logical_and(torch.logical_not(channel_model._scenario.los),
                                    torch.logical_not(indoor))
            nlos_pair_bool = torch.logical_and(torch.unsqueeze(nlos_ut, 3),
                                            torch.unsqueeze(nlos_ut, 2))
            # O2I
            o2i_pair_bool = torch.logical_and(torch.unsqueeze(indoor, 3),
                                        torch.unsqueeze(indoor, 2))

            # Stacking the correlation matrix
            # One correlation matrix per LSP
            filtering_matrices = []
            distance_scaling_matrices = []
            for parameter_name in ('corrDistDS', 'corrDistASD', 'corrDistASA',
                'corrDistSF', 'corrDistK', 'corrDistZSA', 'corrDistZSD'):
                
                if parameter_name == 'corrDistDS':
                    parameter_value_los = DS_los
                    parameter_value_nlos = DS_nlos
                elif parameter_name == 'corrDistASD':
                    parameter_value_los = ASD_los
                    parameter_value_nlos = ASD_nlos
                elif parameter_name == 'corrDistASA':
                    parameter_value_los = ASA_los
                    parameter_value_nlos = ASA_nlos
                elif parameter_name == 'corrDistSF':
                    parameter_value_los = SF_los
                    parameter_value_nlos = SF_nlos
                elif parameter_name == 'corrDistK':
                    parameter_value_los = K_los
                    parameter_value_nlos = K_nlos
                elif parameter_name == 'corrDistZSA':
                    parameter_value_los = ZSA_los
                    parameter_value_nlos = ZSA_nlos
                elif parameter_name == 'corrDistZSD':
                    parameter_value_los = ZSD_los
                    parameter_value_nlos = ZSD_nlos

                filtering_matrix = torch.eye(channel_model._scenario.num_ut,
                    channel_model._scenario.num_ut, dtype=channel_model._scenario.dtype,
                    device=channel_model._scenario.device).expand(
                    channel_model._scenario.batch_size, channel_model._scenario.num_bs,
                    channel_model._scenario.num_ut, channel_model._scenario.num_ut).clone()
                
                distance_scaling_matrix = torch.where(channel_model._scenario.los, parameter_value_los,parameter_value_nlos)
                #distance_scaling_matrix = channel_model._scenario.get_param(parameter_name)
                distance_scaling_matrix = torch.unsqueeze(
                    distance_scaling_matrix, 3).repeat(
                    1, 1, 1, channel_model._scenario.num_ut)
    
                epsilon = 1e-12
                distance_scaling_matrix = -1. / (distance_scaling_matrix + epsilon)
                # LoS
                filtering_matrix = torch.where(los_pair_bool,
                    torch.tensor(1.0, dtype=channel_model._scenario.dtype, device=channel_model._scenario.device),
                        filtering_matrix)
                # NLoS
                filtering_matrix = torch.where(nlos_pair_bool,
                    torch.tensor(1.0, dtype=channel_model._scenario.dtype, device=channel_model._scenario.device),
                        filtering_matrix)
                # indoor
                filtering_matrix = torch.where(o2i_pair_bool,
                    torch.tensor(1.0, dtype=channel_model._scenario.dtype, device=channel_model._scenario.device),
                        filtering_matrix)
                # Stacking
                filtering_matrices.append(filtering_matrix)
                distance_scaling_matrices.append(distance_scaling_matrix)
            filtering_matrices = torch.stack(filtering_matrices, dim=2)
            distance_scaling_matrices = torch.stack(distance_scaling_matrices, dim=2)
            ut_dist_2d = channel_model._scenario.matrix_ut_distance_2d
            # Adding a dimension for broadcasting with BS
            ut_dist_2d = torch.unsqueeze(torch.unsqueeze(ut_dist_2d, 1), 2)
            
            spatial_lsp_correlation = (torch.exp(ut_dist_2d*distance_scaling_matrices)*filtering_matrices)  
            spatial_lsp_correlation = torch.linalg.cholesky_ex(spatial_lsp_correlation).L

            difference = channel_model._lsp_sampler._spatial_lsp_correlation_matrix_sqrt - spatial_lsp_correlation

            difference = torch.abs(difference) < 1e-6

            assert torch.all(difference)



    def test_s_band_ul(self):

        direction = "uplink"
        scenario = "urb"
        carrier_frequency = 2.0e9
        ut_array = create_ut_ant(carrier_frequency)
        bs_array = create_bs_ant(carrier_frequency)

        num_ut = 100

        DS_los = 30.0
        ASD_los = 18.0
        ASA_los = 15.0
        SF_los = 37.0
        K_los = 12.0
        ZSA_los = 15.0
        ZSD_los = 15.0

        DS_nlos = 40.0
        ASD_nlos = 50.0
        ASA_nlos = 50.0
        SF_nlos = 50.0
        K_nlos = 1.0
        ZSA_nlos = 50.0
        ZSD_nlos = 50.0

        for elevation_angle in [10.0,20.0,30.0,40.0,50.0,60.0,70.0,80.0,90.0]:

            channel_model = Urban(carrier_frequency=carrier_frequency,
                                                ut_array=ut_array,
                                                bs_array=bs_array,
                                                direction=direction,
                                                elevation_angle=elevation_angle,
                                                enable_pathloss=True,
                                                enable_shadow_fading=True)
            
            topology = utils.gen_single_sector_topology(batch_size=100, num_ut=num_ut, scenario=scenario, elevation_angle=elevation_angle, bs_height=600000.0)
            channel_model.set_topology(*topology)
            indoor = torch.unsqueeze(channel_model._scenario.indoor, 1).repeat(
                         1, channel_model._scenario.num_bs, 1)
            # LoS
            los_ut = channel_model._scenario.los
            los_pair_bool = torch.logical_and(torch.unsqueeze(los_ut, 3),
                                        torch.unsqueeze(los_ut, 2))
            # NLoS
            nlos_ut = torch.logical_and(torch.logical_not(channel_model._scenario.los),
                                    torch.logical_not(indoor))
            nlos_pair_bool = torch.logical_and(torch.unsqueeze(nlos_ut, 3),
                                            torch.unsqueeze(nlos_ut, 2))
            # O2I
            o2i_pair_bool = torch.logical_and(torch.unsqueeze(indoor, 3),
                                        torch.unsqueeze(indoor, 2))

            # Stacking the correlation matrix
            # One correlation matrix per LSP
            filtering_matrices = []
            distance_scaling_matrices = []
            for parameter_name in ('corrDistDS', 'corrDistASD', 'corrDistASA',
                'corrDistSF', 'corrDistK', 'corrDistZSA', 'corrDistZSD'):
                
                if parameter_name == 'corrDistDS':
                    parameter_value_los = DS_los
                    parameter_value_nlos = DS_nlos
                elif parameter_name == 'corrDistASD':
                    parameter_value_los = ASD_los
                    parameter_value_nlos = ASD_nlos
                elif parameter_name == 'corrDistASA':
                    parameter_value_los = ASA_los
                    parameter_value_nlos = ASA_nlos
                elif parameter_name == 'corrDistSF':
                    parameter_value_los = SF_los
                    parameter_value_nlos = SF_nlos
                elif parameter_name == 'corrDistK':
                    parameter_value_los = K_los
                    parameter_value_nlos = K_nlos
                elif parameter_name == 'corrDistZSA':
                    parameter_value_los = ZSA_los
                    parameter_value_nlos = ZSA_nlos
                elif parameter_name == 'corrDistZSD':
                    parameter_value_los = ZSD_los
                    parameter_value_nlos = ZSD_nlos

                filtering_matrix = torch.eye(channel_model._scenario.num_ut,
                    channel_model._scenario.num_ut, dtype=channel_model._scenario.dtype,
                    device=channel_model._scenario.device).expand(
                    channel_model._scenario.batch_size, channel_model._scenario.num_bs,
                    channel_model._scenario.num_ut, channel_model._scenario.num_ut).clone()
                
                distance_scaling_matrix = torch.where(channel_model._scenario.los, parameter_value_los,parameter_value_nlos)
                #distance_scaling_matrix = channel_model._scenario.get_param(parameter_name)
                distance_scaling_matrix = torch.unsqueeze(
                    distance_scaling_matrix, 3).repeat(
                    1, 1, 1, channel_model._scenario.num_ut)
    
                epsilon = 1e-12
                distance_scaling_matrix = -1. / (distance_scaling_matrix + epsilon)
                # LoS
                filtering_matrix = torch.where(los_pair_bool,
                    torch.tensor(1.0, dtype=channel_model._scenario.dtype, device=channel_model._scenario.device),
                        filtering_matrix)
                # NLoS
                filtering_matrix = torch.where(nlos_pair_bool,
                    torch.tensor(1.0, dtype=channel_model._scenario.dtype, device=channel_model._scenario.device),
                        filtering_matrix)
                # indoor
                filtering_matrix = torch.where(o2i_pair_bool,
                    torch.tensor(1.0, dtype=channel_model._scenario.dtype, device=channel_model._scenario.device),
                        filtering_matrix)
                # Stacking
                filtering_matrices.append(filtering_matrix)
                distance_scaling_matrices.append(distance_scaling_matrix)
            filtering_matrices = torch.stack(filtering_matrices, dim=2)
            distance_scaling_matrices = torch.stack(distance_scaling_matrices, dim=2)
            ut_dist_2d = channel_model._scenario.matrix_ut_distance_2d
            # Adding a dimension for broadcasting with BS
            ut_dist_2d = torch.unsqueeze(torch.unsqueeze(ut_dist_2d, 1), 2)
            
            spatial_lsp_correlation = (torch.exp(ut_dist_2d*distance_scaling_matrices)*filtering_matrices)  
            spatial_lsp_correlation = torch.linalg.cholesky_ex(spatial_lsp_correlation).L

            difference = channel_model._lsp_sampler._spatial_lsp_correlation_matrix_sqrt - spatial_lsp_correlation
            difference = torch.abs(difference) < 1e-6

            assert torch.all(difference)



    # Values from tables Table 6.7.2-2b: Channel model parameters for Dense Urban Scenario (NLOS) in Ka band
    # and Table 6.7.2-5b: Channel model parameters for Suburban Scenario (LOS) in Ka band

    def test_ka_band_dl(self):
        direction = "downlink"
        scenario = "urb"
        carrier_frequency = 20.0e9
        ut_array = create_ut_ant(carrier_frequency)
        bs_array = create_bs_ant(carrier_frequency)
        num_ut = 100

        DS_los = 30.0
        ASD_los = 18.0
        ASA_los = 15.0
        SF_los = 37.0
        K_los = 12.0
        ZSA_los = 15.0
        ZSD_los = 15.0

        DS_nlos = 40.0
        ASD_nlos = 50.0
        ASA_nlos = 50.0
        SF_nlos = 50.0
        K_nlos = 1.0
        ZSA_nlos = 50.0
        ZSD_nlos = 50.0

        for elevation_angle in [10.0,20.0,30.0,40.0,50.0,60.0,70.0,80.0,90.0]:

            channel_model = Urban(carrier_frequency=carrier_frequency,
                                                ut_array=ut_array,
                                                bs_array=bs_array,
                                                direction=direction,
                                                elevation_angle=elevation_angle,
                                                enable_pathloss=True,
                                                enable_shadow_fading=True)
            
            topology = utils.gen_single_sector_topology(batch_size=100, num_ut=num_ut, scenario=scenario, elevation_angle=elevation_angle, bs_height=600000.0)
            channel_model.set_topology(*topology)
            indoor = torch.unsqueeze(channel_model._scenario.indoor, 1).repeat(
                         1, channel_model._scenario.num_bs, 1)
            # LoS
            los_ut = channel_model._scenario.los
            los_pair_bool = torch.logical_and(torch.unsqueeze(los_ut, 3),
                                        torch.unsqueeze(los_ut, 2))
            # NLoS
            nlos_ut = torch.logical_and(torch.logical_not(channel_model._scenario.los),
                                    torch.logical_not(indoor))
            nlos_pair_bool = torch.logical_and(torch.unsqueeze(nlos_ut, 3),
                                            torch.unsqueeze(nlos_ut, 2))
            # O2I
            o2i_pair_bool = torch.logical_and(torch.unsqueeze(indoor, 3),
                                        torch.unsqueeze(indoor, 2))

            # Stacking the correlation matrix
            # One correlation matrix per LSP
            filtering_matrices = []
            distance_scaling_matrices = []
            for parameter_name in ('corrDistDS', 'corrDistASD', 'corrDistASA',
                'corrDistSF', 'corrDistK', 'corrDistZSA', 'corrDistZSD'):
                
                if parameter_name == 'corrDistDS':
                    parameter_value_los = DS_los
                    parameter_value_nlos = DS_nlos
                elif parameter_name == 'corrDistASD':
                    parameter_value_los = ASD_los
                    parameter_value_nlos = ASD_nlos
                elif parameter_name == 'corrDistASA':
                    parameter_value_los = ASA_los
                    parameter_value_nlos = ASA_nlos
                elif parameter_name == 'corrDistSF':
                    parameter_value_los = SF_los
                    parameter_value_nlos = SF_nlos
                elif parameter_name == 'corrDistK':
                    parameter_value_los = K_los
                    parameter_value_nlos = K_nlos
                elif parameter_name == 'corrDistZSA':
                    parameter_value_los = ZSA_los
                    parameter_value_nlos = ZSA_nlos
                elif parameter_name == 'corrDistZSD':
                    parameter_value_los = ZSD_los
                    parameter_value_nlos = ZSD_nlos

                filtering_matrix = torch.eye(channel_model._scenario.num_ut,
                    channel_model._scenario.num_ut, dtype=channel_model._scenario.dtype,
                    device=channel_model._scenario.device).expand(
                    channel_model._scenario.batch_size, channel_model._scenario.num_bs,
                    channel_model._scenario.num_ut, channel_model._scenario.num_ut).clone()
                
                distance_scaling_matrix = torch.where(channel_model._scenario.los, parameter_value_los,parameter_value_nlos)
                #distance_scaling_matrix = channel_model._scenario.get_param(parameter_name)
                distance_scaling_matrix = torch.unsqueeze(
                    distance_scaling_matrix, 3).repeat(
                    1, 1, 1, channel_model._scenario.num_ut)
    
                epsilon = 1e-12
                distance_scaling_matrix = -1. / (distance_scaling_matrix + epsilon)
                # LoS
                filtering_matrix = torch.where(los_pair_bool,
                    torch.tensor(1.0, dtype=channel_model._scenario.dtype, device=channel_model._scenario.device),
                        filtering_matrix)
                # NLoS
                filtering_matrix = torch.where(nlos_pair_bool,
                    torch.tensor(1.0, dtype=channel_model._scenario.dtype, device=channel_model._scenario.device),
                        filtering_matrix)
                # indoor
                filtering_matrix = torch.where(o2i_pair_bool,
                    torch.tensor(1.0, dtype=channel_model._scenario.dtype, device=channel_model._scenario.device),
                        filtering_matrix)
                # Stacking
                filtering_matrices.append(filtering_matrix)
                distance_scaling_matrices.append(distance_scaling_matrix)
            filtering_matrices = torch.stack(filtering_matrices, dim=2)
            distance_scaling_matrices = torch.stack(distance_scaling_matrices, dim=2)
            ut_dist_2d = channel_model._scenario.matrix_ut_distance_2d
            # Adding a dimension for broadcasting with BS
            ut_dist_2d = torch.unsqueeze(torch.unsqueeze(ut_dist_2d, 1), 2)
            
            spatial_lsp_correlation = (torch.exp(ut_dist_2d*distance_scaling_matrices)*filtering_matrices)  
            spatial_lsp_correlation = torch.linalg.cholesky_ex(spatial_lsp_correlation).L

            difference = channel_model._lsp_sampler._spatial_lsp_correlation_matrix_sqrt - spatial_lsp_correlation

            difference = torch.abs(difference) < 1e-6

            assert torch.all(difference)




    def test_ka_band_ul(self):
        direction = "uplink"
        scenario = "urb"
        carrier_frequency = 30.0e9
        ut_array = create_ut_ant(carrier_frequency)
        bs_array = create_bs_ant(carrier_frequency)

        num_ut = 100

        DS_los = 30.0
        ASD_los = 18.0
        ASA_los = 15.0
        SF_los = 37.0
        K_los = 12.0
        ZSA_los = 15.0
        ZSD_los = 15.0

        DS_nlos = 40.0
        ASD_nlos = 50.0
        ASA_nlos = 50.0
        SF_nlos = 50.0
        K_nlos = 1.0
        ZSA_nlos = 50.0
        ZSD_nlos = 50.0

        for elevation_angle in [10.0,20.0,30.0,40.0,50.0,60.0,70.0,80.0,90.0]:

            channel_model = Urban(carrier_frequency=carrier_frequency,
                                                ut_array=ut_array,
                                                bs_array=bs_array,
                                                direction=direction,
                                                elevation_angle=elevation_angle,
                                                enable_pathloss=True,
                                                enable_shadow_fading=True)
            
            topology = utils.gen_single_sector_topology(batch_size=100, num_ut=num_ut, scenario=scenario, elevation_angle=elevation_angle, bs_height=600000.0)
            channel_model.set_topology(*topology)
            indoor = torch.unsqueeze(channel_model._scenario.indoor, 1).repeat(
                         1, channel_model._scenario.num_bs, 1)
            # LoS
            los_ut = channel_model._scenario.los
            los_pair_bool = torch.logical_and(torch.unsqueeze(los_ut, 3),
                                        torch.unsqueeze(los_ut, 2))
            # NLoS
            nlos_ut = torch.logical_and(torch.logical_not(channel_model._scenario.los),
                                    torch.logical_not(indoor))
            nlos_pair_bool = torch.logical_and(torch.unsqueeze(nlos_ut, 3),
                                            torch.unsqueeze(nlos_ut, 2))
            # O2I
            o2i_pair_bool = torch.logical_and(torch.unsqueeze(indoor, 3),
                                        torch.unsqueeze(indoor, 2))

            # Stacking the correlation matrix
            # One correlation matrix per LSP
            filtering_matrices = []
            distance_scaling_matrices = []
            for parameter_name in ('corrDistDS', 'corrDistASD', 'corrDistASA',
                'corrDistSF', 'corrDistK', 'corrDistZSA', 'corrDistZSD'):
                
                if parameter_name == 'corrDistDS':
                    parameter_value_los = DS_los
                    parameter_value_nlos = DS_nlos
                elif parameter_name == 'corrDistASD':
                    parameter_value_los = ASD_los
                    parameter_value_nlos = ASD_nlos
                elif parameter_name == 'corrDistASA':
                    parameter_value_los = ASA_los
                    parameter_value_nlos = ASA_nlos
                elif parameter_name == 'corrDistSF':
                    parameter_value_los = SF_los
                    parameter_value_nlos = SF_nlos
                elif parameter_name == 'corrDistK':
                    parameter_value_los = K_los
                    parameter_value_nlos = K_nlos
                elif parameter_name == 'corrDistZSA':
                    parameter_value_los = ZSA_los
                    parameter_value_nlos = ZSA_nlos
                elif parameter_name == 'corrDistZSD':
                    parameter_value_los = ZSD_los
                    parameter_value_nlos = ZSD_nlos

                filtering_matrix = torch.eye(channel_model._scenario.num_ut,
                    channel_model._scenario.num_ut, dtype=channel_model._scenario.dtype,
                    device=channel_model._scenario.device).expand(
                    channel_model._scenario.batch_size, channel_model._scenario.num_bs,
                    channel_model._scenario.num_ut, channel_model._scenario.num_ut).clone()
                
                distance_scaling_matrix = torch.where(channel_model._scenario.los, parameter_value_los,parameter_value_nlos)
                #distance_scaling_matrix = channel_model._scenario.get_param(parameter_name)
                distance_scaling_matrix = torch.unsqueeze(
                    distance_scaling_matrix, 3).repeat(
                    1, 1, 1, channel_model._scenario.num_ut)
    
                epsilon = 1e-12
                distance_scaling_matrix = -1. / (distance_scaling_matrix + epsilon)
                # LoS
                filtering_matrix = torch.where(los_pair_bool,
                    torch.tensor(1.0, dtype=channel_model._scenario.dtype, device=channel_model._scenario.device),
                        filtering_matrix)
                # NLoS
                filtering_matrix = torch.where(nlos_pair_bool,
                    torch.tensor(1.0, dtype=channel_model._scenario.dtype, device=channel_model._scenario.device),
                        filtering_matrix)
                # indoor
                filtering_matrix = torch.where(o2i_pair_bool,
                    torch.tensor(1.0, dtype=channel_model._scenario.dtype, device=channel_model._scenario.device),
                        filtering_matrix)
                # Stacking
                filtering_matrices.append(filtering_matrix)
                distance_scaling_matrices.append(distance_scaling_matrix)
            filtering_matrices = torch.stack(filtering_matrices, dim=2)
            distance_scaling_matrices = torch.stack(distance_scaling_matrices, dim=2)
            ut_dist_2d = channel_model._scenario.matrix_ut_distance_2d
            # Adding a dimension for broadcasting with BS
            ut_dist_2d = torch.unsqueeze(torch.unsqueeze(ut_dist_2d, 1), 2)
            
            spatial_lsp_correlation = (torch.exp(ut_dist_2d*distance_scaling_matrices)*filtering_matrices)  
            spatial_lsp_correlation = torch.linalg.cholesky_ex(spatial_lsp_correlation).L

            difference = channel_model._lsp_sampler._spatial_lsp_correlation_matrix_sqrt - spatial_lsp_correlation
            difference = torch.abs(difference) < 1e-6

            assert torch.all(difference)

class Test_DUR(unittest.TestCase):
# Values taken from Table 6.7.2-2a: Channel model parameters for Urban Scenario (NLOS) at S band and 
# Table 6.7.2-1a: Channel model parameters for Dense Urban Scenario (LOS) at S band
    def test_s_band_dl(self):
        
        direction = "downlink"
        scenario = "dur"
        carrier_frequency = 2.2e9
        ut_array = create_ut_ant(carrier_frequency)
        bs_array = create_bs_ant(carrier_frequency)
        num_ut = 100

        DS_los = 30.0
        ASD_los = 18.0
        ASA_los = 15.0
        SF_los = 37.0
        K_los = 12.0
        ZSA_los = 15.0
        ZSD_los = 15.0

        DS_nlos = 40.0
        ASD_nlos = 50.0
        ASA_nlos = 50.0
        SF_nlos = 50.0
        K_nlos = 1.0
        ZSA_nlos = 50.0
        ZSD_nlos = 50.0

        for elevation_angle in [10.0,20.0,30.0,40.0,50.0,60.0,70.0,80.0,90.0]:

            channel_model = DenseUrban(carrier_frequency=carrier_frequency,
                                                ut_array=ut_array,
                                                bs_array=bs_array,
                                                direction=direction,
                                                elevation_angle=elevation_angle,
                                                enable_pathloss=True,
                                                enable_shadow_fading=True)
            
            topology = utils.gen_single_sector_topology(batch_size=100, num_ut=num_ut, scenario=scenario, elevation_angle=elevation_angle, bs_height=600000.0)
            channel_model.set_topology(*topology)
            indoor = torch.unsqueeze(channel_model._scenario.indoor, 1).repeat(
                         1, channel_model._scenario.num_bs, 1)
            # LoS
            los_ut = channel_model._scenario.los
            los_pair_bool = torch.logical_and(torch.unsqueeze(los_ut, 3),
                                        torch.unsqueeze(los_ut, 2))
            # NLoS
            nlos_ut = torch.logical_and(torch.logical_not(channel_model._scenario.los),
                                    torch.logical_not(indoor))
            nlos_pair_bool = torch.logical_and(torch.unsqueeze(nlos_ut, 3),
                                            torch.unsqueeze(nlos_ut, 2))
            # O2I
            o2i_pair_bool = torch.logical_and(torch.unsqueeze(indoor, 3),
                                        torch.unsqueeze(indoor, 2))

            # Stacking the correlation matrix
            # One correlation matrix per LSP
            filtering_matrices = []
            distance_scaling_matrices = []
            for parameter_name in ('corrDistDS', 'corrDistASD', 'corrDistASA',
                'corrDistSF', 'corrDistK', 'corrDistZSA', 'corrDistZSD'):
                
                if parameter_name == 'corrDistDS':
                    parameter_value_los = DS_los
                    parameter_value_nlos = DS_nlos
                elif parameter_name == 'corrDistASD':
                    parameter_value_los = ASD_los
                    parameter_value_nlos = ASD_nlos
                elif parameter_name == 'corrDistASA':
                    parameter_value_los = ASA_los
                    parameter_value_nlos = ASA_nlos
                elif parameter_name == 'corrDistSF':
                    parameter_value_los = SF_los
                    parameter_value_nlos = SF_nlos
                elif parameter_name == 'corrDistK':
                    parameter_value_los = K_los
                    parameter_value_nlos = K_nlos
                elif parameter_name == 'corrDistZSA':
                    parameter_value_los = ZSA_los
                    parameter_value_nlos = ZSA_nlos
                elif parameter_name == 'corrDistZSD':
                    parameter_value_los = ZSD_los
                    parameter_value_nlos = ZSD_nlos

                filtering_matrix = torch.eye(channel_model._scenario.num_ut,
                    channel_model._scenario.num_ut, dtype=channel_model._scenario.dtype,
                    device=channel_model._scenario.device).expand(
                    channel_model._scenario.batch_size, channel_model._scenario.num_bs,
                    channel_model._scenario.num_ut, channel_model._scenario.num_ut).clone()
                
                distance_scaling_matrix = torch.where(channel_model._scenario.los, parameter_value_los,parameter_value_nlos)
                #distance_scaling_matrix = channel_model._scenario.get_param(parameter_name)
                distance_scaling_matrix = torch.unsqueeze(
                    distance_scaling_matrix, 3).repeat(
                    1, 1, 1, channel_model._scenario.num_ut)
    
                epsilon = 1e-12
                distance_scaling_matrix = -1. / (distance_scaling_matrix + epsilon)
                # LoS
                filtering_matrix = torch.where(los_pair_bool,
                    torch.tensor(1.0, dtype=channel_model._scenario.dtype, device=channel_model._scenario.device),
                        filtering_matrix)
                # NLoS
                filtering_matrix = torch.where(nlos_pair_bool,
                    torch.tensor(1.0, dtype=channel_model._scenario.dtype, device=channel_model._scenario.device),
                        filtering_matrix)
                # indoor
                filtering_matrix = torch.where(o2i_pair_bool,
                    torch.tensor(1.0, dtype=channel_model._scenario.dtype, device=channel_model._scenario.device),
                        filtering_matrix)
                # Stacking
                filtering_matrices.append(filtering_matrix)
                distance_scaling_matrices.append(distance_scaling_matrix)
            filtering_matrices = torch.stack(filtering_matrices, dim=2)
            distance_scaling_matrices = torch.stack(distance_scaling_matrices, dim=2)
            ut_dist_2d = channel_model._scenario.matrix_ut_distance_2d
            # Adding a dimension for broadcasting with BS
            ut_dist_2d = torch.unsqueeze(torch.unsqueeze(ut_dist_2d, 1), 2)
            
            spatial_lsp_correlation = (torch.exp(ut_dist_2d*distance_scaling_matrices)*filtering_matrices)  
            spatial_lsp_correlation = torch.linalg.cholesky_ex(spatial_lsp_correlation).L

            difference = channel_model._lsp_sampler._spatial_lsp_correlation_matrix_sqrt - spatial_lsp_correlation

            difference = torch.abs(difference) < 1e-6

            assert torch.all(difference)


            


    def test_s_band_ul(self):

        direction = "uplink"
        scenario = "dur"
        carrier_frequency = 2.0e9
        ut_array = create_ut_ant(carrier_frequency)
        bs_array = create_bs_ant(carrier_frequency)

        num_ut = 100

        DS_los = 30.0
        ASD_los = 18.0
        ASA_los = 15.0
        SF_los = 37.0
        K_los = 12.0
        ZSA_los = 15.0
        ZSD_los = 15.0

        DS_nlos = 40.0
        ASD_nlos = 50.0
        ASA_nlos = 50.0
        SF_nlos = 50.0
        K_nlos = 1.0
        ZSA_nlos = 50.0
        ZSD_nlos = 50.0

        for elevation_angle in [10.0,20.0,30.0,40.0,50.0,60.0,70.0,80.0,90.0]:

            channel_model = DenseUrban(carrier_frequency=carrier_frequency,
                                                ut_array=ut_array,
                                                bs_array=bs_array,
                                                direction=direction,
                                                elevation_angle=elevation_angle,
                                                enable_pathloss=True,
                                                enable_shadow_fading=True)
            
            topology = utils.gen_single_sector_topology(batch_size=100, num_ut=num_ut, scenario=scenario, elevation_angle=elevation_angle, bs_height=600000.0)
            channel_model.set_topology(*topology)
            indoor = torch.unsqueeze(channel_model._scenario.indoor, 1).repeat(
                         1, channel_model._scenario.num_bs, 1)
            # LoS
            los_ut = channel_model._scenario.los
            los_pair_bool = torch.logical_and(torch.unsqueeze(los_ut, 3),
                                        torch.unsqueeze(los_ut, 2))
            # NLoS
            nlos_ut = torch.logical_and(torch.logical_not(channel_model._scenario.los),
                                    torch.logical_not(indoor))
            nlos_pair_bool = torch.logical_and(torch.unsqueeze(nlos_ut, 3),
                                            torch.unsqueeze(nlos_ut, 2))
            # O2I
            o2i_pair_bool = torch.logical_and(torch.unsqueeze(indoor, 3),
                                        torch.unsqueeze(indoor, 2))

            # Stacking the correlation matrix
            # One correlation matrix per LSP
            filtering_matrices = []
            distance_scaling_matrices = []
            for parameter_name in ('corrDistDS', 'corrDistASD', 'corrDistASA',
                'corrDistSF', 'corrDistK', 'corrDistZSA', 'corrDistZSD'):
                
                if parameter_name == 'corrDistDS':
                    parameter_value_los = DS_los
                    parameter_value_nlos = DS_nlos
                elif parameter_name == 'corrDistASD':
                    parameter_value_los = ASD_los
                    parameter_value_nlos = ASD_nlos
                elif parameter_name == 'corrDistASA':
                    parameter_value_los = ASA_los
                    parameter_value_nlos = ASA_nlos
                elif parameter_name == 'corrDistSF':
                    parameter_value_los = SF_los
                    parameter_value_nlos = SF_nlos
                elif parameter_name == 'corrDistK':
                    parameter_value_los = K_los
                    parameter_value_nlos = K_nlos
                elif parameter_name == 'corrDistZSA':
                    parameter_value_los = ZSA_los
                    parameter_value_nlos = ZSA_nlos
                elif parameter_name == 'corrDistZSD':
                    parameter_value_los = ZSD_los
                    parameter_value_nlos = ZSD_nlos

                filtering_matrix = torch.eye(channel_model._scenario.num_ut,
                    channel_model._scenario.num_ut, dtype=channel_model._scenario.dtype,
                    device=channel_model._scenario.device).expand(
                    channel_model._scenario.batch_size, channel_model._scenario.num_bs,
                    channel_model._scenario.num_ut, channel_model._scenario.num_ut).clone()
                
                distance_scaling_matrix = torch.where(channel_model._scenario.los, parameter_value_los,parameter_value_nlos)
                #distance_scaling_matrix = channel_model._scenario.get_param(parameter_name)
                distance_scaling_matrix = torch.unsqueeze(
                    distance_scaling_matrix, 3).repeat(
                    1, 1, 1, channel_model._scenario.num_ut)
    
                epsilon = 1e-12
                distance_scaling_matrix = -1. / (distance_scaling_matrix + epsilon)
                # LoS
                filtering_matrix = torch.where(los_pair_bool,
                    torch.tensor(1.0, dtype=channel_model._scenario.dtype, device=channel_model._scenario.device),
                        filtering_matrix)
                # NLoS
                filtering_matrix = torch.where(nlos_pair_bool,
                    torch.tensor(1.0, dtype=channel_model._scenario.dtype, device=channel_model._scenario.device),
                        filtering_matrix)
                # indoor
                filtering_matrix = torch.where(o2i_pair_bool,
                    torch.tensor(1.0, dtype=channel_model._scenario.dtype, device=channel_model._scenario.device),
                        filtering_matrix)
                # Stacking
                filtering_matrices.append(filtering_matrix)
                distance_scaling_matrices.append(distance_scaling_matrix)
            filtering_matrices = torch.stack(filtering_matrices, dim=2)
            distance_scaling_matrices = torch.stack(distance_scaling_matrices, dim=2)
            ut_dist_2d = channel_model._scenario.matrix_ut_distance_2d
            # Adding a dimension for broadcasting with BS
            ut_dist_2d = torch.unsqueeze(torch.unsqueeze(ut_dist_2d, 1), 2)
            
            spatial_lsp_correlation = (torch.exp(ut_dist_2d*distance_scaling_matrices)*filtering_matrices)  
            spatial_lsp_correlation = torch.linalg.cholesky_ex(spatial_lsp_correlation).L

            difference = channel_model._lsp_sampler._spatial_lsp_correlation_matrix_sqrt - spatial_lsp_correlation
            difference = torch.abs(difference) < 1e-6

            assert torch.all(difference)



    # Values from tables Table 6.7.2-2b: Channel model parameters for Dense Urban Scenario (NLOS) in Ka band
    # and Table 6.7.2-5b: Channel model parameters for Suburban Scenario (LOS) in Ka band

    def test_ka_band_dl(self):
        direction = "downlink"
        scenario = "dur"
        carrier_frequency = 20.0e9
        ut_array = create_ut_ant(carrier_frequency)
        bs_array = create_bs_ant(carrier_frequency)
        num_ut = 100

        DS_los = 30.0
        ASD_los = 18.0
        ASA_los = 15.0
        SF_los = 37.0
        K_los = 12.0
        ZSA_los = 15.0
        ZSD_los = 15.0

        DS_nlos = 40.0
        ASD_nlos = 50.0
        ASA_nlos = 50.0
        SF_nlos = 50.0
        K_nlos = 1.0
        ZSA_nlos = 50.0
        ZSD_nlos = 50.0

        for elevation_angle in [10.0,20.0,30.0,40.0,50.0,60.0,70.0,80.0,90.0]:

            channel_model = DenseUrban(carrier_frequency=carrier_frequency,
                                                ut_array=ut_array,
                                                bs_array=bs_array,
                                                direction=direction,
                                                elevation_angle=elevation_angle,
                                                enable_pathloss=True,
                                                enable_shadow_fading=True)
            
            topology = utils.gen_single_sector_topology(batch_size=100, num_ut=num_ut, scenario=scenario, elevation_angle=elevation_angle, bs_height=600000.0)
            channel_model.set_topology(*topology)
            indoor = torch.unsqueeze(channel_model._scenario.indoor, 1).repeat(
                         1, channel_model._scenario.num_bs, 1)
            # LoS
            los_ut = channel_model._scenario.los
            los_pair_bool = torch.logical_and(torch.unsqueeze(los_ut, 3),
                                        torch.unsqueeze(los_ut, 2))
            # NLoS
            nlos_ut = torch.logical_and(torch.logical_not(channel_model._scenario.los),
                                    torch.logical_not(indoor))
            nlos_pair_bool = torch.logical_and(torch.unsqueeze(nlos_ut, 3),
                                            torch.unsqueeze(nlos_ut, 2))
            # O2I
            o2i_pair_bool = torch.logical_and(torch.unsqueeze(indoor, 3),
                                        torch.unsqueeze(indoor, 2))

            # Stacking the correlation matrix
            # One correlation matrix per LSP
            filtering_matrices = []
            distance_scaling_matrices = []
            for parameter_name in ('corrDistDS', 'corrDistASD', 'corrDistASA',
                'corrDistSF', 'corrDistK', 'corrDistZSA', 'corrDistZSD'):
                
                if parameter_name == 'corrDistDS':
                    parameter_value_los = DS_los
                    parameter_value_nlos = DS_nlos
                elif parameter_name == 'corrDistASD':
                    parameter_value_los = ASD_los
                    parameter_value_nlos = ASD_nlos
                elif parameter_name == 'corrDistASA':
                    parameter_value_los = ASA_los
                    parameter_value_nlos = ASA_nlos
                elif parameter_name == 'corrDistSF':
                    parameter_value_los = SF_los
                    parameter_value_nlos = SF_nlos
                elif parameter_name == 'corrDistK':
                    parameter_value_los = K_los
                    parameter_value_nlos = K_nlos
                elif parameter_name == 'corrDistZSA':
                    parameter_value_los = ZSA_los
                    parameter_value_nlos = ZSA_nlos
                elif parameter_name == 'corrDistZSD':
                    parameter_value_los = ZSD_los
                    parameter_value_nlos = ZSD_nlos

                filtering_matrix = torch.eye(channel_model._scenario.num_ut,
                    channel_model._scenario.num_ut, dtype=channel_model._scenario.dtype,
                    device=channel_model._scenario.device).expand(
                    channel_model._scenario.batch_size, channel_model._scenario.num_bs,
                    channel_model._scenario.num_ut, channel_model._scenario.num_ut).clone()
                
                distance_scaling_matrix = torch.where(channel_model._scenario.los, parameter_value_los,parameter_value_nlos)
                #distance_scaling_matrix = channel_model._scenario.get_param(parameter_name)
                distance_scaling_matrix = torch.unsqueeze(
                    distance_scaling_matrix, 3).repeat(
                    1, 1, 1, channel_model._scenario.num_ut)
    
                epsilon = 1e-12
                distance_scaling_matrix = -1. / (distance_scaling_matrix + epsilon)
                # LoS
                filtering_matrix = torch.where(los_pair_bool,
                    torch.tensor(1.0, dtype=channel_model._scenario.dtype, device=channel_model._scenario.device),
                        filtering_matrix)
                # NLoS
                filtering_matrix = torch.where(nlos_pair_bool,
                    torch.tensor(1.0, dtype=channel_model._scenario.dtype, device=channel_model._scenario.device),
                        filtering_matrix)
                # indoor
                filtering_matrix = torch.where(o2i_pair_bool,
                    torch.tensor(1.0, dtype=channel_model._scenario.dtype, device=channel_model._scenario.device),
                        filtering_matrix)
                # Stacking
                filtering_matrices.append(filtering_matrix)
                distance_scaling_matrices.append(distance_scaling_matrix)
            filtering_matrices = torch.stack(filtering_matrices, dim=2)
            distance_scaling_matrices = torch.stack(distance_scaling_matrices, dim=2)
            ut_dist_2d = channel_model._scenario.matrix_ut_distance_2d
            # Adding a dimension for broadcasting with BS
            ut_dist_2d = torch.unsqueeze(torch.unsqueeze(ut_dist_2d, 1), 2)
            
            spatial_lsp_correlation = (torch.exp(ut_dist_2d*distance_scaling_matrices)*filtering_matrices)  
            spatial_lsp_correlation = torch.linalg.cholesky_ex(spatial_lsp_correlation).L

            difference = channel_model._lsp_sampler._spatial_lsp_correlation_matrix_sqrt - spatial_lsp_correlation

            difference = torch.abs(difference) < 1e-6

            assert torch.all(difference)



    def test_ka_band_ul(self):
        direction = "uplink"
        scenario = "dur"
        carrier_frequency = 30.0e9
        ut_array = create_ut_ant(carrier_frequency)
        bs_array = create_bs_ant(carrier_frequency)

        num_ut = 100

        DS_los = 30.0
        ASD_los = 18.0
        ASA_los = 15.0
        SF_los = 37.0
        K_los = 12.0
        ZSA_los = 15.0
        ZSD_los = 15.0

        DS_nlos = 40.0
        ASD_nlos = 50.0
        ASA_nlos = 50.0
        SF_nlos = 50.0
        K_nlos = 1.0
        ZSA_nlos = 50.0
        ZSD_nlos = 50.0

        for elevation_angle in [10.0,20.0,30.0,40.0,50.0,60.0,70.0,80.0,90.0]:

            channel_model = DenseUrban(carrier_frequency=carrier_frequency,
                                                ut_array=ut_array,
                                                bs_array=bs_array,
                                                direction=direction,
                                                elevation_angle=elevation_angle,
                                                enable_pathloss=True,
                                                enable_shadow_fading=True)
            
            topology = utils.gen_single_sector_topology(batch_size=100, num_ut=num_ut, scenario=scenario, elevation_angle=elevation_angle, bs_height=600000.0)
            channel_model.set_topology(*topology)
            indoor = torch.unsqueeze(channel_model._scenario.indoor, 1).repeat(
                         1, channel_model._scenario.num_bs, 1)
            # LoS
            los_ut = channel_model._scenario.los
            los_pair_bool = torch.logical_and(torch.unsqueeze(los_ut, 3),
                                        torch.unsqueeze(los_ut, 2))
            # NLoS
            nlos_ut = torch.logical_and(torch.logical_not(channel_model._scenario.los),
                                    torch.logical_not(indoor))
            nlos_pair_bool = torch.logical_and(torch.unsqueeze(nlos_ut, 3),
                                            torch.unsqueeze(nlos_ut, 2))
            # O2I
            o2i_pair_bool = torch.logical_and(torch.unsqueeze(indoor, 3),
                                        torch.unsqueeze(indoor, 2))

            # Stacking the correlation matrix
            # One correlation matrix per LSP
            filtering_matrices = []
            distance_scaling_matrices = []
            for parameter_name in ('corrDistDS', 'corrDistASD', 'corrDistASA',
                'corrDistSF', 'corrDistK', 'corrDistZSA', 'corrDistZSD'):
                
                if parameter_name == 'corrDistDS':
                    parameter_value_los = DS_los
                    parameter_value_nlos = DS_nlos
                elif parameter_name == 'corrDistASD':
                    parameter_value_los = ASD_los
                    parameter_value_nlos = ASD_nlos
                elif parameter_name == 'corrDistASA':
                    parameter_value_los = ASA_los
                    parameter_value_nlos = ASA_nlos
                elif parameter_name == 'corrDistSF':
                    parameter_value_los = SF_los
                    parameter_value_nlos = SF_nlos
                elif parameter_name == 'corrDistK':
                    parameter_value_los = K_los
                    parameter_value_nlos = K_nlos
                elif parameter_name == 'corrDistZSA':
                    parameter_value_los = ZSA_los
                    parameter_value_nlos = ZSA_nlos
                elif parameter_name == 'corrDistZSD':
                    parameter_value_los = ZSD_los
                    parameter_value_nlos = ZSD_nlos

                filtering_matrix = torch.eye(channel_model._scenario.num_ut,
                    channel_model._scenario.num_ut, dtype=channel_model._scenario.dtype,
                    device=channel_model._scenario.device).expand(
                    channel_model._scenario.batch_size, channel_model._scenario.num_bs,
                    channel_model._scenario.num_ut, channel_model._scenario.num_ut).clone()
                
                distance_scaling_matrix = torch.where(channel_model._scenario.los, parameter_value_los,parameter_value_nlos)
                #distance_scaling_matrix = channel_model._scenario.get_param(parameter_name)
                distance_scaling_matrix = torch.unsqueeze(
                    distance_scaling_matrix, 3).repeat(
                    1, 1, 1, channel_model._scenario.num_ut)
    
                epsilon = 1e-12
                distance_scaling_matrix = -1. / (distance_scaling_matrix + epsilon)
                # LoS
                filtering_matrix = torch.where(los_pair_bool,
                    torch.tensor(1.0, dtype=channel_model._scenario.dtype, device=channel_model._scenario.device),
                        filtering_matrix)
                # NLoS
                filtering_matrix = torch.where(nlos_pair_bool,
                    torch.tensor(1.0, dtype=channel_model._scenario.dtype, device=channel_model._scenario.device),
                        filtering_matrix)
                # indoor
                filtering_matrix = torch.where(o2i_pair_bool,
                    torch.tensor(1.0, dtype=channel_model._scenario.dtype, device=channel_model._scenario.device),
                        filtering_matrix)
                # Stacking
                filtering_matrices.append(filtering_matrix)
                distance_scaling_matrices.append(distance_scaling_matrix)
            filtering_matrices = torch.stack(filtering_matrices, dim=2)
            distance_scaling_matrices = torch.stack(distance_scaling_matrices, dim=2)
            ut_dist_2d = channel_model._scenario.matrix_ut_distance_2d
            # Adding a dimension for broadcasting with BS
            ut_dist_2d = torch.unsqueeze(torch.unsqueeze(ut_dist_2d, 1), 2)
            
            spatial_lsp_correlation = (torch.exp(ut_dist_2d*distance_scaling_matrices)*filtering_matrices)  
            spatial_lsp_correlation = torch.linalg.cholesky_ex(spatial_lsp_correlation).L

            difference = channel_model._lsp_sampler._spatial_lsp_correlation_matrix_sqrt - spatial_lsp_correlation
            difference = torch.abs(difference) < 1e-6

            assert torch.all(difference)



class Test_SUR(unittest.TestCase):
# Values taken from Table 6.7.2-4a: Channel model parameters for Urban Scenario (NLOS) at S band and 
# Table 6.7.2-3a: Channel model parameters for Urban Scenario (LOS) at S band
    def test_s_band_dl(self):
        
        direction = "downlink"
        scenario = "sur"
        carrier_frequency = 2.2e9
        ut_array = create_ut_ant(carrier_frequency)
        bs_array = create_bs_ant(carrier_frequency)
        num_ut = 100

        DS_los = 30.0
        ASD_los = 18.0
        ASA_los = 15.0
        SF_los = 37.0
        K_los = 12.0
        ZSA_los = 15.0
        ZSD_los = 15.0

        DS_nlos = 40.0
        ASD_nlos = 50.0
        ASA_nlos = 50.0
        SF_nlos = 50.0
        K_nlos = 1.0
        ZSA_nlos = 50.0
        ZSD_nlos = 50.0

        for elevation_angle in [10.0,20.0,30.0,40.0,50.0,60.0,70.0,80.0,90.0]:

            channel_model = SubUrban(carrier_frequency=carrier_frequency,
                                                ut_array=ut_array,
                                                bs_array=bs_array,
                                                direction=direction,
                                                elevation_angle=elevation_angle,
                                                enable_pathloss=True,
                                                enable_shadow_fading=True)
            
            topology = utils.gen_single_sector_topology(batch_size=100, num_ut=num_ut, scenario=scenario, elevation_angle=elevation_angle, bs_height=600000.0)
            channel_model.set_topology(*topology)
            indoor = torch.unsqueeze(channel_model._scenario.indoor, 1).repeat(
                         1, channel_model._scenario.num_bs, 1)
            # LoS
            los_ut = channel_model._scenario.los
            los_pair_bool = torch.logical_and(torch.unsqueeze(los_ut, 3),
                                        torch.unsqueeze(los_ut, 2))
            # NLoS
            nlos_ut = torch.logical_and(torch.logical_not(channel_model._scenario.los),
                                    torch.logical_not(indoor))
            nlos_pair_bool = torch.logical_and(torch.unsqueeze(nlos_ut, 3),
                                            torch.unsqueeze(nlos_ut, 2))
            # O2I
            o2i_pair_bool = torch.logical_and(torch.unsqueeze(indoor, 3),
                                        torch.unsqueeze(indoor, 2))

            # Stacking the correlation matrix
            # One correlation matrix per LSP
            filtering_matrices = []
            distance_scaling_matrices = []
            for parameter_name in ('corrDistDS', 'corrDistASD', 'corrDistASA',
                'corrDistSF', 'corrDistK', 'corrDistZSA', 'corrDistZSD'):
                
                if parameter_name == 'corrDistDS':
                    parameter_value_los = DS_los
                    parameter_value_nlos = DS_nlos
                elif parameter_name == 'corrDistASD':
                    parameter_value_los = ASD_los
                    parameter_value_nlos = ASD_nlos
                elif parameter_name == 'corrDistASA':
                    parameter_value_los = ASA_los
                    parameter_value_nlos = ASA_nlos
                elif parameter_name == 'corrDistSF':
                    parameter_value_los = SF_los
                    parameter_value_nlos = SF_nlos
                elif parameter_name == 'corrDistK':
                    parameter_value_los = K_los
                    parameter_value_nlos = K_nlos
                elif parameter_name == 'corrDistZSA':
                    parameter_value_los = ZSA_los
                    parameter_value_nlos = ZSA_nlos
                elif parameter_name == 'corrDistZSD':
                    parameter_value_los = ZSD_los
                    parameter_value_nlos = ZSD_nlos

                filtering_matrix = torch.eye(channel_model._scenario.num_ut,
                    channel_model._scenario.num_ut, dtype=channel_model._scenario.dtype,
                    device=channel_model._scenario.device).expand(
                    channel_model._scenario.batch_size, channel_model._scenario.num_bs,
                    channel_model._scenario.num_ut, channel_model._scenario.num_ut).clone()
                
                distance_scaling_matrix = torch.where(channel_model._scenario.los, parameter_value_los,parameter_value_nlos)
                #distance_scaling_matrix = channel_model._scenario.get_param(parameter_name)
                distance_scaling_matrix = torch.unsqueeze(
                    distance_scaling_matrix, 3).repeat(
                    1, 1, 1, channel_model._scenario.num_ut)
    
                epsilon = 1e-12
                distance_scaling_matrix = -1. / (distance_scaling_matrix + epsilon)
                # LoS
                filtering_matrix = torch.where(los_pair_bool,
                    torch.tensor(1.0, dtype=channel_model._scenario.dtype, device=channel_model._scenario.device),
                        filtering_matrix)
                # NLoS
                filtering_matrix = torch.where(nlos_pair_bool,
                    torch.tensor(1.0, dtype=channel_model._scenario.dtype, device=channel_model._scenario.device),
                        filtering_matrix)
                # indoor
                filtering_matrix = torch.where(o2i_pair_bool,
                    torch.tensor(1.0, dtype=channel_model._scenario.dtype, device=channel_model._scenario.device),
                        filtering_matrix)
                # Stacking
                filtering_matrices.append(filtering_matrix)
                distance_scaling_matrices.append(distance_scaling_matrix)
            filtering_matrices = torch.stack(filtering_matrices, dim=2)
            distance_scaling_matrices = torch.stack(distance_scaling_matrices, dim=2)
            ut_dist_2d = channel_model._scenario.matrix_ut_distance_2d
            # Adding a dimension for broadcasting with BS
            ut_dist_2d = torch.unsqueeze(torch.unsqueeze(ut_dist_2d, 1), 2)
            
            spatial_lsp_correlation = (torch.exp(ut_dist_2d*distance_scaling_matrices)*filtering_matrices)  
            spatial_lsp_correlation = torch.linalg.cholesky_ex(spatial_lsp_correlation).L

            difference = channel_model._lsp_sampler._spatial_lsp_correlation_matrix_sqrt - spatial_lsp_correlation

            difference = torch.abs(difference) < 1e-6

            assert torch.all(difference)


            


    def test_s_band_ul(self):

        direction = "uplink"
        scenario = "sur"
        carrier_frequency = 2.0e9
        ut_array = create_ut_ant(carrier_frequency)
        bs_array = create_bs_ant(carrier_frequency)

        num_ut = 100

        DS_los = 30.0
        ASD_los = 18.0
        ASA_los = 15.0
        SF_los = 37.0
        K_los = 12.0
        ZSA_los = 15.0
        ZSD_los = 15.0

        DS_nlos = 40.0
        ASD_nlos = 50.0
        ASA_nlos = 50.0
        SF_nlos = 50.0
        K_nlos = 1.0
        ZSA_nlos = 50.0
        ZSD_nlos = 50.0

        for elevation_angle in [10.0,20.0,30.0,40.0,50.0,60.0,70.0,80.0,90.0]:

            channel_model = SubUrban(carrier_frequency=carrier_frequency,
                                                ut_array=ut_array,
                                                bs_array=bs_array,
                                                direction=direction,
                                                elevation_angle=elevation_angle,
                                                enable_pathloss=True,
                                                enable_shadow_fading=True)
            
            topology = utils.gen_single_sector_topology(batch_size=100, num_ut=num_ut, scenario=scenario, elevation_angle=elevation_angle, bs_height=600000.0)
            channel_model.set_topology(*topology)
            indoor = torch.unsqueeze(channel_model._scenario.indoor, 1).repeat(
                         1, channel_model._scenario.num_bs, 1)
            # LoS
            los_ut = channel_model._scenario.los
            los_pair_bool = torch.logical_and(torch.unsqueeze(los_ut, 3),
                                        torch.unsqueeze(los_ut, 2))
            # NLoS
            nlos_ut = torch.logical_and(torch.logical_not(channel_model._scenario.los),
                                    torch.logical_not(indoor))
            nlos_pair_bool = torch.logical_and(torch.unsqueeze(nlos_ut, 3),
                                            torch.unsqueeze(nlos_ut, 2))
            # O2I
            o2i_pair_bool = torch.logical_and(torch.unsqueeze(indoor, 3),
                                        torch.unsqueeze(indoor, 2))

            # Stacking the correlation matrix
            # One correlation matrix per LSP
            filtering_matrices = []
            distance_scaling_matrices = []
            for parameter_name in ('corrDistDS', 'corrDistASD', 'corrDistASA',
                'corrDistSF', 'corrDistK', 'corrDistZSA', 'corrDistZSD'):
                
                if parameter_name == 'corrDistDS':
                    parameter_value_los = DS_los
                    parameter_value_nlos = DS_nlos
                elif parameter_name == 'corrDistASD':
                    parameter_value_los = ASD_los
                    parameter_value_nlos = ASD_nlos
                elif parameter_name == 'corrDistASA':
                    parameter_value_los = ASA_los
                    parameter_value_nlos = ASA_nlos
                elif parameter_name == 'corrDistSF':
                    parameter_value_los = SF_los
                    parameter_value_nlos = SF_nlos
                elif parameter_name == 'corrDistK':
                    parameter_value_los = K_los
                    parameter_value_nlos = K_nlos
                elif parameter_name == 'corrDistZSA':
                    parameter_value_los = ZSA_los
                    parameter_value_nlos = ZSA_nlos
                elif parameter_name == 'corrDistZSD':
                    parameter_value_los = ZSD_los
                    parameter_value_nlos = ZSD_nlos

                filtering_matrix = torch.eye(channel_model._scenario.num_ut,
                    channel_model._scenario.num_ut, dtype=channel_model._scenario.dtype,
                    device=channel_model._scenario.device).expand(
                    channel_model._scenario.batch_size, channel_model._scenario.num_bs,
                    channel_model._scenario.num_ut, channel_model._scenario.num_ut).clone()
                
                distance_scaling_matrix = torch.where(channel_model._scenario.los, parameter_value_los,parameter_value_nlos)
                #distance_scaling_matrix = channel_model._scenario.get_param(parameter_name)
                distance_scaling_matrix = torch.unsqueeze(
                    distance_scaling_matrix, 3).repeat(
                    1, 1, 1, channel_model._scenario.num_ut)
    
                epsilon = 1e-12
                distance_scaling_matrix = -1. / (distance_scaling_matrix + epsilon)
                # LoS
                filtering_matrix = torch.where(los_pair_bool,
                    torch.tensor(1.0, dtype=channel_model._scenario.dtype, device=channel_model._scenario.device),
                        filtering_matrix)
                # NLoS
                filtering_matrix = torch.where(nlos_pair_bool,
                    torch.tensor(1.0, dtype=channel_model._scenario.dtype, device=channel_model._scenario.device),
                        filtering_matrix)
                # indoor
                filtering_matrix = torch.where(o2i_pair_bool,
                    torch.tensor(1.0, dtype=channel_model._scenario.dtype, device=channel_model._scenario.device),
                        filtering_matrix)
                # Stacking
                filtering_matrices.append(filtering_matrix)
                distance_scaling_matrices.append(distance_scaling_matrix)
            filtering_matrices = torch.stack(filtering_matrices, dim=2)
            distance_scaling_matrices = torch.stack(distance_scaling_matrices, dim=2)
            ut_dist_2d = channel_model._scenario.matrix_ut_distance_2d
            # Adding a dimension for broadcasting with BS
            ut_dist_2d = torch.unsqueeze(torch.unsqueeze(ut_dist_2d, 1), 2)
            
            spatial_lsp_correlation = (torch.exp(ut_dist_2d*distance_scaling_matrices)*filtering_matrices)  
            spatial_lsp_correlation = torch.linalg.cholesky_ex(spatial_lsp_correlation).L

            difference = channel_model._lsp_sampler._spatial_lsp_correlation_matrix_sqrt - spatial_lsp_correlation
            difference = torch.abs(difference) < 1e-6

            assert torch.all(difference)



    # Values from tables Table 6.7.2-2b: Channel model parameters for Dense Urban Scenario (NLOS) in Ka band
    # and Table 6.7.2-5b: Channel model parameters for Suburban Scenario (LOS) in Ka band

    def test_ka_band_dl(self):
        direction = "downlink"
        scenario = "sur"
        carrier_frequency = 20.0e9
        ut_array = create_ut_ant(carrier_frequency)
        bs_array = create_bs_ant(carrier_frequency)
        num_ut = 100

        DS_los = 30.0
        ASD_los = 18.0
        ASA_los = 15.0
        SF_los = 37.0
        K_los = 12.0
        ZSA_los = 15.0
        ZSD_los = 15.0

        DS_nlos = 40.0
        ASD_nlos = 50.0
        ASA_nlos = 50.0
        SF_nlos = 50.0
        K_nlos = 1.0
        ZSA_nlos = 50.0
        ZSD_nlos = 50.0

        for elevation_angle in [10.0,20.0,30.0,40.0,50.0,60.0,70.0,80.0,90.0]:

            channel_model = SubUrban(carrier_frequency=carrier_frequency,
                                                ut_array=ut_array,
                                                bs_array=bs_array,
                                                direction=direction,
                                                elevation_angle=elevation_angle,
                                                enable_pathloss=True,
                                                enable_shadow_fading=True)
            
            topology = utils.gen_single_sector_topology(batch_size=100, num_ut=num_ut, scenario=scenario, elevation_angle=elevation_angle, bs_height=600000.0)
            channel_model.set_topology(*topology)
            indoor = torch.unsqueeze(channel_model._scenario.indoor, 1).repeat(
                         1, channel_model._scenario.num_bs, 1)
            # LoS
            los_ut = channel_model._scenario.los
            los_pair_bool = torch.logical_and(torch.unsqueeze(los_ut, 3),
                                        torch.unsqueeze(los_ut, 2))
            # NLoS
            nlos_ut = torch.logical_and(torch.logical_not(channel_model._scenario.los),
                                    torch.logical_not(indoor))
            nlos_pair_bool = torch.logical_and(torch.unsqueeze(nlos_ut, 3),
                                            torch.unsqueeze(nlos_ut, 2))
            # O2I
            o2i_pair_bool = torch.logical_and(torch.unsqueeze(indoor, 3),
                                        torch.unsqueeze(indoor, 2))

            # Stacking the correlation matrix
            # One correlation matrix per LSP
            filtering_matrices = []
            distance_scaling_matrices = []
            for parameter_name in ('corrDistDS', 'corrDistASD', 'corrDistASA',
                'corrDistSF', 'corrDistK', 'corrDistZSA', 'corrDistZSD'):
                
                if parameter_name == 'corrDistDS':
                    parameter_value_los = DS_los
                    parameter_value_nlos = DS_nlos
                elif parameter_name == 'corrDistASD':
                    parameter_value_los = ASD_los
                    parameter_value_nlos = ASD_nlos
                elif parameter_name == 'corrDistASA':
                    parameter_value_los = ASA_los
                    parameter_value_nlos = ASA_nlos
                elif parameter_name == 'corrDistSF':
                    parameter_value_los = SF_los
                    parameter_value_nlos = SF_nlos
                elif parameter_name == 'corrDistK':
                    parameter_value_los = K_los
                    parameter_value_nlos = K_nlos
                elif parameter_name == 'corrDistZSA':
                    parameter_value_los = ZSA_los
                    parameter_value_nlos = ZSA_nlos
                elif parameter_name == 'corrDistZSD':
                    parameter_value_los = ZSD_los
                    parameter_value_nlos = ZSD_nlos

                filtering_matrix = torch.eye(channel_model._scenario.num_ut,
                    channel_model._scenario.num_ut, dtype=channel_model._scenario.dtype,
                    device=channel_model._scenario.device).expand(
                    channel_model._scenario.batch_size, channel_model._scenario.num_bs,
                    channel_model._scenario.num_ut, channel_model._scenario.num_ut).clone()
                
                distance_scaling_matrix = torch.where(channel_model._scenario.los, parameter_value_los,parameter_value_nlos)
                #distance_scaling_matrix = channel_model._scenario.get_param(parameter_name)
                distance_scaling_matrix = torch.unsqueeze(
                    distance_scaling_matrix, 3).repeat(
                    1, 1, 1, channel_model._scenario.num_ut)
    
                epsilon = 1e-12
                distance_scaling_matrix = -1. / (distance_scaling_matrix + epsilon)
                # LoS
                filtering_matrix = torch.where(los_pair_bool,
                    torch.tensor(1.0, dtype=channel_model._scenario.dtype, device=channel_model._scenario.device),
                        filtering_matrix)
                # NLoS
                filtering_matrix = torch.where(nlos_pair_bool,
                    torch.tensor(1.0, dtype=channel_model._scenario.dtype, device=channel_model._scenario.device),
                        filtering_matrix)
                # indoor
                filtering_matrix = torch.where(o2i_pair_bool,
                    torch.tensor(1.0, dtype=channel_model._scenario.dtype, device=channel_model._scenario.device),
                        filtering_matrix)
                # Stacking
                filtering_matrices.append(filtering_matrix)
                distance_scaling_matrices.append(distance_scaling_matrix)
            filtering_matrices = torch.stack(filtering_matrices, dim=2)
            distance_scaling_matrices = torch.stack(distance_scaling_matrices, dim=2)
            ut_dist_2d = channel_model._scenario.matrix_ut_distance_2d
            # Adding a dimension for broadcasting with BS
            ut_dist_2d = torch.unsqueeze(torch.unsqueeze(ut_dist_2d, 1), 2)
            
            spatial_lsp_correlation = (torch.exp(ut_dist_2d*distance_scaling_matrices)*filtering_matrices)  
            spatial_lsp_correlation = torch.linalg.cholesky_ex(spatial_lsp_correlation).L

            difference = channel_model._lsp_sampler._spatial_lsp_correlation_matrix_sqrt - spatial_lsp_correlation

            difference = torch.abs(difference) < 1e-6

            assert torch.all(difference)




    def test_ka_band_ul(self):
        direction = "uplink"
        scenario = "sur"
        carrier_frequency = 30.0e9
        ut_array = create_ut_ant(carrier_frequency)
        bs_array = create_bs_ant(carrier_frequency)

        num_ut = 100

        DS_los = 30.0
        ASD_los = 18.0
        ASA_los = 15.0
        SF_los = 37.0
        K_los = 12.0
        ZSA_los = 15.0
        ZSD_los = 15.0

        DS_nlos = 40.0
        ASD_nlos = 50.0
        ASA_nlos = 50.0
        SF_nlos = 50.0
        K_nlos = 1.0
        ZSA_nlos = 50.0
        ZSD_nlos = 50.0

        for elevation_angle in [10.0,20.0,30.0,40.0,50.0,60.0,70.0,80.0,90.0]:

            channel_model = SubUrban(carrier_frequency=carrier_frequency,
                                                ut_array=ut_array,
                                                bs_array=bs_array,
                                                direction=direction,
                                                elevation_angle=elevation_angle,
                                                enable_pathloss=True,
                                                enable_shadow_fading=True)
            
            topology = utils.gen_single_sector_topology(batch_size=100, num_ut=num_ut, scenario=scenario, elevation_angle=elevation_angle, bs_height=600000.0)
            channel_model.set_topology(*topology)
            indoor = torch.unsqueeze(channel_model._scenario.indoor, 1).repeat(
                         1, channel_model._scenario.num_bs, 1)
            # LoS
            los_ut = channel_model._scenario.los
            los_pair_bool = torch.logical_and(torch.unsqueeze(los_ut, 3),
                                        torch.unsqueeze(los_ut, 2))
            # NLoS
            nlos_ut = torch.logical_and(torch.logical_not(channel_model._scenario.los),
                                    torch.logical_not(indoor))
            nlos_pair_bool = torch.logical_and(torch.unsqueeze(nlos_ut, 3),
                                            torch.unsqueeze(nlos_ut, 2))
            # O2I
            o2i_pair_bool = torch.logical_and(torch.unsqueeze(indoor, 3),
                                        torch.unsqueeze(indoor, 2))

            # Stacking the correlation matrix
            # One correlation matrix per LSP
            filtering_matrices = []
            distance_scaling_matrices = []
            for parameter_name in ('corrDistDS', 'corrDistASD', 'corrDistASA',
                'corrDistSF', 'corrDistK', 'corrDistZSA', 'corrDistZSD'):
                
                if parameter_name == 'corrDistDS':
                    parameter_value_los = DS_los
                    parameter_value_nlos = DS_nlos
                elif parameter_name == 'corrDistASD':
                    parameter_value_los = ASD_los
                    parameter_value_nlos = ASD_nlos
                elif parameter_name == 'corrDistASA':
                    parameter_value_los = ASA_los
                    parameter_value_nlos = ASA_nlos
                elif parameter_name == 'corrDistSF':
                    parameter_value_los = SF_los
                    parameter_value_nlos = SF_nlos
                elif parameter_name == 'corrDistK':
                    parameter_value_los = K_los
                    parameter_value_nlos = K_nlos
                elif parameter_name == 'corrDistZSA':
                    parameter_value_los = ZSA_los
                    parameter_value_nlos = ZSA_nlos
                elif parameter_name == 'corrDistZSD':
                    parameter_value_los = ZSD_los
                    parameter_value_nlos = ZSD_nlos

                filtering_matrix = torch.eye(channel_model._scenario.num_ut,
                    channel_model._scenario.num_ut, dtype=channel_model._scenario.dtype,
                    device=channel_model._scenario.device).expand(
                    channel_model._scenario.batch_size, channel_model._scenario.num_bs,
                    channel_model._scenario.num_ut, channel_model._scenario.num_ut).clone()
                
                distance_scaling_matrix = torch.where(channel_model._scenario.los, parameter_value_los,parameter_value_nlos)
                #distance_scaling_matrix = channel_model._scenario.get_param(parameter_name)
                distance_scaling_matrix = torch.unsqueeze(
                    distance_scaling_matrix, 3).repeat(
                    1, 1, 1, channel_model._scenario.num_ut)
    
                epsilon = 1e-12
                distance_scaling_matrix = -1. / (distance_scaling_matrix + epsilon)
                # LoS
                filtering_matrix = torch.where(los_pair_bool,
                    torch.tensor(1.0, dtype=channel_model._scenario.dtype, device=channel_model._scenario.device),
                        filtering_matrix)
                # NLoS
                filtering_matrix = torch.where(nlos_pair_bool,
                    torch.tensor(1.0, dtype=channel_model._scenario.dtype, device=channel_model._scenario.device),
                        filtering_matrix)
                # indoor
                filtering_matrix = torch.where(o2i_pair_bool,
                    torch.tensor(1.0, dtype=channel_model._scenario.dtype, device=channel_model._scenario.device),
                        filtering_matrix)
                # Stacking
                filtering_matrices.append(filtering_matrix)
                distance_scaling_matrices.append(distance_scaling_matrix)
            filtering_matrices = torch.stack(filtering_matrices, dim=2)
            distance_scaling_matrices = torch.stack(distance_scaling_matrices, dim=2)
            ut_dist_2d = channel_model._scenario.matrix_ut_distance_2d
            # Adding a dimension for broadcasting with BS
            ut_dist_2d = torch.unsqueeze(torch.unsqueeze(ut_dist_2d, 1), 2)
            
            spatial_lsp_correlation = (torch.exp(ut_dist_2d*distance_scaling_matrices)*filtering_matrices)  
            spatial_lsp_correlation = torch.linalg.cholesky_ex(spatial_lsp_correlation).L

            difference = channel_model._lsp_sampler._spatial_lsp_correlation_matrix_sqrt - spatial_lsp_correlation
            difference = torch.abs(difference) < 1e-6

            assert torch.all(difference)




class Test_RUR(unittest.TestCase):

    def test_s_band_dl(self):
        _check_rural_spatial_correlation("downlink", 2.2e9, "s_band")

    def test_s_band_ul(self):
        _check_rural_spatial_correlation("uplink", 2.0e9, "s_band")

    def test_ka_band_dl(self):
        _check_rural_spatial_correlation("downlink", 20.0e9, "ka_band")

    def test_ka_band_ul(self):
        _check_rural_spatial_correlation("uplink", 30.0e9, "ka_band")


if __name__ == '__main__':
    unittest.main()