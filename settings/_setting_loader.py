from dispenser import Dispenser
from filtering.dose_model.config_print import ConfigPrint
import numpy as np


def setting_loader(system: str, setup: str):
    """
    Setup the settings we want to optimize here. The examples from the paper can be loaded in from here directly.
    :param system: What is the optical system we want to optimize.
    :param setup: Which particular problem is being optimized.
    :return: Dictionary of the relevant simulation parameters.
    """
    if system == "metalens":
        if setup == "dlw_regular":
            setting_dict = {
                "run": Dispenser.LENS3D,
                "objectives": "em_heat",  # Objective function(s) of the problem.
                "filters": "dose_conv",  # Filter function for the optimization.
                "filter_factor": 1,  # Factor for the size of the filter (1 is 1um).
                "lp_deviation": ConfigPrint.lp,
                "plotter_eval": "eval_regular",  # Which plotting function is used for the evaluation.
                "plotter_final": "final_regular",  # Which plotting function is used for the final plotting.
                "projection": "ssp_jax",  # Projection used for the optimization.
                "projection_values": ConfigPrint.rho_th_GT,  # Threshold value used in projection.
                "init_projection": "lattice_ssp_jax",  # Initial projection used for the "precompensated" structure.
                "init_projection_values": 0.5,  # Threshold value for the inital projection.

                "target_material": 0.1,
                "target_void": -0.1,

                "init_em": "em_only",  # Initial EM-objective function.
                "init_heat": "heat_only"  # Initial heat_eval-objective function.

            }
            return setting_dict
        if setup == "dlw_em_only":
            setting_dict = {
                "run": Dispenser.LENS3D,
                "objectives": "em_only",  # Objective function(s) of the problem.
                "filters": "dose_conv",  # Filter function for the optimization.
                "filter_factor": 1,  # Factor for the size of the filter (1 is 1um).
                "lp_deviation": ConfigPrint.lp,
                "plotter_eval": "eval_regular",  # Which plotting function is used for the evaluation.
                "plotter_final": "final_regular",  # Which plotting function is used for the final plotting.
                "projection": "ssp_jax",  # Projection used for the optimization.
                "projection_values": ConfigPrint.rho_th_GT,  # Threshold value used in projection.
                "init_projection": "lattice_ssp_jax",  # Initial projection used for the "precompensated" structure.
                "init_projection_values": 0.5,  # Threshold value for the inital projection.


                "target_material": 0.05,
                "target_void": 0.05,

                "init_em": "em_only",  # Initial EM-objective function.
                "init_heat": "heat_only"  # Initial heat_eval-objective function.

            }
            return setting_dict

        if setup == "dlw_robust":
            setting_dict = {
                "run": Dispenser.LENS3D,
                "objectives": "robust_em_heat",
                "filters": "dose_conv_robust",
                "filter_factor": 1,
                "lp_deviation": 0.1,
                "plotter_eval": "eval_robust",
                "plotter_final": "final_robust",
                "projection": "ssp_jax",
                "projection_values": ConfigPrint.rho_th_GT,  # Threshold value used in projection.
                "init_projection": "lattice_ssp_jax",  # Initial projection used for the "precompensated" structure.
                "init_projection_values": 0.5,
                "optimizers": "torch_jax",
                "conversions": "torch",
                "backconversions": "torch2np",
                
                "target_material": 0.2,
                "target_void": -0.1,

                "init_em": "em_only",
                "init_heat": "heat_only"

            }
            return setting_dict

        if setup == "normal_gauss":
            setting_dict = {
                "run": Dispenser.LENS3D,
                "objectives": "em_heat",
                "filters": "gauss_jax",
                "filter_factor": 1 / (2*np.sqrt(3)),
                "lp_deviation": 0.1,
                "plotter_eval": "eval_regular",
                "plotter_final": "final_regular",
                "projection": "ssp_jax",
                "projection_values": 0.5,
                "init_projection": "None",
                "init_projection_values": 0.5,

                "target_material": 0.8,
                "target_void": 0.8,

                "init_em": "em_only",
                "init_heat": "heat_only"

            }
            return setting_dict

        if setup == "no_filter":
            setting_dict = {
                "run": Dispenser.LENS3D,
                "objectives": "em_heat",
                "filters": "None",
                "filter_factor": 1 / (2*np.sqrt(3)),
                "lp_deviation": 0.1,
                "plotter_eval": "eval_regular",
                "plotter_final": "final_regular",
                "projection": "ssp_jax",
                "projection_values": 0.5,
                "init_projection": "None",
                "init_projection_values": 0.5,

                "target_material": -0.8,
                "target_void": -0.8,

                "init_em": "em_only",
                "init_heat": "heat_only"

            }
            return setting_dict

        if setup == "gauss_em_only":
            setting_dict = {
                "run": Dispenser.LENS3D,
                "objectives": "em_only",
                "filters": "gauss_jax",
                "filter_factor": 1 / (4*np.sqrt(3)),
                "lp_deviation": 0.1,
                "plotter_eval": "eval_regular",
                "plotter_final": "final_regular",
                "projection": "ssp_jax",
                "projection_values": ConfigPrint.rho_th_GT,
                "init_projection": "None",
                "init_projection_values": 0.5,

                "target_material": 1.3,
                "target_void": 1.3,

                "init_em": "em_only",
                "init_heat": "heat_only"

            }
            return setting_dict

        else:
            raise Exception("Setup not found")

    if system == "metalens_large":
        if setup == "dlw_robust":
            setting_dict = {
                "run": Dispenser.LENS_LARGE,
                "objectives": "robust_em_heat",
                "filters": "dose_conv_robust",  # Writing model: dose of the eroded, normal and dilated laser power.
                "filter_factor": 1,
                "lp_deviation": 0.1,
                "plotter_eval": "eval_robust",
                "plotter_final": "final_large",
                "projection": "ssp_jax",
                "projection_values": ConfigPrint.rho_th_GT,  # Threshold value used in projection.
                "init_projection": "lattice_ssp_jax",  # Writing pattern on the hatching/slicing lattice.
                "init_projection_values": 0.5,
                "design_filter_radius": 0.4,  # Conic filter before the lattice projection [um], 0 switches it off

                "target_material": 0.2,
                "target_void": 0.2,
            }
            return setting_dict

        else:
            raise Exception("Setup not found")

    if system == "power_splitter":
        if setup == "dlw_regular":
            setting_dict = {
                "run": Dispenser.POWERSPLITTER,
                "objectives": "em_heat",  # Objective function(s) of the problem.
                "filters": "dose_conv",  # Filter function for the optimization.
                "filter_factor": 1,  # Factor for the size of the filter (1 is 1um).
                "lp_deviation": ConfigPrint.lp,
                "plotter_eval": "power_splitter_regular",  # Which plotting function is used for the evaluation.
                "plotter_final": "power_splitter_final",  # Which plotting function is used for the final plotting.
                "projection": "ssp_jax",  # Projection used for the optimization.
                "projection_values": ConfigPrint.rho_th_GT,  # Threshold value used in projection.
                "init_projection": "tanh_jax",  # Initial projection used for the "precompensated" structure.
                "init_projection_values": ConfigPrint.rho_th_GT,  # Threshold value for the inital projection.

                "target_material": -0.3,
                "target_void": -0.3,

                "init_em": "em_only",  # Initial EM-objective function.
                "init_heat": "heat_only"  # Initial heat_eval-objective function.

            }

            return setting_dict

        if setup == "no_filter":
            setting_dict = {
                "run": Dispenser.POWERSPLITTER,
                "objectives": "em_heat",
                "filters": "None",
                "filter_factor": 1 / (2*np.sqrt(3)),
                "lp_deviation": 0.1,
                "plotter_eval": "power_splitter_regular",
                "plotter_final": "power_splitter_final",
                "projection": "ssp_jax",
                "projection_values": 0.5,
                "init_projection": "None",
                "init_projection_values": 0.5,

                "target_material": -0.8,
                "target_void": -0.8,

                "init_em": "em_only",
                "init_heat": "heat_only"

            }
            return setting_dict

        if setup == "dlw_robust":
            setting_dict = {
                "run": Dispenser.POWERSPLITTER,
                "objectives": "robust_em_heat",  # Objective function(s) of the problem.
                "filters": "dose_conv_robust",  # Filter function for the optimization.
                "filter_factor": 1,  # Factor for the size of the filter (1 is 1um).
                "lp_deviation": 0.1,
                "plotter_eval": "power_splitter_robust",  # Which plotting function is used for the evaluation.
                "plotter_final": "power_splitter_robust_final",  # Which plotting function is used for the final plotting.
                "projection": "robust_ssp_jax",  # Projection used for the optimization.
                "projection_values": [0.5, 0.5, 0.5],
                "init_projection": "tanh_jax",  # Initial projection used for the "precompensated" structure.
                "init_projection_values": ConfigPrint.rho_th_GT,  # Threshold value for the inital projection.


                "target_material": -0.3,
                "target_void": -0.3,

                "init_em": "em_only",  # Initial EM-objective function.
                "init_heat": "heat_only"  # Initial heat_eval-objective function.

            }

            return setting_dict

        else:
            raise Exception("Setup not found")


    else:
        raise Exception("System not found")
