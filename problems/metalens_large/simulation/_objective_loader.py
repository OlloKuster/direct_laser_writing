from problems.metalens_large.simulation.objective import objective_em_heat_f


def objective_loader(objective: str, *args):
    """
    Loads the respective objective as a function. Whether the optimization is robust is set by the filter.
    :param objective: Selects which objective function will be returned.
                   Modes:
                    "em_heat": Returns the (softmax) connectivity optimization function with the overlap to the ideal
                               lens phase as the electromagnetic figure of merit.
                    "robust_em_heat": Same as "em_heat".
    :param args: (init_projection, filter, projection, I_ref, init_value_mat, init_value_void), with I_ref from
                 reference_overlap.
    :return: The objective function with rho -> L(rho)
    """
    if objective in ("em_heat", "robust_em_heat"):
        init_projection, filter, projection, I_ref, init_value_mat, init_value_void = args
        return objective_em_heat_f(init_projection, filter, projection, I_ref, (init_value_mat, init_value_void))
    return None
