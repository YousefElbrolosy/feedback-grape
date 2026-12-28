"""
GRadient Ascent Pulse Engineering (GRAPE) with feedback.
"""

import jax
import warnings
from enum import Enum
import jax.numpy as jnp
from .utils.solver import mesolve
from typing import List, NamedTuple
from .utils.optimizers import optimize_adam_feedback
from .utils.fidelity import (
    isbra,
    isket,
    fidelity,
    is_positive_semi_definite,
)
from .utils.purity import purity
from .utils.povm import povm
from .utils.fgrape_helpers import (
    get_trainable_parameters_for_no_meas,
    prepare_parameters_from_dict,
    convert_system_params,
    construct_ragged_row,
    prepare_warm_start,
    extract_from_lut,
    reshape_params,
    apply_gate,
    RNN,
)

# Answer: see if I should replace with pmap for feedback-grape gpu version (may also be a different package)
# Answer: No, both do different things, pmap is for parallelizing over multiple devices, while vmap is for vectorizing over a single device.
# Answer: Pmap should be used by the user if he has a slurm script that runs grape on multiple devices.
# ruff: noqa N8
jax.config.update("jax_enable_x64", True)

"""
NOTE: If you want to optimize complex prameters, you need to divide your complex parameter into two real 
parts and then internaly in your defined function unitaries you need to combine them back to complex numbers.
"""


class FgResult(NamedTuple):
    """
    result class to store the results of the optimization process.
    """

    optimized_trainable_parameters: jnp.ndarray
    """
    Optimized control amplitudes.
    """
    iterations: int
    """
    Number of iterations taken for optimization.
    """
    final_state: jnp.ndarray
    """
    Final operator after applying the optimized control amplitudes.
    """
    returned_params: List[jnp.ndarray]
    """
    Array of final parameters for each time step.
    """
    final_purity: jnp.ndarray | None
    """
    Final purity of the optimized control.
    None if the optimization goal excludes purity.
    """
    final_fidelity: jnp.ndarray | None
    """
    Final fidelity of the optimized control.
    None if the optimization goal excludes fidelity.
    """
    fidelity_each_timestep: list[jnp.ndarray]
    """
    Fidelity of the optimized control along each timestep and batch.
    An empty list if the optimization goal excludes fidelity.
    """
    purity_each_timestep: list[jnp.ndarray]
    """
    Purity of the optimized control along each timestep and batch.
    An empty list if the optimization goal excludes purity.
    """
    reward_history: jnp.ndarray | None = None
    """
    Reward (weighted mean fidelity/purity actually being optimized, in [0, 1]
    for the default reward weights) at each training iteration. Unlike the
    logged loss, this excludes the unbounded log-probability REINFORCE term and
    is the interpretable quantity to plot to monitor training progress.
    """


class _DEFAULTS(Enum):
    BATCH_SIZE = 1
    EVAL_BATCH_SIZE = 10
    MODE = "lookup"
    RNN = RNN
    RNN_HIDDEN_SIZE = 30
    GOAL = "fidelity"
    DECAY = None
    PROGRESS = False
    CONVERGENCE_WINDOW = 50
    CONVERGENCE_PATIENCE = 3
    REWARD_WEIGHTS = (
        None  # if None, will only weight the reward at the final time step
    )
    CONVERGENCE_THRESHOLD = None
    INITIAL_TRAINABLE_PARAMETERS = None


class Gate(NamedTuple):
    """
    Gate class to store the parameters for each gate.
    """

    gate: callable  # type: ignore
    """
    Function that applies the gate to the state.
    """
    initial_params: list[float]
    """
    Initial parameters for the gate.
    """
    measurement_flag: bool
    """
    Flag indicating if the gate is used for measurement.
    """
    param_constraints: list[float] | None = None
    """
    Serves two distinct purposes.

    First, it bounds the parameters applied to the gates during the forward pass: at every gate
    application, parameters lying outside their specified (min, max) range are softly mapped back
    into it via a sigmoid function, while parameters already within bounds are left unchanged.

    Second, it controls the initialization of the trainable variables, though the precise effect
    depends on the chosen feedback mode.

    - In 'no-measurement' mode, the user-supplied initial_params seed the first time step, while
      the variables of the remaining time steps are initialized by sampling uniformly within the
      specified ranges; if param_constraints is omitted, the same initial_params are instead
      copied to every time step.
    - In 'lookup' mode, the analogous behavior applies to the rows of the lookup table: each row
      is either sampled within the specified ranges or, in the absence of constraints, initialized
      to the same initial_params.
    - In 'nn' mode, by contrast, param_constraints plays no role in initialization. The per-step
      parameters are generated on the fly by the neural network, whose weights are initialized
      independently, so the parameter serves only its bounding role.

    In all modes, initial_params remains required, since it defines the structure (shapes and
    number) of the gate parameters and seeds the gate(s) applied before any feedback signal is
    available.
    """


class Decay(NamedTuple):
    """
    Decay class to store the parameters for each decay.
    """

    c_ops: list[jnp.ndarray]
    """
    Collapse operators for the decay.
    """


def _calculate_time_step(
    *,
    rho_cav,
    parameterized_gates,
    measurement_indices,
    initial_params,
    param_shapes,
    param_constraints,
    c_ops,
    decay_indices,
    rnn_model=None,
    rnn_params=None,
    rnn_state=None,
    lut=None,
    measurement_history=None,
    evo_type,
    time_step_key,
):
    """
    Calculate the time step for the optimization process.
    """
    rho_final = rho_cav
    total_log_prob = 0.0
    applied_params = []

    key = time_step_key

    jump_operators = c_ops.copy()

    decay_count_so_far = 0

    if rnn_model is None and lut is None:
        extracted_params = initial_params
        # Apply each gate in sequence
        for i in range(len(parameterized_gates) + len(decay_indices)):
            # Answer: see what would happen if this is a state --> because it will still output rho
            # Answer: states are now automatically converted to density matrices
            if i in decay_indices:
                decay_count_so_far += 1
                if len(jump_operators) == 0:
                    raise ValueError(
                        "No Corressponding collapse operators for this time step."
                    )
                rho_final = mesolve(
                    jump_ops=jump_operators.pop(0),
                    rho0=rho_final,
                )
            else:
                rho_final = apply_gate(
                    rho_final,
                    parameterized_gates[i - decay_count_so_far],
                    extracted_params[i - decay_count_so_far],
                    evo_type,
                    gate_param_constraints=param_constraints[
                        i - decay_count_so_far
                    ]
                    if param_constraints != []
                    else [],
                )
                applied_params.append(extracted_params[i - decay_count_so_far])
        return (
            rho_final,
            total_log_prob,
            None,
            applied_params,
            None,
        )
    elif lut is not None:
        extracted_lut_params = initial_params

        # Apply each gate in sequence
        for i in range(len(parameterized_gates) + len(decay_indices)):
            # Answer: see what would happen if this is a state --> because it will still output rho
            # Answer: states are now automatically converted to density matrices
            key, subkey = jax.random.split(key)
            if i in decay_indices:
                decay_count_so_far += 1
                if len(jump_operators) == 0:
                    raise ValueError(
                        "No Corressponding collapse operators for this time step."
                    )
                rho_final = mesolve(
                    jump_ops=jump_operators.pop(0),
                    rho0=rho_final,
                )
            elif i in measurement_indices:
                rho_final, measurement, log_prob = povm(
                    rho_final,
                    parameterized_gates[i - decay_count_so_far],
                    extracted_lut_params[i - decay_count_so_far],
                    gate_param_constraints=param_constraints[
                        i - decay_count_so_far
                    ]
                    if param_constraints != []
                    else [],
                    rng_key=subkey,
                    evo_type=evo_type,
                )
                measurement_history.append(measurement)
                applied_params.append(
                    extracted_lut_params[i - decay_count_so_far]
                )
                extracted_lut_params = extract_from_lut(
                    lut, measurement_history
                )
                extracted_lut_params = reshape_params(
                    param_shapes, extracted_lut_params
                )
                total_log_prob += log_prob
            else:
                rho_final = apply_gate(
                    rho_final,
                    parameterized_gates[i - decay_count_so_far],
                    extracted_lut_params[i - decay_count_so_far],
                    evo_type,
                    gate_param_constraints=param_constraints[
                        i - decay_count_so_far
                    ]
                    if param_constraints != []
                    else [],
                )
                applied_params.append(
                    extracted_lut_params[i - decay_count_so_far]
                )

        return (
            rho_final,
            total_log_prob,
            extracted_lut_params,
            applied_params,
            measurement_history,
        )
    else:
        updated_params = initial_params
        new_hidden_state = rnn_state

        # Apply each gate in sequence
        for i in range(len(parameterized_gates) + len(decay_indices)):
            # Answer: see what would happen if this is a state --> because it will still output rho
            # Answer: states are now automatically converted to density matrices
            key, subkey = jax.random.split(key)
            meas_key, dropout_key = jax.random.split(subkey)
            if i in decay_indices:
                decay_count_so_far += 1
                if len(jump_operators) == 0:
                    raise ValueError(
                        "No Corressponding collapse operators for this time step."
                    )
                rho_final = mesolve(
                    jump_ops=jump_operators.pop(0),
                    rho0=rho_final,
                )
            elif i in measurement_indices:
                rho_final, measurement, log_prob = povm(
                    rho_final,
                    parameterized_gates[i - decay_count_so_far],
                    updated_params[i - decay_count_so_far],
                    gate_param_constraints=param_constraints[
                        i - decay_count_so_far
                    ]
                    if param_constraints != []
                    else [],
                    rng_key=meas_key,
                    evo_type=evo_type,
                )
                applied_params.append(updated_params[i - decay_count_so_far])
                updated_params, new_hidden_state = rnn_model.apply(
                    rnn_params,
                    jnp.array([measurement]),
                    new_hidden_state,
                    rngs={'dropout': dropout_key},
                )

                updated_params = reshape_params(param_shapes, updated_params)
                total_log_prob += log_prob
            else:
                rho_final = apply_gate(
                    rho_final,
                    parameterized_gates[i - decay_count_so_far],
                    updated_params[i - decay_count_so_far],
                    evo_type,
                    gate_param_constraints=param_constraints[
                        i - decay_count_so_far
                    ]
                    if param_constraints != []
                    else [],
                )
                applied_params.append(updated_params[i - decay_count_so_far])

        return (
            rho_final,
            total_log_prob,
            updated_params,
            applied_params,
            new_hidden_state,
        )


def calculate_trajectory(
    *,
    rho_cav,
    parameterized_gates,
    measurement_indices,
    initial_params,
    param_shapes,
    param_constraints,
    c_ops,
    decay_indices,
    time_steps,
    rnn_model=None,
    rnn_params=None,
    rnn_state=None,
    lut=None,
    evo_type,
    batch_size,
    rng_key,
):
    """
    Calculate a complete quantum trajectory with feedback.

    Args:
        rho_cav: Initial density matrix of the cavity.
        parameterized_gates: List of parameterized gates.
        measurement_indices: Indices of gates used for measurements.
        initial_params: Initial parameters for all gates.
        param_shapes: List of shapes for each gate's parameters.
        time_steps: Number of time steps within a trajectory.
        rnn_model: rnn model for feedback.
        rnn_params: Parameters of the rnn model.
        rnn_state: Initial state of the rnn model.
        evo_type: Type of quantum system representation (e.g., "density").

    Returns:
        Final state, log probability, array of POVM parameters
    """

    # Split rng_key into batch_size keys for independent trajectories
    batch_keys = jax.random.split(rng_key, batch_size)

    def _calculate_single_trajectory(
        batch_key,
    ):
        time_step_keys = jax.random.split(batch_key, time_steps)
        resulting_params = []
        rho_finals = [rho_cav]
        total_log_prob = [0.0]
        new_params = initial_params
        if rnn_model is None and lut is None:
            for i in range(time_steps):
                (
                    rho_final,
                    _,
                    _,
                    applied_params,
                    _,
                ) = _calculate_time_step(
                    rho_cav=rho_finals[-1],
                    parameterized_gates=parameterized_gates,
                    measurement_indices=measurement_indices,
                    param_constraints=param_constraints,
                    c_ops=c_ops,
                    decay_indices=decay_indices,
                    initial_params=new_params[i],
                    param_shapes=param_shapes,
                    evo_type=evo_type,
                    time_step_key=time_step_keys[i],
                )

                resulting_params.append(applied_params)
                rho_finals.append(rho_final)
                total_log_prob.append(0.0)
        elif lut is not None:
            measurement_history: list[int] = []
            for i in range(time_steps):
                (
                    rho_final,
                    log_prob,
                    new_params,
                    applied_params,
                    measurement_history,
                ) = _calculate_time_step(
                    rho_cav=rho_finals[-1],
                    parameterized_gates=parameterized_gates,
                    measurement_indices=measurement_indices,
                    param_constraints=param_constraints,
                    c_ops=c_ops,
                    decay_indices=decay_indices,
                    initial_params=new_params,
                    param_shapes=param_shapes,
                    lut=lut,
                    measurement_history=measurement_history,
                    evo_type=evo_type,
                    time_step_key=time_step_keys[i],
                )

                total_log_prob.append(total_log_prob[-1] + log_prob)
                rho_finals.append(rho_final)
                resulting_params.append(applied_params)

        else:
            new_hidden_state = rnn_state
            for i in range(time_steps):
                (
                    rho_final,
                    log_prob,
                    new_params,
                    applied_params,
                    new_hidden_state,
                ) = _calculate_time_step(
                    rho_cav=rho_finals[-1],
                    parameterized_gates=parameterized_gates,
                    measurement_indices=measurement_indices,
                    param_constraints=param_constraints,
                    c_ops=c_ops,
                    decay_indices=decay_indices,
                    initial_params=new_params,
                    param_shapes=param_shapes,
                    rnn_model=rnn_model,
                    rnn_params=rnn_params,
                    rnn_state=new_hidden_state,
                    evo_type=evo_type,
                    time_step_key=time_step_keys[i],
                )

                total_log_prob.append(total_log_prob[-1] + log_prob)
                rho_finals.append(rho_final)
                resulting_params.append(applied_params)

        return rho_finals, total_log_prob, resulting_params

    # Use jax.vmap to vectorize the trajectory calculation for batch_size
    return jax.vmap(
        _calculate_single_trajectory,
    )(batch_keys)


def optimize_pulse(
    init_state: jnp.ndarray,
    target_state: jnp.ndarray,
    system_params: list[Gate],
    num_time_steps: int,
    max_iter: int,
    learning_rate: float,
    evo_type: str,  # state, density (used now mainly for fidelity calculation)
    reward_weights: list[float | int]
    | tuple[float | int, ...]
    | None = _DEFAULTS.REWARD_WEIGHTS.value,
    convergence_threshold: float = _DEFAULTS.CONVERGENCE_THRESHOLD.value,
    goal: str = _DEFAULTS.GOAL.value,  # purity, fidelity, both
    batch_size: int = _DEFAULTS.BATCH_SIZE.value,
    eval_batch_size: int = _DEFAULTS.EVAL_BATCH_SIZE.value,
    eval_time_steps: int | None = None,
    mode: str = _DEFAULTS.MODE.value,  # nn, lookup
    rnn: callable = _DEFAULTS.RNN.value,  # type: ignore
    rnn_hidden_size: int = _DEFAULTS.RNN_HIDDEN_SIZE.value,
    progress: bool = _DEFAULTS.PROGRESS.value,
    convergence_window: int | None = None,
    convergence_patience: int | None = None,
    initial_trainable_parameters = _DEFAULTS.INITIAL_TRAINABLE_PARAMETERS.value,
) -> FgResult:
    """
    Optimizes pulse parameters for quantum systems based on the specified configuration using ADAM.

    Args:
        init_state: Initial state or density matrix.
        target_state: Target state or density matrix.
        system_params: List of Gate objects containing gate functions, initial parameters, measurement flags, and parameter constraints.
        num_time_steps (int): The number of time steps for the optimization process.
        max_iter (int): The maximum number of iterations for the optimization process.
        convergence_threshold (float): The smallest improvement in mean reward, measured over `convergence_window` iterations, that still counts as progress. Provide None to disable convergence checking and always run for `max_iter` iterations. \n
            - Convergence checking is opt-in and problem-specific: `convergence_threshold`, `convergence_window` and `convergence_patience` interact, and reaching a good final reward usually requires tuning them for your system rather than relying on the defaults. If you are not testing for convergence, pass None. \n
            - The reward is estimated from `batch_size` sampled trajectories, so it is noisy. Set this above the noise floor of your reward -- otherwise it can never be reached and the optimization silently runs to `max_iter` (a warning is emitted when this happens). \n
            - A reward still improving more slowly than that noise floor cannot be told apart from a plateau, so early stopping can end training while the reward would have kept rising. Raise `batch_size` or `convergence_window` if that matters more than the iterations saved. \n
            - Note that with `goal='both'` the reward sums fidelity and purity, and every non-zero entry of `reward_weights` adds another term, so the reward ranges over [0, 2 * sum(reward_weights)] rather than [0, 1]. The threshold is in those same units.
            - (default: None)
        learning_rate (float): The learning rate for the optimization algorithm.
        evo_type (str): The evo_type of quantum system representation, such as 'state', 'density'.
        reward_weights (list[float] | None): Weights for the reward at each time step. The 0th index refers to the point after the gates from the first time step are applied. If None, only the final time step is weighted. \n
            - (default: None)
        goal (str): The optimization goal, which can be `purity`, `fidelity`, or `both` \n
            - (default: fidelity)
        batch_size (int): The number of trajectories to process in parallel \n
            - (default: 1)
        eval_batch_size (int): The number of trajectories to process in parallel during evaluation \n
            - (default: 10)
        eval_time_steps (int): The number of time steps to use during evaluation. \n
            - (default: None) If None, it will be set to num_time_steps.
        mode (str): The mode of operation, either 'nn' (neural network) or 'lookup' (lookup table) \n
            - (default: lookup)
        rnn (callable): The rnn model to use for the optimization process. Defaults to a predefined rnn class. Only used if mode is 'nn'. \n
            - (default: RNN)
        rnn_hidden_size (int): The hidden size of the rnn model. Only used if mode is 'nn'. (output size is inferred from the number of parameters) \n
            - (default: 30)
        progress: Whether to show progress (cost every 10 iterations) during optimization. (for debugging purposes). This may significantly slow down the optimization process \n
            - (default: False).
        convergence_window (int): Number of iterations averaged into each of the two disjoint windows compared for convergence. Larger values suppress more reward noise and make slow-but-real progress easier to distinguish from a plateau, at the cost of delaying the earliest possible stop, which is `2 * convergence_window` iterations. Too small a window stops prematurely during the slow early phase of training. Setting it while `convergence_threshold` is None has no effect and warns. \n
            - (default: None, which uses 50)
        convergence_patience (int): Number of consecutive window comparisons that must fall below `convergence_threshold` before stopping. Guards against a single comparison landing low by chance. Setting it while `convergence_threshold` is None has no effect and warns. \n
            - (default: None, which uses 3)
        initial_trainable_parameters: Parameters to warm start from, so that training continues from an earlier run instead of from a fresh initialization. Pass the `optimized_trainable_parameters` field of a previous `FgResult`. \n
            - (default: None) If None, parameters are initialized from `system_params` as usual. \n
            - The previous run must have used the same `mode`, `system_params` and `num_time_steps`, and in 'nn' mode the same `rnn_hidden_size`; a mismatch raises a ValueError describing what differs. \n
            - The `initial_params` supplied through `system_params` are then only used to determine parameter shapes, since the warm started values replace them. `param_constraints` still applies during the forward pass. \n
            - Note that only the parameters are carried over, not the Adam optimizer state (its moment estimates restart), so expect a short transient before the previous convergence rate is recovered. \n
    Returns:
        result: Dictionary containing optimized pulse and convergence data.
    """
    if convergence_threshold == None:
        early_stop = False
        # Without a threshold these two are never consulted, so supplying them
        # would otherwise silently do nothing.
        if convergence_window is not None or convergence_patience is not None:
            warnings.warn(
                "convergence_window and/or convergence_patience were set, but "
                "convergence_threshold is None, so convergence checking is "
                "disabled and they have no effect. Pass a convergence_threshold "
                "to enable early stopping.",
                stacklevel=2,
            )
    else:
        early_stop = True

    # Resolved after the check above, so that "not supplied" stays
    # distinguishable from a value that happens to equal the default.
    if convergence_window is None:
        convergence_window = _DEFAULTS.CONVERGENCE_WINDOW.value
    if convergence_patience is None:
        convergence_patience = _DEFAULTS.CONVERGENCE_PATIENCE.value
    if num_time_steps <= 0:
        raise ValueError("Time steps must be greater than 0.")

    if evo_type not in ["state", "density"]:
        raise ValueError("Invalid evo_type. Choose 'state' or 'density'.")

    if init_state is None:
        raise ValueError("Please provide an initial state init_state.")

    if target_state is None and goal in ["fidelity", "both"]:
        raise ValueError(
            "Please provide a target state target_state for fidelity calculation."
        )

    if isbra(init_state) or isbra(target_state):
        raise TypeError(
            "Please provide initial and target states as kets (column vectors) or density matrices."
        )

    if evo_type == "state" and not (isket(init_state) and isket(target_state)):
        raise TypeError(
            "For evo_type='state', please provide initial and target states as kets (column vectors)."
        )

    if evo_type == "density" and (isket(init_state) or isket(target_state)):
        raise TypeError(
            "For evo_type='density', please provide initial and target states as density matrices."
        )

    if goal in ["purity", "both"] and evo_type == "state":
        raise ValueError(
            "Purity is not defined for evo_type='state'. Please use evo_type='density' for purity calculation."
        )

    if goal == "purity" and target_state is not None:
        raise ValueError(
            "target_state should not be provided when goal is 'purity'."
        )

    if evo_type == "density" and (
        not is_positive_semi_definite(init_state)
        or (goal != "purity" and not is_positive_semi_definite(target_state))
    ):
        raise TypeError(
            'If evo_type=`density` Your initial and target rhos must be positive semi-definite.'
        )

    if eval_time_steps is None:
        eval_time_steps = num_time_steps

    if eval_batch_size <= 0:
        raise ValueError("eval_batch_size must be greater than 0.")

    if reward_weights is None:
        reward_weights = [0.0] * num_time_steps
        reward_weights[-1] = 1.0

    if len(reward_weights) != num_time_steps:
        raise ValueError(
            "reward_weights must have length equal to num_time_steps."
        )

    (
        initial_params,
        parameterized_gates,
        measurement_indices,
        param_constraints,
        c_ops,
        decay_indices,
    ) = convert_system_params(system_params)

    # TODO: Add support for lut_depth parameter again
    # lut_depth is removed from API for now, set it to num_time_steps here
    # if lut_depth is None and mode == "lookup":
    lut_depth = num_time_steps * len(measurement_indices)
    # elif lut_depth is not None and mode == "lookup" and lut_depth > num_time_steps*len(measurement_indices):
    #    raise ValueError("lut_depth cannot be greater than num_time_steps times number of measurements per timestep.")

    if (
        evo_type == "state" or (isket(init_state) or isket(target_state))
    ) and decay_indices != []:
        raise ValueError(
            "Decay requires a density matrix representation of your inital and target states because, the solver uses Lindblad equation to evolve the system with dissipation. \n"
            "Please provide init_state and U_target as density matrices perhaps using `utils.fidelity.ket2dm` and use evo_type='density'."
        )

    parent_rng_key = jax.random.PRNGKey(0)
    train_eval_key, sub_key, rnn_key = jax.random.split(parent_rng_key, 3)
    row_key, no_meas_key = jax.random.split(sub_key)
    trainable_params = None
    param_shapes = None
    num_of_params = len(jax.tree_util.tree_leaves(initial_params))

    if param_constraints != []:
        if (
            len(jax.tree_util.tree_leaves(param_constraints))
            != num_of_params * 2
        ):
            raise TypeError(
                "Please provide upper and lower constraints for each variable in each gate, or don't provide `param_constraints` to use the default."
            )

    if mode == "no-measurement":
        # If no feedback is used, we can just use the initial parameters
        h_initial_state = None
        rnn_model = None
        trainable_params = get_trainable_parameters_for_no_meas(
            initial_params, param_constraints, num_time_steps, no_meas_key
        )
        if not (measurement_indices == [] or measurement_indices is None):
            raise ValueError(
                "You set a measurement flag to true, but no-measurement mode is used. Please set mode to 'nn' or 'lookup'."
            )
    else:
        if measurement_indices == [] or measurement_indices is None:
            raise ValueError(
                "For modes 'nn' and 'lookup', you must provide at least one measurement operator in your system_params. "
            )
        # Convert dictionary parameters to list[list] structure
        flat_params, param_shapes = prepare_parameters_from_dict(
            initial_params
        )

        # Calculate total number of parameters
        if mode == "nn":
            hidden_size = rnn_hidden_size
            output_size = num_of_params

            rnn_model = rnn(hidden_size=hidden_size, output_size=output_size)  # type: ignore

            h_initial_state = jnp.zeros((1, hidden_size))

            # Answer: should this be .zeros? our input is only 1 or -1? Does not matter this is only for initialization parameters,
            # and I tried .ones it did not differ
            dummy_input = jnp.zeros(
                (1, 1)
            )  # Dummy input for rnn initialization
            trainable_params = {
                'rnn_params': rnn_model.init(
                    rnn_key, dummy_input, h_initial_state
                ),
                'initial_params': flat_params,
            }

        elif mode == "lookup":
            h_initial_state = None
            rnn_model = None
            # step 1: initialize the parameters
            num_of_columns = num_of_params
            num_of_sub_lists = lut_depth
            F = []
            param_constraints_reshaped = jnp.array(param_constraints).reshape(
                -1, 2
            )

            # construct ragged lookup table
            for i in range(1, num_of_sub_lists + 1):
                row_key, row_sub_key = jax.random.split(row_key)
                F.append(
                    construct_ragged_row(
                        num_of_rows=2**i,
                        num_of_columns=num_of_columns,
                        param_constraints=param_constraints_reshaped,
                        init_flat_params=flat_params,
                        rng_key=row_sub_key,
                    )
                )
            # step 2: pad the arrays to have the same number of rows
            min_num_of_rows = 2 ** len(F)
            for i in range(len(F)):
                if len(F[i]) < min_num_of_rows:
                    zeros_arrays = [
                        jnp.zeros((num_of_columns,), dtype=jnp.float64)
                        for _ in range(min_num_of_rows - len(F[i]))
                    ]
                    F[i] = F[i] + zeros_arrays
            trainable_params = {
                'lookup_table': F,
                'initial_params': flat_params,
            }

    if initial_trainable_parameters is not None:
        # Warm start: the freshly built parameters are kept only as a template
        # describing the structure this configuration expects, and are then
        # replaced by the ones the user is continuing from.
        trainable_params = prepare_warm_start(
            initial_trainable_parameters, trainable_params, mode
        )

    def loss_fn(trainable_params, rng_key):
        """
        Loss function for the optimization process.
        This function calculates the loss based on the specified goal (purity, fidelity, or both).
        Args:
            rnn_params: Parameters of the rnn model or lookup table.
            rng_key: Random key for stochastic operations.
        Returns:
            Loss value to be minimized.
        """

        loss_sum1 = loss_sum2 = jnp.array(0.0)
        # reward: weighted mean fidelity/purity actually being optimized for.
        # Unlike the returned loss (which includes the log-prob REINFORCE term
        # loss_sum2), this is bounded in [0, 1] for the default weights and is
        # the interpretable metric to track across training. It equals
        # -loss_sum1 and is returned as the has_aux output of loss_fn.
        reward = 0.0

        if mode == "no-measurement":
            h_initial_state = None
            rnn_params = None
            lookup_table_params = None
            initial_params_opt = trainable_params
        elif mode == "nn":
            # reseting hidden state at end of every trajectory ( does not really change the purity tho)
            h_initial_state = jnp.zeros((1, hidden_size))
            rnn_params = trainable_params['rnn_params']
            initial_params_opt = trainable_params['initial_params']
            lookup_table_params = None
        elif mode == "lookup":
            h_initial_state = None
            rnn_params = None
            lookup_table_params = trainable_params['lookup_table']
            initial_params_opt = trainable_params['initial_params']
        else:
            raise ValueError(
                "Invalid mode. Choose 'nn' or 'lookup' or 'no-measurement'."
            )

        rho_finals, log_probs, _ = calculate_trajectory(
            rho_cav=init_state,
            parameterized_gates=parameterized_gates,
            measurement_indices=measurement_indices,
            param_constraints=param_constraints,
            c_ops=c_ops,
            decay_indices=decay_indices,
            initial_params=initial_params_opt,
            param_shapes=param_shapes,
            time_steps=num_time_steps,
            rnn_model=rnn_model,
            rnn_params=rnn_params,
            rnn_state=h_initial_state,
            lut=lookup_table_params,
            evo_type=evo_type,
            batch_size=batch_size,
            rng_key=rng_key,
        )

        if goal in [
            "fidelity",
            "both",
        ]:  # Cleaned this up a bit and added weighting
            fidelity_vmap = jax.vmap(
                lambda rf: fidelity(
                    C_target=target_state, U_final=rf, evo_type=evo_type
                )
            )

            for weight, rf, log_prob in zip(
                reward_weights, rho_finals[1:], log_probs[1:]
            ):
                if (
                    weight != 0.0
                ):  # Supposed to cut branches in jax's computational graph -> less memory usage
                    fidelity_value = fidelity_vmap(rf)
                    loss_sum1 += -weight * jnp.mean(fidelity_value)
                    loss_sum2 += -weight * jnp.mean(
                        log_prob * jax.lax.stop_gradient(fidelity_value)
                    )
                    reward += weight * jnp.mean(fidelity_value)

        if goal in ["purity", "both"]:
            purity_vmap = jax.vmap(purity)

            for weight, rf, log_prob in zip(
                reward_weights, rho_finals[1:], log_probs[1:]
            ):
                if (
                    weight != 0.0
                ):  # Supposed to cut branches in jax's computational graph -> less memory usage
                    purity_values = purity_vmap(rho=rf)
                    loss_sum1 += -weight * jnp.mean(purity_values)
                    loss_sum2 += -weight * jnp.mean(
                        log_prob * jax.lax.stop_gradient(purity_values)
                    )
                    reward += weight * jnp.mean(purity_values)

        return loss_sum1 + loss_sum2, reward

    train_key, eval_key = jax.random.split(train_eval_key)

    best_model_params, iter_idx, reward_history = _train(
        loss_fn=loss_fn,
        trainable_params=trainable_params,
        max_iter=max_iter,
        learning_rate=learning_rate,
        convergence_threshold=convergence_threshold,
        prng_key=train_key,
        progress=progress,
        early_stop=early_stop,
        convergence_window=convergence_window,
        convergence_patience=convergence_patience,
    )

    result = _evaluate(
        init_state=init_state,
        target_state=target_state,
        parameterized_gates=parameterized_gates,
        measurement_indices=measurement_indices,
        param_constraints=param_constraints,
        c_ops=c_ops,
        decay_indices=decay_indices,
        param_shapes=param_shapes,
        best_model_params=best_model_params,
        mode=mode,
        num_time_steps=eval_time_steps,
        evo_type=evo_type,
        eval_batch_size=eval_batch_size,
        prng_key=eval_key,
        h_initial_state=h_initial_state,
        rnn_model=rnn_model,
        goal=goal,
        num_iterations=iter_idx,
        reward_history=reward_history,
    )

    return result


def _train(
    loss_fn,
    trainable_params,
    prng_key,
    max_iter,
    learning_rate,
    convergence_threshold,
    progress,
    early_stop,
    convergence_window,
    convergence_patience,
):
    """
    Train the model using the specified optimizer.
    """
    # Optimization
    # set up optimizer and training state
    best_model_params, iter_idx, reward_history = optimize_adam_feedback(
        loss_fn,
        trainable_params,
        max_iter,
        learning_rate,
        convergence_threshold,
        prng_key,
        progress,
        early_stop,
        convergence_window,
        convergence_patience,
    )

    # Due to the complex parameter l-bfgs is very slow and leads to bad results so is omitted

    return best_model_params, iter_idx, reward_history


def _evaluate(
    init_state,
    target_state,
    parameterized_gates,
    measurement_indices,
    param_shapes,
    param_constraints,
    c_ops,
    decay_indices,
    best_model_params,
    mode,
    num_time_steps,
    evo_type,
    eval_batch_size,
    prng_key,
    h_initial_state,
    goal,
    rnn_model,
    num_iterations,
    reward_history=None,
):
    """
    Evaluate the model using the best parameters found during training.
    """
    if mode == "no-measurement":
        rho_finals, _, returned_params = calculate_trajectory(
            rho_cav=init_state,
            parameterized_gates=parameterized_gates,
            measurement_indices=measurement_indices,
            param_constraints=param_constraints,
            c_ops=c_ops,
            decay_indices=decay_indices,
            initial_params=best_model_params,
            param_shapes=param_shapes,
            time_steps=num_time_steps,
            evo_type=evo_type,
            batch_size=eval_batch_size,
            rng_key=prng_key,
        )
    elif mode == "nn":
        rho_finals, _, returned_params = calculate_trajectory(
            rho_cav=init_state,
            parameterized_gates=parameterized_gates,
            measurement_indices=measurement_indices,
            param_constraints=param_constraints,
            c_ops=c_ops,
            decay_indices=decay_indices,
            initial_params=best_model_params['initial_params'],
            param_shapes=param_shapes,
            time_steps=num_time_steps,
            rnn_model=rnn_model,
            rnn_params=best_model_params['rnn_params'],
            rnn_state=h_initial_state,
            evo_type=evo_type,
            batch_size=eval_batch_size,
            rng_key=prng_key,
        )
    elif mode == "lookup":
        rho_finals, _, returned_params = calculate_trajectory(
            rho_cav=init_state,
            parameterized_gates=parameterized_gates,
            measurement_indices=measurement_indices,
            param_constraints=param_constraints,
            c_ops=c_ops,
            decay_indices=decay_indices,
            initial_params=best_model_params['initial_params'],
            param_shapes=param_shapes,
            time_steps=num_time_steps,
            lut=best_model_params['lookup_table'],
            evo_type=evo_type,
            batch_size=eval_batch_size,
            rng_key=prng_key,
        )
    else:
        raise ValueError(
            "Invalid mode. Choose 'nn' or 'lookup' or 'no-measurement'."
        )

    rho_final = rho_finals[-1]
    final_fidelity = None
    final_purity = None
    fidelity_each_timestep = []
    purity_each_timestep = []

    if goal in ["fidelity", "both"]:
        fidelity_vmap = jax.vmap(
            lambda rf: fidelity(
                C_target=target_state, U_final=rf, evo_type=evo_type
            )
        )

        for rho_final in rho_finals:
            fidelity_each_timestep.append(fidelity_vmap(rho_final))

        final_fidelity = fidelity_each_timestep[-1].mean()

    if goal in ["purity", "both"]:
        purity_vmap = jax.vmap(purity)

        for rho_final in rho_finals:
            purity_each_timestep.append(purity_vmap(rho=rho_final))

        final_purity = purity_each_timestep[-1].mean()

    if goal not in ["purity", "fidelity", "both"]:
        raise ValueError(
            "Invalid goal. Choose 'purity', 'fidelity', or 'both'."
        )

    return FgResult(
        optimized_trainable_parameters=best_model_params,
        final_purity=final_purity,
        purity_each_timestep=purity_each_timestep,
        final_fidelity=final_fidelity,
        fidelity_each_timestep=fidelity_each_timestep,
        iterations=num_iterations,
        final_state=rho_final,
        returned_params=returned_params,
        reward_history=reward_history,
    )
