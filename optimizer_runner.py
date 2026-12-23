
import time
import numpy as np
from scipy.optimize import minimize

from qaoa_depth_runner import run_qaoa, calculate_expected_cut
from fast_qaoa import MaxCutQAOA


BACKENDS = ("hybridq", "fast")

# Largest graph whose final angles are re-checked with HybridQ when the
# fast backend is used (HybridQ's Python expected-cut loop is slow above this).
HYBRIDQ_VALIDATION_MAX_NODES = 12

# HybridQ simulates in single precision (complex64), so cross-checks
# between the two simulators use this tolerance.
CROSS_CHECK_TOLERANCE = 1e-4


OPTIMIZERS = ("COBYLA", "NELDER-MEAD", "SPSA", "ADAM")
INITIAL_STRATEGIES = ("fixed", "random")
GRAPH_STRATEGIES = ("fixed_angle",)

# Fixed starting angles used by the November pilot.
FIXED_GAMMA = 0.5
FIXED_BETA = 0.25


def parameter_bounds(p):
    """Return bounds for gamma and beta parameters."""
    return (
        [(0.0, np.pi)] * p
        + [(0.0, np.pi / 2)] * p
    )


def initial_angles(p, seed=42, strategy="fixed"):
    """
    Return the 2*p starting parameters [gammas..., betas...].

    "fixed"  : gamma = 0.5, beta = 0.25 in every layer (pilot setting).
               Every seed starts from the same point, so deterministic
               optimizers (COBYLA, Nelder-Mead, Adam) repeat exactly.
    "random" : angles drawn uniformly inside the parameter bounds from a
               generator seeded by `seed`. Different seeds give
               independent starts; the same seed reproduces the start.
               The draw uses its own generator stream, so it does not
               change the SPSA perturbations drawn from `seed`.
    """
    if strategy not in INITIAL_STRATEGIES:
        raise ValueError(
            f"Unknown initial strategy. Choose from {INITIAL_STRATEGIES}."
        )

    if strategy == "fixed":
        return np.concatenate([
            np.full(p, FIXED_GAMMA),
            np.full(p, FIXED_BETA)
        ])

    start_rng = np.random.default_rng([int(seed), 1])
    lower, upper = np.array(parameter_bounds(p), dtype=float).T
    return start_rng.uniform(lower, upper)


def fixed_angle_p1(graph):
    """
    Known good p = 1 angles for (near-)regular graphs: for a triangle-free
    d-regular graph the p = 1 expected cut is maximised at
    gamma = arctan(1 / sqrt(d - 1)), beta = pi / 8 (Wang, Hadfield, Jiang
    and Rieffel 2018; Wurtz and Lykov 2021). Uses the rounded mean degree,
    so it is a heuristic start for irregular graphs, not an optimum.
    """
    if graph.n == 0 or graph.m == 0:
        return np.array([0.5, np.pi / 8])
    degree = max(2, int(round(2 * graph.m / graph.n)))
    return np.array([np.arctan(1 / np.sqrt(degree - 1)), np.pi / 8])


def interp_angles(gammas, betas):
    """
    INTERP initialisation (Zhou et al., PRX 10, 021067, 2020): linear
    interpolation of the optimised depth-p angles to a depth-(p+1) start.
    """
    def extend(values):
        values = np.asarray(values, dtype=float)
        p = len(values)
        padded = np.concatenate([[0.0], values, [0.0]])
        return np.array([
            (i - 1) / p * padded[i - 1] + (p - i + 1) / p * padded[i]
            for i in range(1, p + 2)
        ])

    return np.concatenate([extend(gammas), extend(betas)])


def clip_parameters(parameters, bounds):
    """Keep all parameters within their valid ranges."""
    return np.array([
        np.clip(value, lower, upper)
        for value, (lower, upper) in zip(parameters, bounds)
    ], dtype=float)


def run_optimizer(
    graph,
    p,
    optimizer="COBYLA",
    seed=42,
    max_evaluations=200,
    initial_parameters=None,
    initial_strategy="fixed",
    backend="hybridq",
    shots=0,
    initial_label=None,
    optimizer_options=None,
    objective=None,
    simulator=None,
    hybridq_check=None):
    """
    Optimize QAOA parameters using COBYLA, Nelder-Mead,
    SPSA, or Adam.

    All optimizers share the same objective-evaluation budget.
    Final validation is counted separately.

    backend="hybridq": every evaluation runs the HybridQ circuit (pilot).
    backend="fast": evaluations use fast_qaoa.MaxCutQAOA; the final
        angles are re-checked with HybridQ for graphs up to
        HYBRIDQ_VALIDATION_MAX_NODES nodes and with the independent
        NumPy engine above that.
    shots > 0: also sample that many bitstrings from the final state and
        report the best sampled cut. The probability of measuring an
        optimal cut (p_optimal) is always reported exactly.
    initial_label: name recorded for given initial_parameters
        (for example "interp" or "transfer").
    objective: optional callable (gammas, betas) -> expected cut that
        replaces the simulator, e.g. noisy_dm.NoisyQAOA(...).expected_cut.
        Validation then re-evaluates the objective; no sampling.
    optimizer_options: tunable settings, defaults = pilot values:
        rhobeg (COBYLA, 0.2), simplex_scale (Nelder-Mead initial simplex
        size, None = SciPy default), spsa_a (0.08), spsa_c (0.12),
        adam_lr (0.025).
    """

    options = {
        "rhobeg": 0.2,
        "simplex_scale": None,
        "spsa_a": 0.08,
        "spsa_c": 0.12,
        "adam_lr": 0.025,
    }
    unknown = set(optimizer_options or {}) - set(options)
    if unknown:
        raise ValueError(f"Unknown optimizer options: {sorted(unknown)}")
    options.update(optimizer_options or {})

    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}.")

    optimizer = optimizer.upper().replace("_", "-")

    if optimizer not in OPTIMIZERS:
        raise ValueError(
            f"Unsupported optimizer. Choose from {OPTIMIZERS}."
        )

    if p not in (1, 2, 3):
        raise ValueError("p must be 1, 2, or 3.")

    if max_evaluations < 2:
        raise ValueError("max_evaluations must be at least 2.")

    rng = np.random.default_rng(seed)
    bounds = parameter_bounds(p)

    if initial_parameters is None and initial_strategy == "fixed_angle":
        if p != 1:
            raise ValueError("fixed_angle starting angles are defined for p = 1 only.")
        initial_parameters = fixed_angle_p1(graph)
    elif initial_parameters is None:
        initial_parameters = initial_angles(p, seed, initial_strategy)
    else:
        initial_strategy = initial_label or "given"

    if simulator is None or simulator.graph is not graph:
        simulator = MaxCutQAOA(graph)

    initial_parameters = clip_parameters(
        np.asarray(initial_parameters, dtype=float),
        bounds
    )

    if len(initial_parameters) != 2 * p:
        raise ValueError("Expected exactly 2*p parameters.")

    evaluation_count = 0
    best_parameters = initial_parameters.copy()
    best_value = float("-inf")
    history = []

    def evaluate(parameters):
        nonlocal evaluation_count
        nonlocal best_parameters
        nonlocal best_value

        if evaluation_count >= max_evaluations:
            raise RuntimeError("Evaluation budget exhausted.")

        parameters = clip_parameters(parameters, bounds)

        if objective is not None:
            expected_cut = objective(parameters[:p], parameters[p:])
        elif backend == "fast":
            expected_cut = simulator.expected_cut(
                parameters[:p], parameters[p:]
            )
        else:
            statevector = run_qaoa(
                graph,
                parameters[:p],
                parameters[p:]
            )

            expected_cut = calculate_expected_cut(
                graph, statevector
            )

        evaluation_count += 1
        history.append(float(expected_cut))

        if expected_cut > best_value:
            best_value = float(expected_cut)
            best_parameters = parameters.copy()

        return -float(expected_cut)

    start_time = time.perf_counter()
    optimizer_success = False
    optimizer_message = ""

    try:
        if optimizer in ("COBYLA", "NELDER-MEAD"):

            method = (
                "COBYLA"
                if optimizer == "COBYLA"
                else "Nelder-Mead"
            )

            result = minimize(
                evaluate,
                x0=initial_parameters,
                method=method,
                bounds=bounds,
                options=(
                    {
                        "maxiter": max_evaluations,
                        "rhobeg": float(options["rhobeg"]),
                        "tol": 1e-3,
                        "disp": False
                     }
                    if optimizer == "COBYLA"
                    else {
                        "maxfev": max_evaluations,
                        "xatol": 1e-3,
                        "fatol": 1e-3,
                        "disp": False,
                        **(
                            {"initial_simplex": np.vstack([
                                initial_parameters,
                                initial_parameters
                                + float(options["simplex_scale"]) * np.eye(2 * p)
                            ])}
                            if options["simplex_scale"] is not None
                            else {}
                        )
                    }
                )  
            )  
            optimizer_success = bool(result.success)
            optimizer_message = str(result.message)

        elif optimizer == "SPSA":

            # Simultaneous Perturbation Stochastic Approximation.
            # Each iteration estimates a gradient using two evaluations.

            parameters = initial_parameters.copy()
            iterations = max_evaluations // 2

            a = float(options["spsa_a"])
            c = float(options["spsa_c"])
            alpha = 0.602
            gamma = 0.101

            for k in range(iterations):

                ak = a / ((k + 1) ** alpha)
                ck = c / ((k + 1) ** gamma)

                delta = rng.choice(
                    [-1.0, 1.0],
                    size=2 * p
                )

                plus = clip_parameters(
                    parameters + ck * delta,
                    bounds
                )

                minus = clip_parameters(
                    parameters - ck * delta,
                    bounds
                )

                loss_plus = evaluate(plus)
                loss_minus = evaluate(minus)

                gradient = (
                    (loss_plus - loss_minus)
                    / (2.0 * ck * delta)
                )

                parameters = clip_parameters(
                    parameters - ak * gradient,
                    bounds
                )

            optimizer_success = None
            optimizer_message = (
                "SPSA completed its evaluation budget; "
                "convergence was not independently certified."
            )

        elif optimizer == "ADAM":

            # Adam with central finite-difference gradients.

            parameters = initial_parameters.copy()

            learning_rate = float(options["adam_lr"])
            beta1 = 0.9
            beta2 = 0.999
            epsilon = 1e-8

            first_moment = np.zeros(2 * p)
            second_moment = np.zeros(2 * p)

            # One base evaluation plus two evaluations per parameter
            # for each numerical gradient.

            gradient_cost = 2 * (2 * p) + 1
            iterations = max(
                1,
                (max_evaluations - 1) // gradient_cost
            )

            for iteration in range(1, iterations + 1):

                current_loss = evaluate(parameters)
                gradient = np.zeros(2 * p)

                step = 1e-3

                for j in range(2 * p):

                    plus = parameters.copy()
                    minus = parameters.copy()

                    plus[j] += step
                    minus[j] -= step

                    plus = clip_parameters(plus, bounds)
                    minus = clip_parameters(minus, bounds)

                    actual_step = plus[j] - minus[j]

                    if actual_step == 0:
                        gradient[j] = 0.0
                        continue

                    loss_plus = evaluate(plus)
                    loss_minus = evaluate(minus)

                    gradient[j] = (
                        loss_plus - loss_minus
                    ) / actual_step

                first_moment = (
                    beta1 * first_moment
                    + (1 - beta1) * gradient
                )

                second_moment = (
                    beta2 * second_moment
                    + (1 - beta2) * (gradient ** 2)
                )

                corrected_first = (
                    first_moment / (1 - beta1 ** iteration)
                )

                corrected_second = (
                    second_moment / (1 - beta2 ** iteration)
                )

                parameters = clip_parameters(
                    parameters
                    - learning_rate * corrected_first
                    / (np.sqrt(corrected_second) + epsilon),
                    bounds
                )

            optimizer_success =  None
            optimizer_message = (
                "Adam completed its numerical-gradient iterations; "
                "convergence was not independently certified."
            )

    except RuntimeError as error:
        optimizer_message = str(error)

    wall_runtime = time.perf_counter() - start_time

    # Validate the best parameters found during optimization with an
    # independent simulator path.
    validation_start = time.perf_counter()

    if objective is not None:
        validation_expected_cut = objective(best_parameters[:p], best_parameters[p:])
        validator = "objective-repeat"
        tolerance = 1e-9
    elif backend == "hybridq" or (
        graph.n <= HYBRIDQ_VALIDATION_MAX_NODES and hybridq_check is not False
    ):
        best_statevector = run_qaoa(
            graph,
            best_parameters[:p],
            best_parameters[p:]
        )

        validation_expected_cut = calculate_expected_cut(
            graph,
            best_statevector
        )
        validator = "hybridq"
        tolerance = 1e-5 if backend == "hybridq" else CROSS_CHECK_TOLERANCE
    else:
        other_engine = "numpy" if simulator.engine == "c" else "c"
        try:
            checker = simulator.clone(other_engine)
        except RuntimeError:
            checker = simulator.clone("numpy")
        validation_expected_cut = checker.expected_cut(
            best_parameters[:p], best_parameters[p:]
        )
        validator = f"fast-{checker.engine}"
        tolerance = 1e-8

    validation_runtime = time.perf_counter() - validation_start

    if not np.isclose(
        validation_expected_cut,
        best_value,
        atol=tolerance * max(1.0, abs(best_value))
    ):
        raise RuntimeError("Final validation did not match best result.")

    analysis = simulator.analyse(
        best_parameters[:p], best_parameters[p:],
        shots=0 if objective is not None else shots,
        seed=None if shots <= 0 else int(seed) + 7919
    )
    if objective is not None:
        # noiseless figures would be misleading for a noisy objective
        analysis.update(expected_ratio=best_value / analysis["optimum"],
                        p_optimal=None, shots=0)

    return {
        "optimizer": optimizer,
        "p": p,
        "seed": seed,
        "initial_strategy": initial_strategy,
        "initial_parameters": initial_parameters.tolist(),
        "best_gammas": best_parameters[:p].tolist(),
        "best_betas": best_parameters[p:].tolist(),
        "best_expected_cut": float(best_value),
        "validation_expected_cut": float(validation_expected_cut),
        "optimizer_success": optimizer_success,
        "optimizer_message": optimizer_message,
        "objective_evaluations": evaluation_count,
        "validation_evaluations": 1,
        "backend": backend,
        "optimizer_options": options,
        "engine": simulator.engine if backend == "fast" else "hybridq-numpy",
        "validator": validator,
        "optimum": analysis["optimum"],
        "expected_ratio": analysis["expected_ratio"],
        "p_optimal": analysis["p_optimal"],
        "shots": analysis["shots"],
        "best_sampled_cut": analysis.get("best_sampled_cut"),
        "best_sampled_bitstring": analysis.get("best_sampled_bitstring"),
        "shots_at_optimum": analysis.get("shots_at_optimum"),
        "wall_runtime_seconds": float(wall_runtime),
        "validation_runtime_seconds": float(validation_runtime),
        "history": history
    }
