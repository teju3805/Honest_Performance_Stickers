
import time
import numpy as np
import numba
import pandas as pd

from pysa.sa import Solver
from loader import to_pysa_qubo, cut_value


@numba.njit
def seed_numba_rng(seed):
    np.random.seed(seed)


def validate_result(graph, state, reported_energy, tolerance=1e-5):
    state = np.asarray(state, dtype=float)

    if state.shape != (graph.n,):
        raise ValueError("Invalid state length.")

    if not np.all(np.isin(state, [0.0, 1.0])):
        raise ValueError("State must contain only 0 and 1.")

    bitstring = "".join(str(int(bit)) for bit in state)
    actual_cut = cut_value(graph, bitstring)
    actual_energy = -actual_cut

    return {
        "state": bitstring,
        "cut": float(actual_cut),
        "energy": float(actual_energy),
        "reported_energy": float(reported_energy),
        "energy_valid": bool(
            np.isclose(actual_energy, float(reported_energy), atol=tolerance)
        )
    }


SA_SCHEDULES = ("geometric", "fixed")


def annealing_temperatures(min_temp, max_temp, num_sweeps, num_steps):
    """
    Geometric cooling schedule from max_temp down to min_temp.

    Returns (temperatures, sweeps_per_step). The sweeps add up to exactly
    num_sweeps, so annealed SA does the same number of sweeps per chain as
    parallel tempering does per replica.
    """
    num_steps = max(1, min(int(num_steps), int(num_sweeps)))

    if num_steps == 1:
        temperatures = np.array([min_temp], dtype=float)
    else:
        temperatures = np.geomspace(max_temp, min_temp, num_steps)

    base, extra = divmod(int(num_sweeps), num_steps)
    sweeps = np.full(num_steps, base, dtype=int)
    sweeps[-1] += extra

    return temperatures, sweeps


def run_classical(
    graph,
    solver_type="sa",
    seed=42,
    num_sweeps=4000,
    num_reads=5,
    num_replicas=8,
    min_temp=0.1,
    max_temp=5.0,
    sa_schedule="geometric",
    num_temperature_steps=50
):
    """
    Run PySA on the graph's Max-Cut QUBO.

    solver_type="pt": parallel tempering. num_replicas replicas at fixed,
        geometrically spaced temperatures between min_temp and max_temp,
        with replica exchange.

    solver_type="sa" with sa_schedule="geometric" (default): simulated
        annealing. num_replicas independent chains per read, each cooled
        from max_temp to min_temp in num_temperature_steps steps, using
        PySA's Metropolis sweeps and carrying each chain's state from one
        temperature to the next. Same temperature range, sweeps and chains
        as PT, so both classical solvers get equal effort.

    solver_type="sa" with sa_schedule="fixed": the pilot configuration
        (Metropolis replicas at fixed temperatures, no exchange, no
        cooling). Kept only to reproduce the November pilot.
    """
    if solver_type not in ("sa", "pt"):
        raise ValueError("solver_type must be 'sa' or 'pt'.")

    if sa_schedule not in SA_SCHEDULES:
        raise ValueError(f"sa_schedule must be one of {SA_SCHEDULES}.")

    if num_temperature_steps <= 0:
        raise ValueError("num_temperature_steps must be positive.")

    if num_sweeps <= 0 or num_reads <= 0 or num_replicas <= 0:
        raise ValueError("Sweeps, reads and replicas must be positive.")

    if min_temp <= 0 or max_temp <= min_temp:
        raise ValueError("Invalid temperature range.")

    qubo = np.asarray(to_pysa_qubo(graph), dtype=np.float32)

    solver = Solver(
        problem=qubo,
        problem_type="qubo",
        float_type="float32"
    )

    use_pt = solver_type == "pt"
    annealed = solver_type == "sa" and sa_schedule == "geometric"

    temperatures, sweeps_per_step = annealing_temperatures(
        min_temp, max_temp, num_sweeps, num_temperature_steps
    )

    def seed_all(value):
        np.random.seed(value)
        seed_numba_rng(int(value))

    def anneal_once(schedule_temps, schedule_sweeps):
        """
        One annealing read: num_replicas chains cooled together through
        the schedule. Returns a row shaped like a metropolis_update row.
        """
        states = "random"
        best_state = None
        best_energy = np.inf
        init_us = 0
        runtime_us = 0

        for temp, sweeps in zip(schedule_temps, schedule_sweeps):
            if sweeps <= 0:
                continue

            step = solver.metropolis_update(
                num_sweeps=int(sweeps),
                num_reads=1,
                num_replicas=num_replicas,
                temps=np.full(num_replicas, temp),
                initialize_strategy=states,
                parallel=False,
                use_pt=False,
                recompute_energy=True,
                return_dataframe=False,
                verbose=False
            )[0]

            init_us += int(step["init_time (us)"])
            runtime_us += int(step["runtime (us)"])
            states = np.asarray(step["states"], dtype=np.float32)

            if float(step["best_energy"]) < best_energy:
                best_energy = float(step["best_energy"])
                best_state = np.asarray(step["best_state"]).copy()

        return {
            "states": states,
            "energies": np.array(
                [solver.get_energy(state) for state in states]
            ),
            "best_state": best_state,
            "best_energy": best_energy,
            "init_time (us)": init_us,
            "runtime (us)": runtime_us,
        }

    def execute(sweeps, reads):
        if annealed:
            if sweeps == num_sweeps:
                schedule = (temperatures, sweeps_per_step)
            else:
                schedule = annealing_temperatures(
                    min_temp, max_temp, sweeps, 1
                )
            return pd.DataFrame([
                anneal_once(*schedule) for _ in range(reads)
            ])

        return solver.metropolis_update(
            num_sweeps=sweeps,
            num_reads=reads,
            num_replicas=num_replicas,
            min_temp=min_temp,
            max_temp=max_temp,
            parallel=False,
            use_pt=use_pt,
            recompute_energy=True,
            return_dataframe=True,
            verbose=False
        )

    # Warm-up: exclude first-time compilation from benchmark timing.
    seed_all(seed)
    warmup_start = time.perf_counter()
    execute(sweeps=1, reads=1)
    warmup_runtime = time.perf_counter() - warmup_start

    # Reset seeds so the measured run starts reproducibly.
    seed_all(seed)

    wall_start = time.perf_counter()
    raw_results = execute(
        sweeps=num_sweeps,
        reads=num_reads
    )
    wall_runtime = time.perf_counter() - wall_start

    results = []
    replica_results = []

    total_init_time = 0
    total_solver_runtime = 0

    for read_index, (_, row) in enumerate(raw_results.iterrows()):

        total_init_time += int(row["init_time (us)"])
        total_solver_runtime += int(row["runtime (us)"])

        states = np.asarray(row["states"], dtype=float)
        energies = np.asarray(row["energies"], dtype=float)

        if states.ndim == 1:
            states = states.reshape(1, -1)

        if energies.ndim == 0:
            energies = energies.reshape(1)

        if len(states) != len(energies):
            raise ValueError("Replica states and energies do not match.")

        for replica_index, (state, energy) in enumerate(
            zip(states, energies)
        ):
            replica = validate_result(graph, state, energy)

            replica.update({
                "read_index": read_index,
                "replica_index": replica_index,
                "seed": seed,
                "solver": solver_type
            })

            if not replica["energy_valid"]:
                raise ValueError("Replica energy validation failed.")

            replica_results.append(replica)

        best = validate_result(
            graph,
            row["best_state"],
            row["best_energy"]
        )

        best.update({
            "read_index": read_index,
            "seed": seed,
            "solver": solver_type
        })

        if not best["energy_valid"]:
            raise ValueError("Best-state energy validation failed.")

        results.append(best)

    if not results or not replica_results:
        raise ValueError("PySA returned no results.")

    best_result = max(results, key=lambda item: item["cut"])

    return {
        "solver": solver_type,
        "seed": seed,
        "parameters": {
            "num_sweeps": num_sweeps,
            "num_reads": num_reads,
            "num_replicas": num_replicas,
            "min_temp": min_temp,
            "max_temp": max_temp,
            "sa_schedule": sa_schedule if solver_type == "sa" else None,
            "num_temperature_steps": (
                int(len(temperatures)) if annealed else None
            )
        },
        "warmup_runtime_seconds": warmup_runtime,
        "wall_runtime_seconds": wall_runtime,
        "initialization_time_seconds": total_init_time / 1e6,
        "solver_runtime_seconds": total_solver_runtime / 1e6,
        "results": results,
        "replica_results": replica_results,
        "best_result": best_result,
        "best_cut": best_result["cut"],
        "mean_cut": float(np.mean([r["cut"] for r in results])),
        "total_replicas_validated": len(replica_results),
        "validation_passed": True
    }


def run_sa(graph, **kwargs):
    return run_classical(graph, solver_type="sa", **kwargs)


def run_pt(graph, **kwargs):
    return run_classical(graph, solver_type="pt", **kwargs)
