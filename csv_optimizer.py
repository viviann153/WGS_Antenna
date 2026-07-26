import os
import pickle
import shutil
import time
import json
import subprocess
import traceback
import numpy as np
import ansys_config as ansys_cfg
import base_antenna_config as base_cfg

from optimization_controller import (
    create_optimizer,
    export_design_vector_to_hfss,
    score_hfss_csv,
)


# ---------------------------------------------------------
# Main folders
# ---------------------------------------------------------

CURRENT_FOLDER = os.path.dirname(
    os.path.abspath(__file__)
)

CANDIDATES_DIR = os.path.join(
    CURRENT_FOLDER,
    "candidates",
)

RESULTS_DIR = os.path.join(
    CURRENT_FOLDER,
    "candidate_results",
)

CURRENT_CANDIDATE_PATH = os.path.join(
    CURRENT_FOLDER,
    "current_candidate.py",
)

STATE_FILE = os.path.join(
    CURRENT_FOLDER,
    "optimizer_state.pkl",
)

N_PARTICLES = 10
N_GENERATIONS = 6
RANDOM_SEED = 6

HISTORY_FILE = os.path.join(
    CURRENT_FOLDER,
    "optimization_history.jsonl",
)

GEOMETRY_CACHE_FILE = os.path.join(
    CURRENT_FOLDER,
    "geometry_cache.json",
)

BEST_RESULTS_DIR = os.path.join(
    CURRENT_FOLDER,
    "best_result",
)

os.makedirs(
    BEST_RESULTS_DIR,
    exist_ok=True,
)

# ---------------------------------------------------------
# HFSS output paths
# ---------------------------------------------------------

# Use the paths from ansys_config.py so the HFSS script
# and optimizer always refer to the same files.
S11_CSV_PATH = ansys_cfg.EXPORT_CSV
GAIN_CSV_PATH = ansys_cfg.EXPORT_GAIN_CSV
DONE_FILE = ansys_cfg.DONE_FILE

def _json_default(value):
    if isinstance(
        value,
        np.generic,
    ):
        return value.item()

    if isinstance(
        value,
        np.ndarray,
    ):
        return value.tolist()

    return str(value)


def load_geometry_cache():
    if not os.path.exists(
        GEOMETRY_CACHE_FILE
    ):
        return {}

    with open(
        GEOMETRY_CACHE_FILE,
        "r",
        encoding="utf-8",
    ) as file:
        return json.load(file)


def save_geometry_cache(cache):
    temporary_path = (
        GEOMETRY_CACHE_FILE
        + ".tmp"
    )

    with open(
        temporary_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            cache,
            file,
            indent=2,
            default=_json_default,
        )

    os.replace(
        temporary_path,
        GEOMETRY_CACHE_FILE,
    )


def append_history(record):
    with open(
        HISTORY_FILE,
        "a",
        encoding="utf-8",
    ) as file:
        file.write(
            json.dumps(
                record,
                default=_json_default,
            )
            + "\n"
        )
# ---------------------------------------------------------
# Create required folders
# ---------------------------------------------------------

os.makedirs(
    CANDIDATES_DIR,
    exist_ok=True,
)

os.makedirs(
    RESULTS_DIR,
    exist_ok=True,
)

for output_path in (
    S11_CSV_PATH,
    GAIN_CSV_PATH,
    DONE_FILE,
):
    output_folder = os.path.dirname(
        output_path
    )

    if output_folder:
        os.makedirs(
            output_folder,
            exist_ok=True,
        )


def save_state(
    optimizer,
    particle_index,
    generation_scores,
    generation_number,
):
    with open(STATE_FILE, "wb") as file:
        pickle.dump(
            {
                "optimizer": optimizer,
                "particle_index": particle_index,
                "generation_scores": generation_scores,
                "generation_number": generation_number,
            },
            file,
        )


def load_state():
    if not os.path.exists(STATE_FILE):
        optimizer = create_optimizer(
            n_particles=N_PARTICLES,
            seed=RANDOM_SEED,
            max_generations=N_GENERATIONS,
        )

        return (
            optimizer,
            0,
            [None] * N_PARTICLES,
            0,
        )

    with open(STATE_FILE, "rb") as file:
        data = pickle.load(file)

    return (
        data["optimizer"],
        data["particle_index"],
        data["generation_scores"],
        data["generation_number"],
    )


def print_score(
    stats,
    optimizer_score,
):
    print(
        "Optimizer score:",
        optimizer_score,
    )

    if stats.get("failed", False):
        print(
            "HFSS candidate failed:",
            stats.get("error"),
        )
        return

    print(
        "Best S11:",
        stats["best_s11_db"],
        "dB",
    )

    print(
        "Best S11 frequency:",
        stats[
            "best_s11_frequency_ghz"
        ],
        "GHz",
    )

    print(
        "Best gain:",
        stats["best_gain_db"],
        "dBi",
    )

    print(
        "Best gain frequency:",
        stats[
            "best_gain_frequency_ghz"
        ],
        "GHz",
    )

    print(
        "S11 component:",
        stats["s11_score"],
    )

    print(
        "Gain component:",
        stats["gain_score"],
    )

    print(
        "Alignment component:",
        stats["delta_f_score"],
    )

    print(
        "Target-frequency component:",
        stats["target_frequency_score"],
    )

    print(
        "S11 target component:",
        stats["s11_target_score"],
    )

    print(
        "Gain target component:",
        stats["gain_target_score"],
    )

    print(
        "Metal coverage fraction:",
        stats["combined_metal_fraction"],
    )

    print(
        "Cells changed during repair:",
        stats["repair_changed_count"],
    )

    print(
        "Repair penalty:",
        stats["repair_penalty"],
    )

    print(
        "Positive combined score:",
        stats["band_score"],
    )

def save_best_artifacts(
    optimizer,
    generation_number,
):
    best_vector, best_score = (
        optimizer.best()
    )

    vector_path = os.path.join(
        BEST_RESULTS_DIR,
        "best_design.npy",
    )

    np.save(
        vector_path,
        best_vector,
    )

    best_script_path = os.path.join(
        BEST_RESULTS_DIR,
        "best_candidate.py",
    )

    (
        _,
        geometry_stats,
    ) = export_design_vector_to_hfss(
        best_vector,
        filename=best_script_path,
        object_prefix="WGS_BEST",
        return_metadata=True,
    )

    summary = {
        "generation_saved": (
            generation_number
        ),
        "optimizer_score": (
            best_score
        ),
        "score_version": (
            base_cfg.SCORE_VERSION
        ),
        "geometry": geometry_stats,
    }

    with open(
        os.path.join(
            BEST_RESULTS_DIR,
            "best_summary.json",
        ),
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary,
            file,
            indent=2,
            default=_json_default,
        )

    print(
        "Saved best design to:",
        BEST_RESULTS_DIR,
    )

def run_candidate_in_ansys(
    candidate_script,
    timeout_seconds=3600,
):
    """
    Launch HFSS, run one generated candidate, wait for the
    simulation to finish, and verify the result files.
    """

    result_files = [
        ansys_cfg.EXPORT_CSV,
        ansys_cfg.EXPORT_GAIN_CSV,
        ansys_cfg.DONE_FILE,
    ]

    # Remove previous results so they cannot be reused.
    for path in result_files:
        if os.path.exists(path):
            os.remove(path)

    candidate_script = os.path.abspath(
        candidate_script
    )

    command = [
        ansys_cfg.ANSYS_EXE,
    ]

    if ansys_cfg.RUN_NON_GRAPHICAL:
        command.append("-ng")

    command.extend(
        [
            "-RunScript",
            candidate_script,
        ]
    )

    print()
    print("Launching HFSS:")
    print(" ".join(command))

    start_time = time.time()

    process = subprocess.Popen(
        command
    )

    try:
        return_code = process.wait(
            timeout=timeout_seconds
        )

    except subprocess.TimeoutExpired:
        print()
        print(
            "HFSS exceeded the timeout. "
            "Terminating its process tree."
        )

        # On Windows, /T terminates the child process tree,
        # and /F forces termination.
        subprocess.run(
            [
                "taskkill",
                "/PID",
                str(process.pid),
                "/T",
                "/F",
            ],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        try:
            process.wait(
                timeout=30
            )
        except subprocess.TimeoutExpired:
            pass

        raise TimeoutError(
            f"HFSS exceeded the "
            f"{timeout_seconds}-second timeout "
            f"for candidate script:\n"
            f"{candidate_script}"
        )

    if return_code != 0:
        raise subprocess.CalledProcessError(
            return_code,
            command,
        )

    elapsed = time.time() - start_time

    print(
        "HFSS process finished after",
        round(elapsed, 1),
        "seconds.",
    )

    if not os.path.exists(
    ansys_cfg.DONE_FILE
    ):
        error_log = os.path.join(
            os.path.dirname(
                ansys_cfg.DONE_FILE
            ),
            "hfss_error.txt",
        )

        automation_log = os.path.join(
            os.path.dirname(
                ansys_cfg.DONE_FILE
            ),
            "automation_log.txt",
        )

        details = ""

        if os.path.exists(error_log):
            with open(
                error_log,
                "r",
                encoding="utf-8",
                errors="replace",
            ) as file:
                details = file.read()

        raise RuntimeError(
            "HFSS closed without creating the completion "
            "marker.\n\n"
            f"Automation log:\n{automation_log}\n\n"
            f"HFSS error details:\n{details}"
        )

    if not os.path.exists(
        ansys_cfg.EXPORT_CSV
    ):
        raise FileNotFoundError(
            "HFSS did not create the S11 CSV:\n"
            + ansys_cfg.EXPORT_CSV
        )

    if not os.path.exists(
        ansys_cfg.EXPORT_GAIN_CSV
    ):
        raise FileNotFoundError(
            "HFSS did not create the gain CSV:\n"
            + ansys_cfg.EXPORT_GAIN_CSV
        )

    print("HFSS result files verified.")

def evaluate_particle(
    design_vector,
    generation_number,
    particle_index,
):
    candidate_id = (
        f"g{generation_number:03d}_"
        f"p{particle_index:03d}"
    )

    candidate_script = os.path.join(
        CANDIDATES_DIR,
        f"candidate_{candidate_id}.py",
    )

    result_folder = os.path.join(
        RESULTS_DIR,
        candidate_id,
    )

    os.makedirs(
        result_folder,
        exist_ok=True,
    )

    print()
    print("=" * 65)
    print("Evaluating:", candidate_id)
    print("=" * 65)

    (
        candidate_script,
        geometry_stats,
    ) = export_design_vector_to_hfss(
        design_vector,
        filename=candidate_script,
        object_prefix="WGS_CURRENT",
        return_metadata=True,
    )

    metadata_path = os.path.join(
        result_folder,
        "geometry_metadata.json",
    )

    with open(
        metadata_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            geometry_stats,
            file,
            indent=2,
            default=_json_default,
        )

    cache = load_geometry_cache()

    cache_key = (
        f"{ansys_cfg.SCORE_VERSION}:"
        f"{geometry_stats['geometry_hash']}"
        if hasattr(
            ansys_cfg,
            "SCORE_VERSION",
        )
        else (
            f"{base_cfg.SCORE_VERSION}:"
            f"{geometry_stats['geometry_hash']}"
        )
    )

    # Do not rerun an identical repaired geometry.
    if cache_key in cache:
        cached = cache[cache_key]

        optimizer_score = float(
            cached["optimizer_score"]
        )

        stats = dict(
            cached["stats"]
        )

        stats["reused_geometry"] = True

        print(
            "Identical repaired geometry found."
        )
        print(
            "Reusing previous HFSS score:",
            optimizer_score,
        )

        append_history(
            {
                "candidate_id": candidate_id,
                "generation": generation_number,
                "particle": particle_index,
                "optimizer_score": optimizer_score,
                "stats": stats,
                "geometry": geometry_stats,
                "reused_geometry": True,
            }
        )

        return optimizer_score, stats

    last_error = None

    for attempt in range(
        base_cfg.MAX_HFSS_RETRIES + 1
    ):
        try:
            print(
                f"HFSS attempt "
                f"{attempt + 1} of "
                f"{base_cfg.MAX_HFSS_RETRIES + 1}"
            )

            run_candidate_in_ansys(
                candidate_script
            )

            optimizer_score, stats = (
                score_hfss_csv(
                    ansys_cfg.EXPORT_CSV,
                    ansys_cfg.EXPORT_GAIN_CSV,
                    geometry_stats,
                )
            )

            stats["failed"] = False
            stats["reused_geometry"] = False

            break

        except Exception as error:
            last_error = error

            print(
                "Candidate attempt failed:"
            )
            print(error)

            traceback.print_exc()

            if (
                attempt
                < base_cfg.MAX_HFSS_RETRIES
            ):
                print(
                    "Waiting thirty seconds "
                    "before retrying."
                )
                time.sleep(30)

    else:
        optimizer_score = float(
            base_cfg.FAILED_OPTIMIZER_SCORE
        )

        stats = {
            "failed": True,
            "error": str(last_error),
            "band_score": None,
            "geometry_hash": (
                geometry_stats[
                    "geometry_hash"
                ]
            ),
            "score_version": (
                base_cfg.SCORE_VERSION
            ),
        }

    # Archive files only when they exist.
    for source_path, filename in (
        (
            ansys_cfg.EXPORT_CSV,
            "s11_export.csv",
        ),
        (
            ansys_cfg.EXPORT_GAIN_CSV,
            "gain_export.csv",
        ),
    ):
        if os.path.exists(source_path):
            shutil.copy2(
                source_path,
                os.path.join(
                    result_folder,
                    filename,
                ),
            )

    result_record = {
        "candidate_id": candidate_id,
        "generation": generation_number,
        "particle": particle_index,
        "optimizer_score": (
            optimizer_score
        ),
        "stats": stats,
        "geometry": geometry_stats,
        "reused_geometry": False,
    }

    with open(
        os.path.join(
            result_folder,
            "result.json",
        ),
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            result_record,
            file,
            indent=2,
            default=_json_default,
        )

    append_history(result_record)

    if not stats.get(
        "failed",
        False,
    ):
        cache[cache_key] = {
            "optimizer_score": (
                optimizer_score
            ),
            "stats": stats,
            "source_candidate": candidate_id,
        }

        save_geometry_cache(cache)

    print_score(
        stats,
        optimizer_score,
    )

    return optimizer_score, stats

def main():
    """
    Automatically evaluate every particle, update PSO,
    and continue until N_GENERATIONS is completed.
    """

    (
        optimizer,
        particle_index,
        generation_scores,
        generation_number,
    ) = load_state()

    while generation_number < N_GENERATIONS:
        print()
        print("#" * 65)
        print(
            "Starting generation:",
            generation_number,
        )
        print("#" * 65)

        # ask() returns every particle design in the
        # current PSO generation.
        designs = optimizer.ask()

        while particle_index < N_PARTICLES:
            print()
            print(
                "Generation:",
                generation_number,
                "Particle:",
                particle_index,
            )

            # Only run a particle that does not already
            # have a completed score.
            if generation_scores[
                particle_index
            ] is None:
                optimizer_score, stats = (
                    evaluate_particle(
                        designs[particle_index],
                        generation_number,
                        particle_index,
                    )
                )

                generation_scores[
                    particle_index
                ] = optimizer_score

            # Advance only after the simulation succeeds.
            particle_index += 1

            save_state(
                optimizer,
                particle_index,
                generation_scores,
                generation_number,
            )

        # -------------------------------------------------
        # All particles in this generation are complete
        # -------------------------------------------------

        if any(
            score is None
            for score in generation_scores
        ):
            raise RuntimeError(
                "One or more particle scores are missing."
            )

        print()
        print("Generation scores:")

        for index, score in enumerate(
            generation_scores
        ):
            print(
                f"Particle {index}: {score}"
            )
        generation_best_index = int(
            np.argmin(generation_scores)
        )

        generation_best_score = float(
            generation_scores[
                generation_best_index
            ]
        )

        print()
        print(
            "Best particle in this generation:",
            generation_best_index,
        )

        print(
            "Best score in this generation:",
            generation_best_score,
        )
        optimizer.tell(
            generation_scores
        )

        save_best_artifacts(
            optimizer,
            generation_number,
        )

        best_design, best_score = (
            optimizer.best()
        )

        print()
        print(
            "Generation",
            generation_number,
            "completed.",
        )

        print(
            "Global best optimizer score:",
            best_score,
        )

        # Prepare for the next generation.
        generation_number += 1
        particle_index = 0
        generation_scores = (
            [None] * N_PARTICLES
        )

        save_state(
            optimizer,
            particle_index,
            generation_scores,
            generation_number,
        )

    print()
    print("=" * 65)
    print("Automatic optimization completed.")
    print("=" * 65)


if __name__ == "__main__":
    main()