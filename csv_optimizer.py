import os
import pickle
import shutil
import subprocess
import time

import ansys_config as ansys_cfg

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


# ---------------------------------------------------------
# HFSS output paths
# ---------------------------------------------------------

# Use the paths from ansys_config.py so the HFSS script
# and optimizer always refer to the same files.
S11_CSV_PATH = ansys_cfg.EXPORT_CSV
GAIN_CSV_PATH = ansys_cfg.EXPORT_GAIN_CSV
DONE_FILE = ansys_cfg.DONE_FILE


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


# Use two particles for the first automatic test.
N_PARTICLES = 2

# Run one complete generation for the first test.
N_GENERATIONS = 1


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
            seed=2,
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


def print_score(stats, optimizer_score):
    print("Optimizer score:", optimizer_score)
    print("Best S11:", stats["best_s11_db"], "dB")
    print(
        "Best S11 frequency:",
        stats["best_s11_frequency_ghz"],
        "GHz",
    )
    print("Best gain:", stats["best_gain_db"], "dBi")
    print(
        "Best gain frequency:",
        stats["best_gain_frequency_ghz"],
        "GHz",
    )
    print("Delta f:", stats["delta_f_ghz"], "GHz")
    print("S11 component:", stats["s11_score"])
    print("Gain component:", stats["gain_score"])
    print(
        "Alignment component:",
        stats["delta_f_score"],
    )
    print("Positive band score:", stats["band_score"])


def run_candidate_in_ansys(
    candidate_script,
    timeout_seconds=7200,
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

    subprocess.run(
        command,
        check=True,
        timeout=timeout_seconds,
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
    """
    Export, simulate, archive, and score one particle.
    """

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

    # -----------------------------------------------------
    # Generate the archived candidate script
    # -----------------------------------------------------

    export_design_vector_to_hfss(
        design_vector,
        filename=candidate_script,
        object_prefix="WGS_CURRENT",
    )

    # Keep a copy with the convenient current name.
    shutil.copy2(
        candidate_script,
        CURRENT_CANDIDATE_PATH,
    )

    print("Candidate script:")
    print(candidate_script)

    # -----------------------------------------------------
    # Launch HFSS and wait for completion
    # -----------------------------------------------------

    run_candidate_in_ansys(
        candidate_script
    )

    # -----------------------------------------------------
    # Score the exported simulation data
    # -----------------------------------------------------

    optimizer_score, stats = score_hfss_csv(
        S11_CSV_PATH,
        GAIN_CSV_PATH,
    )

    # -----------------------------------------------------
    # Archive this candidate's CSV files
    # -----------------------------------------------------

    archived_s11 = os.path.join(
        result_folder,
        "s11_export.csv",
    )

    archived_gain = os.path.join(
        result_folder,
        "gain_export.csv",
    )

    shutil.copy2(
        S11_CSV_PATH,
        archived_s11,
    )

    shutil.copy2(
        GAIN_CSV_PATH,
        archived_gain,
    )

    print()
    print("Optimizer score:", optimizer_score)
    print(
        "Best S11:",
        stats["best_s11_db"],
        "dB",
    )
    print(
        "Best S11 frequency:",
        stats["best_s11_frequency_ghz"],
        "GHz",
    )
    print(
        "Best gain:",
        stats["best_gain_db"],
        "dBi",
    )
    print(
        "Best gain frequency:",
        stats["best_gain_frequency_ghz"],
        "GHz",
    )
    print(
        "Delta f:",
        stats["delta_f_ghz"],
        "GHz",
    )
    print(
        "Positive band score:",
        stats["band_score"],
    )

    print()
    print("Archived S11:")
    print(archived_s11)

    print("Archived gain:")
    print(archived_gain)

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

        optimizer.tell(
            generation_scores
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
            "Best optimizer score:",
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