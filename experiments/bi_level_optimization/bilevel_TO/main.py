"""
Main entry point of the experiment.

Functions
---------

main
    Main script to call
pre_processing
    Pre-processing steps
process
    Main process to execute

TODO:
- From file: adjusting the path from cwd to config path of prev exp
"""

#
#                                                                       Modules
# =============================================================================

# Standard
from pathlib import Path
from time import sleep
import sys

# Third-party
import hydra
from f3dasm import ExperimentData
from f3dasm.design import Domain, grid
# from hydra.utils import instantiate

# Local
from exp_mbb_2d import BLTO_MBB_2D_GEN


def pre_processing(config):
    """Create a DoE and store it to disk."""
    f3dasm_cfg = config.f3dasm
    sampler = grid()
    domain = Domain.from_yaml(f3dasm_cfg.domain)
    # Make a new study
    if f3dasm_cfg.exp_data_from_sampling:
        experiment_data = ExperimentData(domain=domain)
        sampler.arm(experiment_data)
        experiment_data = sampler.call(experiment_data)
    else:
        # Continue previous study
        experiment_data = ExperimentData.from_file(
            Path.cwd())  # Change: CWD to prev directory
        data_errored = experiment_data.select_with_status(
            'error')
        data_open = experiment_data.select_with_status(
            'open')
        experiment_data = data_open.join(data_errored)
    experiment_data.store(Path.cwd())  # Path to prev exp
    return None


def process(config):
    """Main script that handles the execution of open jobs

    Parameters
    ----------
    config
        Hydra configuration file object
    """
    project_dir = Path().cwd()
    # Retrieve the ExperimentData object
    max_tries = 500
    tries = 0
    while tries < max_tries:
        try:
            data = ExperimentData.from_file(project_dir)
            break  # Break out of the loop if successful
        except FileNotFoundError:
            tries += 1
            sleep(10)
    if tries == max_tries:
        raise FileNotFoundError(f"Could not open ExperimentData after "
                                f"{max_tries} attempts.")
    data_generator = BLTO_MBB_2D_GEN(config)
    # data_generator.arm(data)
    # data_generator = instantiate(config.f3dasm.data_generator)
    # data_generator = data_generator(config=config)
    data = data_generator.call(data, mode=config.f3dasm.mode)

    if config.f3dasm.mode == 'sequential':
        # Store the ExperimentData to a csv file
        data.store()


@hydra.main(version_base=None, config_path="conf", config_name="conf_cluster")
def main(config):
    """Main script to call

    Parameters
    ----------
    config
        Configuration parameters defined in config.yaml
    """
    # Execute the initial_script for the first job
    if config.f3dasm.hpc.jobid == 0:
        pre_processing(config)
        process(config)

    elif config.f3dasm.hpc.jobid == -1:  # Sequential
        pre_processing(config)
        process(config)

    else:
        sleep(3*config.f3dasm.hpc.jobid)  # To asynchronize the jobs
        process(config)


if __name__ == "__main__":
    main()
