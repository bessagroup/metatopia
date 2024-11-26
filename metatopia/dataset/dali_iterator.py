from pathlib import Path
from typing import Tuple, Callable
from jaxtyping import Array, Num

try:
    from nvidia.dali import fn
    from nvidia.dali.plugin.jax import data_iterator
except ImportError:
    print("DALI not installed. Skipping DALI iterator.")


DataBatch = Tuple[Num[Array, "batch ..."]]


def get_iterator_fn(data_dir: Path, seed: int, without_gpu: bool = False):
    if not without_gpu:
        # Common keyword arguments for all readers
        common_kwd = {
            "file_root": data_dir,
            "seed": seed,
            "random_shuffle": True,
        }

        @data_iterator(
            output_map=[
                "forces",
                "normals",
                "target_vf",
                "reference_compliance",
                "strain_energy",
                "id",
            ],
            reader_name="forces",
            auto_reset=False,
        )
        def iterator_fn() -> DataBatch:

            forces = fn.readers.numpy(
                file_filter="*forces.npy", name="forces", **common_kwd
            )

            normals = fn.readers.numpy(
                file_filter="*normals.npy", name="normals", **common_kwd
            )
            target_vf = fn.readers.numpy(
                file_filter="*target_vf.npy", name="target_vf", **common_kwd
            )

            reference_compliance = fn.readers.numpy(
                file_filter="*reference_compliance.npy",
                name="reference_compliance",
                **common_kwd
            )

            strain_energy = fn.readers.numpy(
                file_filter="*strain_energy.npy",
                name="strain_energy",
                **common_kwd
            )

            id = fn.readers.numpy(file_filter="*id.npy", name="id", **common_kwd)

            return (
                forces.gpu(),
                normals.gpu(),
                target_vf.gpu(),
                reference_compliance.gpu(),
                strain_energy.gpu(),
                id.gpu(),
            )
    else:
        # load data from CPU as usual with numpy reader
        def iterator_fn():
            return None

    return iterator_fn


def get_next(iterator):
    try:
        return next(iterator)
    except StopIteration:
        iterator.reset()
        return next(iterator)
