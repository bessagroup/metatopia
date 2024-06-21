from nvidia.dali import fn
from nvidia.dali.plugin.jax import data_iterator


def get_iterator_fn(data_dir: str, seed: int):
    @data_iterator(
        output_map=["forces", "normals", "target_vf", "reference_compliance"],
        reader_name="forces",
        auto_reset=False,
    )
    def iterator_fn():
        forces = fn.readers.numpy(
            file_root=data_dir,
            file_filter="*forces.npy",
            name="forces",
            random_shuffle=True,
            seed=seed,
        )

        normals = fn.readers.numpy(
            file_root=data_dir,
            file_filter="*normals.npy",
            name="normals",
            random_shuffle=True,
            seed=seed,
        )
        target_vf = fn.readers.numpy(
            file_root=data_dir,
            file_filter="*target_vf.npy",
            name="target_vf",
            random_shuffle=True,
            seed=seed,
        )

        reference_compliance = fn.readers.numpy(
            file_root=data_dir,
            file_filter="*reference_compliance.npy",
            name="ref_compliance",
            random_shuffle=True,
            seed=seed,
        )

        return (
            forces.gpu(),
            normals.gpu(),
            target_vf.gpu(),
            reference_compliance.gpu(),
        )

    return iterator_fn


def get_next(iterator):
    try:
        return next(iterator)
    except StopIteration:
        iterator.reset()
        return next(iterator)
