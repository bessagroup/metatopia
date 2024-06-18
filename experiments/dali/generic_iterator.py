import os
import shutil
import tempfile
import time
from glob import glob

import jax
import matplotlib.pyplot as plt
import numpy as np
from metatopia import Problem
from nvidia.dali import fn, pipeline_def
from nvidia.dali.plugin import jax as dax
from nvidia.dali.plugin.jax import data_iterator


data_dir = "experiments/dali/g_data/dataset_1k/dataset_1k"


@data_iterator(
    output_map=["forces", "normals", "target_vf", "reference_compliance"],
    reader_name="forces",
    auto_reset=True,
)
def iterator_fn():
    forces = fn.readers.numpy(
        file_root=data_dir, file_filter="*forces.npy", name="forces"
    )
    normals = fn.readers.numpy(
        file_root=data_dir, file_filter="*normals.npy", name="normals"
    )
    target_vf = fn.readers.numpy(
        file_root=data_dir, file_filter="*target_vf.npy", name="target_vf"
    )

    reference_compliance = fn.readers.numpy(
        file_root=data_dir,
        file_filter="*reference_compliance.npy",
        name="ref_compliance",
    )

    return forces, normals, target_vf, reference_compliance


batch_size = 1
n_test = 2_000
iterator = iterator_fn(batch_size=batch_size)


def get_next(iterator):
    try:
        return next(iterator)
    except StopIteration:
        iterator.reset()
        return next(iterator)


start = time.time()
batch = get_next(iterator)
problem = Problem(**batch)
print(problem)

print(batch)
end = time.time()


# data1 = run(pipe1())
