import os
import shutil
import tempfile
import time
from glob import glob

import jax
import matplotlib.pyplot as plt
import numpy as np
from nvidia.dali import fn, pipeline_def
from nvidia.dali.plugin.jax import data_iterator
from PIL import Image


def get_iterator_fn(data_dir: str):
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

        return forces.gpu(), normals.gpu(), target_vf.gpu(), reference_compliance.gpu()

    return iterator_fn


def get_next(iterator):
    try:
        return next(iterator)
    except StopIteration:
        iterator.reset()
        return next(iterator)
