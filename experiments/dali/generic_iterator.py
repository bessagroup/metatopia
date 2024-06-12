import nvidia.dali.fn as fn
from nvidia.dali.plugin.jax import data_iterator

import jax

print(f"JAX running on {jax.default_backend()}")

image_dir = "experiments/dali/images"


def simple_pipeline():
    jpegs, labels = fn.readers.file(file_root=image_dir,
                                    name="image_reader",
                                    random_shuffle=True)
    images = fn.decoders.image(jpegs)
    images = images.gpu()
    images = fn.resize(images, resize_x=256, resize_y=256)

    return images, labels


# Iterator functions produces iterators given a batch size
iterator_fn = data_iterator(simple_pipeline,
                            output_map=["images", "labels"],
                            reader_name="image_reader")

iterator = iterator_fn(batch_size=8, seed=0)

batch = next(iterator)

from matplotlib import gridspec
import matplotlib.pyplot as plt


def show_image(images):
    columns = 4
    rows = (images.shape[0] + 1) // (columns)
    plt.figure(figsize=(12, (12 // columns) * rows))
    gs = gridspec.GridSpec(rows, columns)
    for j in range(rows * columns):
        plt.subplot(gs[j])
        plt.axis("off")
        plt.imshow(images[j])
    plt.show()


show_image(batch["images"])
