directory1 = "experiments/topology_optimisation/data/default/test"
directory2 = directory = "dataset_test"

import metatopia as mtp

iterator_fn1 = mtp.dataset.get_iterator_fn(directory1, seed=0)
iterator_fn2 = mtp.dataset.get_iterator_fn(directory2, seed=0)

iterator1 = iterator_fn1(batch_size=1)
iterator2 = iterator_fn2(batch_size=1)

for i, (problem1, problem2) in enumerate(zip(iterator1, iterator2)):
    print("Comparing problem", i)
    assert problem1["target_vf"] == problem2["target_vf"]
