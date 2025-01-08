from typing import Callable

import jax.random as jr
from equinox import AbstractVar


class AbstractTaskIterator:
    generator_fn: AbstractVar[Callable]
    batch_size: AbstractVar[int]
    key: AbstractVar[jr.PRNGKey]

    def init_key(self, seed: int) -> None:
        return jr.PRNGKey(seed)

    def __iter__(self) -> "AbstractTaskIterator":
        return self

    def __next__(self):
        self.key, subkey = jr.split(self.key)
        return self.generator_fn(self.batch_size, key=subkey)

def get_next(iterator):
    try:
        return next(iterator)
    except StopIteration:
        iterator.reset()
        return next(iterator)
