from jaxtyping import PyTree, Array, Float
from typing import Union, Callable, Any


# Add a type var for metrics - PyTree of arrays
TaskMetrics = PyTree[Float[Array, "batch step"]]
TaskLosses = Float[Array, "batch step"]
MetaMetrics = PyTree[Float[Array, "batch step"]]
MetaLosses = Float[Array, "batch step"]
AxisSpec = Union[bool, Callable[[Any], bool]]
