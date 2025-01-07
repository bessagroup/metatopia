from jaxtyping import PyTree, Array, Float
from typing import Union, Callable, Any


# Add a type var for metrics - PyTree of arrays
InnerMetrics = PyTree[Float[Array, "batch step"]]
InnerLosses = Float[Array, "batch step"]
OuterMetrics = PyTree[Float[Array, "batch step"]]
OuterLosses = Float[Array, "batch step"]
AxisSpec = Union[bool, Callable[[Any], bool]]
