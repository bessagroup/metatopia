import jax
import jax.numpy as jnp
import jax.lax as lax
from jax.experimental import io_callback
import jax.tree_util as jtu

pytree = [jnp.array(0), jnp.array([[1, 2],[3, 4]])]

def tree_shape_dtype(tree):
    return jtu.tree_map(lambda x: jax.ShapeDtypeStruct(shape =x.shape, dtype=x.dtype))

def tree_dtype(tree):
    return jtu.tree_map(lambda x: x.dtype, tree) 

result_shape = jax.ShapeDtypeStruct(tree_shape(pytree), tree_dtype(pytree))
