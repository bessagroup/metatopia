import equinox as eqx
import jax.numpy as jnp
import jax
import optimistix as optx
import optax
import equinox.internal as eqxi
from metatopia.learners import AbstractMetaLearner
from typing import Any, Callable, Tuple, Union, NamedTuple
from jaxtyping import Array, Float, PyTree


class BLOTO_TEST(AbstractMetaLearner):
    """Bilevel optimization for tuning inner learning rate.
    """
    base_model: eqx.Module
    task_opt: optax.GradientTransformation
    meta_opt: optax.GradientTransformation
    task_loss_fn: Callable
    meta_loss_fn: Callable
    task_filter: PyTree
    meta_filter: PyTree
    name: str = "tuneTO_test"

    def __init__(
        self,
        base_model: eqx.Module,
        task_opt: optax.GradientTransformation,
        meta_opt: optax.GradientTransformation,
        task_loss_fn: Callable,
        meta_loss_fn: Callable,
        task_filter: PyTree = eqx.is_array,
        meta_filter: PyTree = eqx.is_array,
    ):
        self.base_model = base_model
        self.task_opt = eqxi.closure_to_pytree(task_opt)
        self.meta_opt = eqxi.closure_to_pytree(meta_opt)
        self.task_loss_fn = task_loss_fn
        self.meta_loss_fn = meta_loss_fn
        self.task_filter = task_filter
        self.meta_filter = meta_filter

    def configure_task_with_meta_params(self, meta_params, meta_static):
        """Transfer knowledge from outer to inner loop
        """
        model = eqx.combine(meta_params, meta_static)  # Current model
        task_params, task_static = eqx.partition(model, self.task_filter)
        # a. Scale task_params with hyper-params
        task_params = jax.tree.map(lambda x: x*meta_params.hyper_model['init_scale'],
                                   task_params)
        # # b. Task opt learning rate
        task_opt_state = self.task_opt.init(task_params)
        # task_opt_state.hyperparams['learning_rate'] = meta_params.hyper_model['inner_lr']
        # # c. Dynamic params of the task
        # # dynamic_params = {'penalty': meta_params.hyper_model['simp_penalty'],
        # #                   #   'delta_penalty': meta_params.hyper_model['init_simp_increment']
        # #                   }
        dynamic_params = {}
        return task_params, task_static, task_opt_state, dynamic_params

    def task_callback(self, task_opt_state, dynamic_params):
        return task_opt_state, dynamic_params

    def update(self,
               meta_params: PyTree,
               meta_static: PyTree,
               train_batch: Any,
               validation_batch: Any,
               task_steps: int,
               *,
               use_ift: bool = False,
               vec_invHess_fn: Callable = None,
               **other_ad_kwargs: dict):
        # get the meta_gradient
        (meta_loss, aux), meta_grad = self.meta_grad(
            meta_params,
            meta_static,
            train_batch,
            validation_batch,
            task_steps,
            use_ift=use_ift,
            vec_invHess_fn=vec_invHess_fn,
            **other_ad_kwargs)
        updates = 1.0 * meta_grad
        meta_params = eqx.apply_updates(meta_params, updates)
        metrics = aux.meta_metrics
        return meta_params, meta_static, meta_loss, metrics


# create samples by adding a batch dimension to each key in problem_sample
sample = {
    'target_vf': 0.3,
    'id': 0}
samples = jax.tree.map(
    lambda x: jnp.expand_dims(x, axis=0), sample)

# Create a simple MLP model
model = eqx.nn.MLP(
    in_size=2,
    width_size=5,
    depth=1,
    out_size=1,
    activation=jnp.tanh,
    key=jax.random.PRNGKey(0),)

meta_params = {
    'init_scale': 0.1,
    'learning_rate': 1e-2}


class Container(eqx.Module):
    def __init__(self, model, meta_params):
        self.model = model
        self.hyper_model = meta_params

    def __call__(self, x):
        return self.model(x)

# Create a meta-learner
meta_learner = BLOTO_TEST(
    base_model=Container(model, meta_params),
    task_opt=optax.inject_hyperparams(
        optax.adam)(
        learning_rate=meta_params['learning_rate']),
    meta_opt=optax.adam(
        learning_rate=1e-3),
    task_loss_fn=lambda x, y: jnp.sum(jnp.square(x-y)),
    meta_loss_fn=lambda x, y: jnp.sum(jnp.square(x-y)),
    task_filter=eqx.is_array,
    meta_filter=eqx.is_array,
)