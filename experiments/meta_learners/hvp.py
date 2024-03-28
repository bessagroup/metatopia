def hessian_vector_product(params, batch):
    train_loss = lambda primals: outer_loss_fn(primals, batch)
    _, hvp_fn = jax.linearize(jax.grad(train_loss), params)

    # Should be defined in the outer scope!
    lambda_ = 1.0
    cg_damping = 2.0

    def _hvp_damping(tangents):
        damping = lambda h, t: (1. + regularization_strength) * t + h / (
            lambda_ + cg_damping)
        return jtu.tree_map(damping, hvp_fn(tangents), tangents)

    return _hvp_damping

def grad_outer_loss(params, train_batch, test_batch, inner_steps):

    def _grad_outer_loss(meta_params, train_sample, test_sample,
                            inner_steps):
        # Inner loop - adapt the parameters
        adapted_params = single_task_rollout(meta_params, train_sample,
                                                inner_steps)

        # Compute the gradient w.r.t the adapted parameters
        loss, grad = jax.value_and_grad(outer_loss_fn)(adapted_params,
                                                        test_sample)

        # Compute the meta-gradient using CG
        hvp_fn = hessian_vector_product(adapted_params, train_sample)

        outer_grads, _ = jax.scipy.sparse.linalg.cg(hvp_fn,
                                                    grad,
                                                    maxiter=20)

        return outer_grads, loss

    outer_grads, outer_losses = jax.vmap(_grad_outer_loss,
                                            in_axes=(None, 0, 0,
                                                    None))(params,
                                                            train_batch,
                                                            test_batch,
                                                            inner_steps)
    outer_grad = tree_mean(outer_grads, axis=0)
    outer_loss = tree_mean(outer_losses, axis=0)

    return outer_grad, outer_loss