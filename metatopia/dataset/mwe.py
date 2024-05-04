import jax
import jax.random as jr


def alternate_keys(main_key, n_tasks):

    # Random integer to alternate between keys
    random_idx = jr.randint(master_key, (), 0, n_tasks)

    fixed_key = jr.PRNGKey(0)
    fixed_keys = jr.split(fixed_key, n_tasks)
    random_key = fixed_keys[random_idx]

    print(random_key)


# Example usage
master_key = jr.PRNGKey(0)
n_tasks = 10

for i in range(10):
    alternate_keys(master_key, n_tasks)
    master_key, _ = jr.split(master_key, 2)
