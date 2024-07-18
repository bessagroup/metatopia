import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import jax.scipy as jsp
import optax
import metatopia as mtp
from sklearn.decomposition import IncrementalPCA
from utils import get_iterator_fn


train_path = "data/full/train"
train_seed = 0


train_iterator_fn = get_iterator_fn(train_path, train_seed)
batch_size = 100


train_iterator = train_iterator_fn(batch_size=batch_size)


batch = next(train_iterator)
strain_energy = batch["strain_energy"]

key = jr.PRNGKey(0)
network = mtp.models.get_siren_residual_model(
    in_features=2,
    hidden_features=10,
    num_resnet_blocks=2,
    num_layers_per_block=2,
    out_features=1,
    outermost_linear=True,
    omega_0=30.0,
    key=key,
)

domain_shape = 64, 64
coords = mtp.utils.get_grid_coords(domain_shape)

params, static = eqx.partition(network, eqx.is_array)

learning_rate = 1e-5
opt = optax.adam(learning_rate)
opt_state = opt.init(params)

# # Training loop
num_epochs = 10_000


# Define a simple loss function
@eqx.filter_jit
def compute_loss(params, static, sample):
    model = eqx.combine(params, static)
    y_pred = eqx.filter_vmap(model)(coords)
    y_pred = y_pred.reshape(domain_shape)
    y = sample
    loss = jnp.mean((y - y_pred) ** 2)
    return loss


def train_step(params, static, y, opt_state):
    loss, grads = eqx.filter_value_and_grad(compute_loss)(params, static, y)

    updates, opt_state = opt.update(grads, opt_state)
    params = eqx.apply_updates(params, updates)
    return params, opt_state, loss


num_iterations = 1_000
losses = []

y = batch["strain_energy"][0]

for iteration in range(num_iterations):
    params, opt_state, loss = train_step(params, static, y, opt_state)
    if iteration % 100 == 0:
        print(
            f"Iteration {iteration}, Loss {loss}",
        )
    losses.append(loss)

final_model = eqx.combine(params, static)

# Final outputs
final_output = eqx.filter_vmap(final_model)(coords)
final_output = final_output.reshape(domain_shape)

# Plot the final hyperparameter embedding
import matplotlib.pyplot as plt

# Plot the target and final output side by side
fig, axs = plt.subplots(1, 2, figsize=(10, 5))
axs[0].imshow(y, cmap="viridis", vmin=-1, vmax=1)
axs[0].set_title("Target")
axs[1].imshow(final_output, cmap="viridis", vmin=-1, vmax=1)
axs[1].set_title("Final Output")
plt.show()

# Plot losses
plt.plot(losses)
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training Loss")
plt.show()

###############################################################################
# strain_energy = strain_energy.reshape(batch_size, -1)


# n_components = 10  # Choose the number of principal components you want
# ipca = IncrementalPCA(n_components=n_components, batch_size=batch_size)


# for iteration, batch in enumerate(train_iterator):
#     print("Iteration", iteration)
#     strain_energy = batch["strain_energy"].reshape(batch_size, -1)
#     ipca.partial_fit(strain_energy)
