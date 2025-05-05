# --- built in ---
import math
from typing import Tuple, List

# --- 3rd party ---
import jax
import jax.numpy as jnp
import jax.random as jr
import equinox as eqx
import numpy as np
import matplotlib.pyplot as plt
import time
from jax.lax import stop_gradient


jax.config.update("jax_enable_x64", True)

"""
Multi-resolution hash grid encoding for neural networks based on https://github.com/Ending2015a/hash-grid-encoding
"""

# Constants
PRIMES = jnp.array(
    [1, 2654435761, 805459861, 3674653429, 2097192037, 1434869437, 2165219737],
    dtype=jnp.uint32,
)


def fast_hash(ind: jnp.ndarray, primes: jnp.ndarray, hashmap_size: int) -> jnp.ndarray:
    """Hashing function from:
    https://github.com/NVlabs/tiny-cuda-nn/blob/master/include/tiny-cuda-nn/encodings/grid.h#L76-L92
    """
    d = ind.shape[-1]
    ind = (ind * primes[:d]).astype(jnp.uint32)
    folded = jax.lax.fori_loop(1, d, lambda i, x: x ^ ind[..., i], ind[..., 0])

    return folded % hashmap_size


class _HashGrid(eqx.Module):
    dim: int
    n_features: int
    hashmap_size: int
    resolution: float
    embedding: jax.Array
    # Static fields - I do not know a way arround this.
    bin_mask: jax.Array = eqx.field(static=True)

    def __init__(
        self,
        dim: int,
        n_features: int,
        hashmap_size: int,
        resolution: float,
        *,
        key: jr.PRNGKey = None,
    ):
        self.dim = dim
        self.n_features = n_features
        self.hashmap_size = hashmap_size
        self.resolution = resolution

        # You can add more primes for supporting more dimensions
        assert self.dim <= len(
            PRIMES
        ), f"HashGrid only supports < {len(PRIMES)}-D inputs"

        # Is this necessary?
        embedding_key, _ = jr.split(key)

        # Create a look-up table
        self.embedding = jr.uniform(
            embedding_key,
            shape=(hashmap_size, n_features),
            minval=-1e-4,
            maxval=1e-4,
        )

        # Create interpolation binary mask
        n_neigs = 1 << self.dim  # number of vertices
        neigs = np.arange(n_neigs, dtype=np.int64).reshape(
            (-1, 1)
        )  # column vector with vertex indices
        dims = np.arange(self.dim, dtype=np.int64).reshape(
            (1, -1)
        )  # row vector representing dimensions
        self.bin_mask = jnp.array(neigs & (1 << dims) == 0, dtype=bool)  # (neig, dim)

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        bdims = len(x.shape[:-1])

        input_dtype = x.dtype
        x = x * self.resolution

        # Get integer and fractional parts
        xi = x.astype(jnp.int64)  # Equivalent to long() in torch
        xf = x - stop_gradient(xi.astype(input_dtype))

        # Expand dims for broadcasting
        xi = jnp.expand_dims(xi, axis=-2)  # (b, ..., 1, dim)
        xf = jnp.expand_dims(xf, axis=-2)  # (b, ..., 1, dim)

        # Reshape bin_mask to match input batch shape
        bin_mask_shape = (1,) * bdims + self.bin_mask.shape
        bin_mask = jnp.reshape(self.bin_mask, bin_mask_shape)  # (1..., neig, dim)

        # Get neighbors' indices and weights on each dim
        inds = jnp.where(bin_mask, xi, xi + 1)  # (b..., neig, dim)
        ws = jnp.where(bin_mask, 1 - xf, xf)  # (b...., neig, dim)

        # Aggregate neighbors' interp weights
        w = jnp.prod(ws, axis=-1, keepdims=True)  # (b..., neig, 1)

        # Hash neighbors' id and look up table
        hash_ids = stop_gradient(
            fast_hash(inds, PRIMES, self.hashmap_size)
        )  # (b..., neig)

        # This is quicker than native indexing!
        neig_data = jnp.take(self.embedding, hash_ids, axis=0)  # (b..., neig, feat)

        # Sum weighted features
        return jnp.sum(neig_data * w, axis=-2)  # (b..., feat)


class MultiResHashGrid(eqx.Module):
    dim: int
    n_levels: int
    n_features_per_level: int
    log2_hashmap_size: int  # logarithm (base 2) of the hashmap size, T
    coarsest_resolution: int  # N_min
    finest_resolution: int  # N_max
    levels: List[_HashGrid]
    in_features: int
    out_features: int

    def __init__(
        self,
        dim: int,
        n_levels: int = 16,
        n_features_per_level: int = 2,
        log2_hashmap_size: int = 15,
        coarsest_resolution: int = 16,
        finest_resolution: int = 512,
        *,
        key=jr.key(0),
    ):
        """NVidia's hash grid encoding
        https://nvlabs.github.io/instant-ngp/

        The output dimensions is `n_levels` * `n_features_per_level`,
        or your can simply access `model.out_features` to get the output dimensions

        Args:
          dim (int): input dimensions, supports at most 7D data.
          n_levels (int, optional): number of grid levels. Defaults to 16.
          n_features_per_level (int, optional): number of features per grid level.
            Defaults to 2.
          log2_hashmap_size (int, optional): maximum size of the hashmap of each
            level in log2 scale. According to the paper, this value can be set to
            14 ~ 24 depending on your problem size. Defaults to 15.
          coarsest_resolution (int, optional): coarsest grid resolution. Defaults to 16.
          finest_resolution (int, optional): finest grid resolution. According to
            the paper, this value can be set to 512 ~ 524288. Defaults to 512.
          key: JAX PRNG key
        """
        self.dim = dim
        self.n_levels = n_levels
        self.n_features_per_level = n_features_per_level
        self.log2_hashmap_size = log2_hashmap_size
        self.coarsest_resolution = coarsest_resolution
        self.finest_resolution = finest_resolution

        # b is the growth factor between levels
        b = math.exp(
            (math.log(finest_resolution) - math.log(coarsest_resolution))
            / (n_levels - 1)
        )

        # Keys for each level
        keys = jr.split(key, n_levels)

        # Create levels
        levels = []
        for level_idx in range(n_levels):
            resolution = math.floor(coarsest_resolution * (b**level_idx))  # N_l
            hashmap_size = min(resolution**dim, 2**log2_hashmap_size)
            levels.append(
                _HashGrid(
                    dim=dim,
                    n_features=n_features_per_level,
                    hashmap_size=hashmap_size,
                    resolution=resolution,
                    key=keys[level_idx],
                )
            )
        self.levels = levels
        self.in_features = dim
        self.out_features = n_levels * n_features_per_level

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        # Apply each level and concatenate results
        outputs = [level(x) for level in self.levels]
        return jnp.concatenate(outputs, axis=-1)


class InstantNGP(eqx.Module):
    """Neural representation of an image using MultiResHashGrid encoding.


    in_features: input size
    n_levels: number of levels in the hash grid
    n_features_per_level: number of features per level
    """

    encoder: MultiResHashGrid
    mlp: eqx.nn.MLP

    def __init__(
        self,
        in_features: int = 2,
        out_features: int = 1,
        log2_hashmap_size: int = 14,
        finest_resolution: int = 512,
        coarsest_resolution: int = 16,
        n_levels: int = 16,
        n_features_per_level: int = 2,
        mlp_width_size: int = 64,
        mlp_depth: int = 2,
        *,
        key=None,
    ):
        if key is None:
            key = jr.key(0)

        encoder_key, mlp_key = jr.split(key)

        self.encoder = MultiResHashGrid(
            dim=in_features,
            n_levels=n_levels,
            n_features_per_level=n_features_per_level,
            log2_hashmap_size=log2_hashmap_size,
            finest_resolution=finest_resolution,
            coarsest_resolution=coarsest_resolution,
            key=encoder_key,
        )

        self.mlp = eqx.nn.MLP(
            in_size=self.encoder.out_features,
            out_size=out_features,
            width_size=mlp_width_size,
            depth=mlp_depth,
            key=mlp_key,
        )

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        # x: coordinates in [0, 1]^2
        encoded = self.encoder(x)
        return self.mlp(encoded)


###############################################################################
# Test functions
###############################################################################


def test_hashgrid():
    """Test the _HashGrid implementation for correctness."""
    # Test parameters
    dim = 2
    n_features = 3
    hashmap_size = 1024
    resolution = 16
    key = jr.key(42)

    # Initialize the _HashGrid
    grid = _HashGrid(
        dim=dim,
        n_features=n_features,
        hashmap_size=hashmap_size,
        resolution=resolution,
        key=key,
    )

    print("=== HashGrid Configuration ===")
    print(f"Dimension: {grid.dim}")
    print(f"Features per point: {grid.n_features}")
    print(f"Hashmap size: {grid.hashmap_size}")
    print(f"Resolution: {grid.resolution}")
    print(f"Binary mask shape: {grid.bin_mask.shape}")

    # Test 1: Check initialization
    print("\n=== Test 1: Check Embedding Initialization ===")
    embedding_stats = {
        "mean": float(jnp.mean(grid.embedding)),
        "std": float(jnp.std(grid.embedding)),
        "min": float(jnp.min(grid.embedding)),
        "max": float(jnp.max(grid.embedding)),
    }
    print(f"Embedding stats: {embedding_stats}")
    assert abs(embedding_stats["mean"]) < 1e-3, "Mean should be close to zero"
    assert embedding_stats["std"] < 1e-3, "Standard deviation should be small"

    # Test 2: Test with single point
    print("\n=== Test 2: Test with Single Point ===")
    single_point = jnp.array([0.5, 0.5])  # Point in the middle
    features = grid(single_point)
    print(f"Input point: {single_point}")
    print(f"Output features shape: {features.shape}")
    print(f"Output features: {features}")
    assert features.shape == (n_features,), "Output shape mismatch"

    # Test 3: Test with batch of points
    print("\n=== Test 3: Test with Batch of Points ===")
    batch_size = 10
    batch_key = jr.fold_in(key, 1)
    batch_points = jr.uniform(batch_key, shape=(batch_size, dim))
    batch_features = jax.vmap(grid)(batch_points)
    print(f"Batch points shape: {batch_points.shape}")
    print(f"Batch features shape: {batch_features.shape}")
    assert batch_features.shape == (
        batch_size,
        n_features,
    ), "Batch output shape mismatch"

    # Test 4: Check interpolation behavior
    print("\n=== Test 4: Check Interpolation Behavior ===")
    # Create a grid of points
    grid_size = 5
    x = jnp.linspace(0.1, 0.9, grid_size)
    y = jnp.linspace(0.1, 0.9, grid_size)
    xx, yy = jnp.meshgrid(x, y)
    grid_points = jnp.stack([xx.flatten(), yy.flatten()], axis=-1)

    # Get features for each point
    grid_features = jax.vmap(grid)(grid_points)

    # Reshape to grid for visualization
    grid_features_reshaped = grid_features.reshape(grid_size, grid_size, n_features)

    # Visualize the first feature across the grid
    plt.figure(figsize=(8, 6))
    plt.imshow(grid_features_reshaped[:, :, 0], cmap="viridis", interpolation="nearest")
    plt.colorbar(label="Feature Value")
    plt.title("First Feature Value Across Grid")
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.savefig("hashgrid_interpolation.png")

    # Test 5: Verify smoothness by sampling closely spaced points
    print("\n=== Test 5: Verify Interpolation Smoothness ===")
    # Generate a line of closely spaced points
    n_points = 100
    line_points = jnp.zeros((n_points, dim))
    line_points = line_points.at[:, 0].set(jnp.linspace(0, 1, n_points))
    line_points = line_points.at[:, 1].set(0.5)  # Fixed y

    # Get features along the line
    line_features = jax.vmap(grid)(line_points)

    # Plot the feature values along the line
    plt.figure(figsize=(10, 6))
    for i in range(n_features):
        plt.plot(line_points[:, 0], line_features[:, i], label=f"Feature {i+1}")

    plt.title("Feature Values Along X-axis (Y=0.5)")
    plt.xlabel("X Position")
    plt.ylabel("Feature Value")
    plt.legend()
    plt.grid(True)
    plt.savefig("hashgrid_smoothness.png")

    # Test 6: Check for consistent behavior across boundaries
    print("\n=== Test 6: Check Behavior Across Cell Boundaries ===")
    # Points near a cell boundary
    boundary_points = jnp.array(
        [
            [0.499, 0.5],  # Just before boundary
            [0.501, 0.5],  # Just after boundary
        ]
    )

    boundary_features = jax.vmap(grid)(boundary_points)
    feature_diff = jnp.abs(boundary_features[1] - boundary_features[0])
    print(f"Points near boundary: {boundary_points}")
    print(f"Feature difference across boundary: {feature_diff}")
    print(f"Max difference: {jnp.max(feature_diff)}")

    # The difference should be relatively small due to interpolation
    assert (
        jnp.max(feature_diff) < 0.1
    ), "Features change too abruptly across cell boundaries"

    print("\n=== All HashGrid Tests Passed ===")

    return {
        "interpolation_plot": "hashgrid_interpolation.png",
        "smoothness_plot": "hashgrid_smoothness.png",
        "features_example": features,
        "boundary_difference": feature_diff,
    }


def test_multires_hashgrid_simple():
    """A simple test for the MultiResHashGrid implementation."""
    # Test parameters with smaller values for simplicity
    dim = 2
    n_levels = 4  # Small number of levels for a quick test
    n_features_per_level = 2
    log2_hashmap_size = 10
    coarsest_resolution = 16
    finest_resolution = 128
    key = jr.key(42)

    # Initialize the MultiResHashGrid
    print("Creating MultiResHashGrid...")
    multires_grid = MultiResHashGrid(
        dim=dim,
        n_levels=n_levels,
        n_features_per_level=n_features_per_level,
        log2_hashmap_size=log2_hashmap_size,
        coarsest_resolution=coarsest_resolution,
        finest_resolution=finest_resolution,
        key=key,
    )

    # Test 1: Check configuration
    print("\n=== Test 1: Basic Configuration ===")
    print(f"Dimension: {multires_grid.dim}")
    print(f"Number of levels: {multires_grid.n_levels}")
    print(f"Features per level: {multires_grid.n_features_per_level}")
    print(f"Total output dimension: {multires_grid.out_features}")

    # Verify output dimension
    expected_out_features = n_levels * n_features_per_level
    assert multires_grid.out_features == expected_out_features, "Output dimension mismatch"

    # Print resolution of each level
    b = math.exp(
        (math.log(finest_resolution) - math.log(coarsest_resolution)) / (n_levels - 1)
    )
    for i, level in enumerate(multires_grid.levels):
        expected_res = math.floor(coarsest_resolution * (b**i))
        print(f"Level {i}: Resolution = {level.resolution} (Expected: {expected_res})")
        assert level.resolution == expected_res, f"Resolution mismatch at level {i}"

    # Test 2: Evaluate at a single point
    print("\n=== Test 2: Single Point Evaluation ===")
    single_point = jnp.array([0.5, 0.5])
    features = multires_grid(single_point)
    print(f"Single point input: {single_point}")
    print(f"Output features shape: {features.shape}")
    print(f"Output features: {features}")

    # Check shape
    assert features.shape == (expected_out_features,), "Output shape mismatch"

    # Test 3: Batch evaluation
    print("\n=== Test 3: Batch Evaluation ===")
    batch_size = 5
    batch_key = jr.fold_in(key, 1)
    batch_points = jr.uniform(batch_key, shape=(batch_size, dim))

    print(f"Batch input shape: {batch_points.shape}")
    print(f"Batch input:\n{batch_points}")

    batch_features = jax.vmap(multires_grid)(batch_points)

    print(f"Batch output shape: {batch_features.shape}")
    print(f"First sample output: {batch_features[0]}")

    # Check shape
    assert batch_features.shape == (
        batch_size,
        expected_out_features,
    ), "Batch output shape mismatch"

    # Test 4: Different inputs produce different outputs
    print("\n=== Test 4: Input Sensitivity ===")
    point1 = jnp.array([0.1, 0.1])
    point2 = jnp.array([0.2, 0.1])

    features1 = multires_grid(point1)
    features2 = multires_grid(point2)

    # Check if features are different (they should be for different inputs)
    feature_diff = jnp.abs(features1 - features2)
    max_diff = jnp.max(feature_diff)
    mean_diff = jnp.mean(feature_diff)

    print(f"Point 1: {point1}")
    print(f"Point 2: {point2}")
    print(f"Maximum feature difference: {max_diff}")
    print(f"Mean feature difference: {mean_diff}")

    # The features should be different but not dramatically so
    assert max_diff > 0, "Different inputs produce identical outputs"

    # Test 5: Differentiability
    print("\n=== Test 5: Differentiability ===")

    # Define a simple function that sums all features
    def feature_sum(x):
        features = multires_grid(x)
        return jnp.sum(features)

    # Get gradient function
    grad_fn = jax.grad(feature_sum)

    # Compute gradient at a point
    test_point = jnp.array([0.3, 0.7])
    gradient = grad_fn(test_point)

    print(f"Test point: {test_point}")
    print(f"Gradient: {gradient}")

    # Check gradient shape
    assert gradient.shape == test_point.shape, "Gradient shape mismatch"

    print("\n=== All Basic Tests Passed ===")

    return {
        "configuration": {
            "dim": dim,
            "n_levels": n_levels,
            "out_features": multires_grid.out_features,
        },
        "single_point_features": features,
        "gradient_at_test_point": gradient,
    }


def test_jit_compatibility():
    print("\n=== Testing JIT Compatibility ===")

    # Create a small MultiResHashGrid
    dim = 2
    n_levels = 3
    n_features_per_level = 2
    key = jr.key(42)

    grid = MultiResHashGrid(
        dim=dim, n_levels=n_levels, n_features_per_level=n_features_per_level, key=key
    )

    # Create a jitted version of the forward function
    @jax.jit
    def jitted_forward(model, x):
        return model(x)

    # Test points
    single_point = jnp.array([0.5, 0.5])

    # Compile and run
    print("Compiling jitted function (first call)...")
    start_time = time.time()
    jitted_result = jitted_forward(grid, single_point)
    compile_time = time.time() - start_time
    print(f"First call (compilation) took {compile_time:.4f} seconds")

    # Run again to measure execution time
    print("Running jitted function (second call)...")
    start_time = time.time()
    jitted_result2 = jitted_forward(grid, single_point)
    execution_time = time.time() - start_time
    print(f"Second call (execution) took {execution_time:.4f} seconds")

    # Compare with non-jitted version
    print("Running non-jitted function...")
    start_time = time.time()
    normal_result = grid(single_point)
    normal_time = time.time() - start_time
    print(f"Non-jitted call took {normal_time:.4f} seconds")

    # Verify results match
    assert jnp.allclose(
        jitted_result, normal_result
    ), "Jitted and non-jitted results differ!"
    print("Results match between jitted and non-jitted versions")

    # Check speedup
    print(f"JIT speedup: {normal_time / execution_time:.2f}x")

    return {
        "compile_time": compile_time,
        "execution_time": execution_time,
        "normal_time": normal_time,
        "speedup": normal_time / execution_time,
    }


if __name__ == "__main__":
    test_results = test_hashgrid()
    print(f"Test results: {test_results}")

    test_results = test_multires_hashgrid_simple()
    print(f"Test results: {test_results}")

    jit_results = test_jit_compatibility()
    print(f"JIT test results: {jit_results}")
