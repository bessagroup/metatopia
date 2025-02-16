"""Hoyer's CNN model.

Copied from CRAX.

Classes
-------
AddOffset
    Add an offset to the input.
HoyerCNN
    Convolutional neural network model.

Functions
---------
global_normalization
    Global normalization function.
get_up_sampling_2d
    Get the 2D upsampling function.
update_model
    Update the model parameters with a new set of weights.
variance_scaling_init
    Variance scaling initialization.
orthogonal_init
    Orthogonal initialization.
"""

# =============================================================================
# Standard
from typing import Callable

# Third-party
import equinox as eqx
import jax
import jax.numpy as jnp

#                                                          Authorship & Credits
# =============================================================================
__author__ = "Gawel"
__credits__ = ["Igor, Surya"]
__status__ = "Stable"
# =============================================================================
#
# =============================================================================


"""Common operations for models."""


def compute_fan_in_and_fan_out(shape):
    """Computes the number of input and output units in a weight tensor.
    Args:
        shape: List of integers. The shape of the weight tensor.
    Returns:
        A tuple of integers (fan_in, fan_out).
    """
    if len(shape) < 1:
        raise ValueError(
            "Fan in and fan out can not be computed for tensor with less than 1 "
            "dimension"
        )
    if len(shape) == 1:
        fan_in = fan_out = shape[0]
    elif len(shape) == 2:
        fan_in = shape[0]
        fan_out = shape[1]
    else:
        # For conv layers with weight shape as
        # (num_filters, input_channels, kernel_size, kernel_size, ...)
        num_input_channels = shape[1]
        num_filters = shape[0]
        receptive_field_size = 1
        for s in shape[2:]:
            receptive_field_size *= s
        fan_in = num_input_channels * receptive_field_size
        fan_out = num_filters * receptive_field_size
    return fan_in, fan_out


def global_normalization(inputs, epsilon=1e-6):
    """Global normalization function.

    Recenters and normalizes the input tensor using the mean and variance
    of its values.

    Parameters
    ----------
    inputs : jnp.ndarray
        Input tensor.
    epsilon : float, optional
        Small value to prevent division by zero, by default 1e-6

    Returns
    -------
    jnp.ndarray
        Normalized tensor.
    """
    mean = jnp.mean(inputs)
    variance = jnp.var(inputs)
    net = inputs - mean
    net = net * jax.lax.rsqrt(variance + epsilon)
    return net


def get_up_sampling_2d(factor, method="bilinear"):
    """Get the 2D upsampling function.

    Increases the resolution of a 2D image by a factor using bilinear
    interpolation.

    Parameters
    ----------
    factor : int
        Upsampling factor.

    Returns
    -------
    Callable
        Upsampling function.

    Note:
    - Assumes (C, H, W) format for the input tensor.
    """

    def upsample(x):
        new_img_shape = (x.shape[0], x.shape[1] * factor, x.shape[2] * factor)
        return jax.image.resize(x, new_img_shape, method=method)

    return upsample


class AddOffset(eqx.Module):
    """Adds a trainable offset to the input.

    The trainable parameters have the same shape as the input tensor and
    is scaled and added to the input tensor.

    Attributes
    ----------
    bias : jnp.ndarray
        Offset tensor with trainable parameters.
    scale : float
        Scaling factor.
    """

    bias: jnp.ndarray
    scale: float

    def __init__(self, input_shape, scale=1):
        self.scale = scale
        self.bias = jnp.zeros(input_shape)

    def __call__(self, x):
        return x + self.scale * self.bias


def _variance_scaled_wts(
    key, shape, scale=1.0, mode="fan_in", distribution="truncated_normal"
):
    """Variance scaling initialization.

    Initializes the weights of a neural network layer using the variance
    scaling initialization method.

    Parameters
    ----------
    key : jax.random.PRNGKey
        Random key.
    shape : tuple
        Shape of the weight tensor.
    scale : float, optional
        Scaling factor, by default 1.0
    mode : str, optional
        Initialization mode, by default "fan_in".
        Can be either "fan_in", "fan_out", or "fan_avg".
    distribution : str, optional
        Initialization distribution, by default "truncated_normal"

    Returns
    -------
    jnp.ndarray
        Initialized weight tensor.

    Raises
    ------
    ValueError
        If the shape is less than 2D.
    ValueError
        If the mode is invalid.
    ValueError
        If the distribution is invalid.
    """
    assert scale > 0.0, "Scale must be positive"
    if len(shape) < 2:
        raise ValueError("Shape must be at least 2D")
    fan_in, fan_out = compute_fan_in_and_fan_out(shape)

    if mode == "fan_in":
        scale /= max(1.0, fan_in)
    elif mode == "fan_out":
        scale /= max(1.0, fan_out)
    elif mode == "fan_avg":
        scale /= max(1.0, (fan_in + fan_out) / 2.0)
    else:
        raise ValueError("Invalid mode: {}".format(mode))

    if distribution == "truncated_normal":
        stddev = jnp.sqrt(scale) / 0.87962566103423978
        return jax.random.truncated_normal(key, -2, 2, shape) * stddev
    elif distribution == "normal":
        stddev = jnp.sqrt(scale)
        return jax.random.normal(key, shape) * stddev
    elif distribution == "uniform":
        limit = jnp.sqrt(3.0 * scale)
        return jax.random.uniform(key, shape, minval=-limit, maxval=limit)
    else:
        raise ValueError("Invalid distribution: {}".format(distribution))


def _orthogonal_weight_init(key, shape, gain=1.0):
    """Orthogonal initialization.

    Initializes the weights of a neural network layer using the orthogonal
    initialization method.

    Parameters
    ----------
    key : jax.random.PRNGKey
        Random key.
    shape : tuple
        Shape of the weight tensor.
    gain : float, optional
        Scaling factor, by default 1.0

    Returns
    -------
    jnp.ndarray
        Initialized weight tensor.
    """
    flat_shape = (shape[0], jnp.prod(jnp.array(shape[1:])))
    a = jax.random.normal(key, flat_shape)
    q, r = jnp.linalg.qr(a)
    d = jnp.diag(r)
    q *= jnp.sign(d)
    q = q.reshape(shape)
    return gain * q


def get_orthogonally_initialized_linear_layer(
    linear: eqx.nn.Linear, key, gain_scale=1.0
):
    """Get an orthogonally initialized linear layer.

    Parameters
    ----------
    linear : eqx.nn.Linear
        Linear layer.
    key : jax.random.PRNGKey
        Random key.

    Returns
    -------
    eqx.nn.Linear
        Orthogonally initialized linear layer.
    """
    gain = 1.0 * gain_scale
    current_weights = linear.weight
    new_weight = _orthogonal_weight_init(key, current_weights.shape, gain)
    assert new_weight.shape == current_weights.shape
    return eqx.tree_at(lambda x: x.weight, linear, new_weight)


def get_variance_scaled_conv2d(conv: eqx.nn.Conv2d, key):
    """Get a variance-scaled convolutional layer.

    Parameters
    ----------
    conv : eqx.nn.Conv2d
        Convolutional layer.
    key : jax.random.PRNGKey
        Random key.

    Returns
    -------
    eqx.nn.Conv2d
        Variance-scaled convolutional layer.
    """
    current_weights = conv.weight
    new_weight = _variance_scaled_wts(key, current_weights.shape, scale=1.0)
    assert new_weight.shape == current_weights.shape
    return eqx.tree_at(lambda x: x.weight, conv, new_weight)


class HoyerCNN(eqx.Module):
    """Convolutional neural network model.

    This is a decoder-like model that takes a latent vector as input and
    produces an image-like output, as used by Hoyer et al. (2019).
    https:\\arxiv.org/abs/1909.04240

    Attributes
    ----------
    layers : list
        List of neural network layers.
    z : jnp.ndarray
        Latent vector.
    fc1 : eqx.nn.Linear
        Fully connected layer.
    dense_shape : tuple
        Shape of the dense layer.
    design_shape : tuple
        Shape of the expected output.
    """

    layers: list
    z: jnp.ndarray
    fc1: eqx.nn.Linear
    dense_shape: tuple
    design_shape: tuple
    name: str

    def __init__(
        self,
        key,
        design_shape,
        latent_size=128,
        dense_channels=32,
        resizes=(1, 2, 2, 2, 1),
        conv_filters=(128, 64, 32, 16, 1),
        cf=16,
        offset_scale=10.0,
        kernel_size=5,
        latent_scale=1.0,
        activation=jax.nn.tanh,
        normalization=global_normalization,
        output_sigmoid=False,
        name="CNN",
        upsampling_method="bilinear",
    ):
        """Constructs the neural network graph.

        Parameters
        ----------
        key : jax.random.PRNGKey
            Random key.
        design_shape : tuple, optional
            Shape of the expected output.
            This is needed to determine the sizes of
            many of the layers in the network.
            Should be (Ny, Nx).
        latent_size : int, optional
            Size of the latent vector (starting), by default 128
        dense_channels : int, optional
            Number of channels in the dense layer, by default 32
        resizes : tuple, optional
            Resize factors for hidden layer, by default (1, 2, 2, 2, 1)
        conv_filters : tuple, optional
            Number of filters for each convolutional layer,
            by default (128, 64, 32, 16, 1)
            Same size as resizes.
        cf : int, optional
            Convolutional filter scaling factor, by default 16.
            Scales the number of filters in each layer.
            ie. conv_filters = (8 * cf, 4 * cf, 2 * cf, cf, 1)
        offset_scale : int, optional
            Scaling factor for the offset, by default 10
        kernel_size : int, optional
            Kernel size for the convolutional layers, by default 5x5
        latent_scale : float, optional
            Scaling factor for the latent vector, by default 1.0
        dense_init_scale : float, optional
            Scaling factor for the dense layer initialization, by default 1.0
        activation : Callable, optional
            Activation function, by default jax.nn.tanh
        normalization : Callable, optional
            Normalization function, by default global_normalization
        output_sigmoid : bool, optional
            Whether to apply a sigmoid activation to the output,
            by default False
        """
        self.name = name
        # convert to tuples, to ensure consistency when the model is initd
        # using hydra configs
        if not isinstance(design_shape, tuple):
            design_shape = tuple(design_shape)
        if not isinstance(resizes, tuple):
            resizes = tuple(resizes)
        if not isinstance(conv_filters, tuple):
            conv_filters = tuple(conv_filters)

        if type(activation) is str:
            if activation == "leaky_relu":
                activation = jax.nn.leaky_relu
            elif activation == "relu":
                activation = jax.nn.relu
            elif activation == "tanh":
                activation = jax.nn.tanh

        if conv_filters is None and cf is not None:
            conv_filters = (int(8 * cf), int(4 * cf), int(2 * cf), int(cf), 1)
        assert len(conv_filters) == len(
            resizes
        ), "Length of conv_filters and resizes must be the same"
        kernel_size = (kernel_size, kernel_size)
        keys = jax.random.split(key, num=len(conv_filters) + 2)
        self.design_shape = design_shape
        total_resizes = jnp.prod(jnp.array(resizes))
        # Check that the design shape is divisible by the total resizes
        assert (
            design_shape[0] % total_resizes == 0
            and design_shape[1] % total_resizes == 0
        ), "Design shape must be divisible by the total resizes"
        h, w = (
            int(design_shape[0] // total_resizes),
            int(design_shape[1] // total_resizes),
        )
        self.dense_shape = (h, w, dense_channels)
        latent_key, dense_key, *conv_keys = keys
        # latent trainable parameters
        self.z = jax.random.normal(latent_key, (latent_size,)) * latent_scale
        del latent_key
        filters = dense_channels * h * w
        # Fully connected layer
        self.fc1 = get_orthogonally_initialized_linear_layer(
            eqx.nn.Linear(latent_size, filters, key=dense_key),
            dense_key,
            gain_scale=jnp.sqrt(max(filters / latent_size, 1)),
        )
        del dense_key
        # Other layers
        layers = []
        in_channels = dense_channels
        current_h = h
        current_w = w
        for resize, filters, conv_key in zip(resizes, conv_filters, conv_keys):
            # Activation function
            layers.append(activation)
            upsample_fn = get_up_sampling_2d(resize, method=upsampling_method)
            current_h = current_h * resize
            current_w = current_w * resize
            # Upsampling layer
            layers.append(upsample_fn)
            if normalization is not None:
                layers.append(normalization)
            conv = eqx.nn.Conv2d(
                in_channels, filters, kernel_size, key=conv_key, padding="SAME"
            )
            # Convolutional layer
            layers.append(get_variance_scaled_conv2d(conv, conv_key))
            # Trainable offsets
            if offset_scale is not None:
                layers.append(
                    AddOffset((filters, current_h, current_w), scale=offset_scale)
                )
            in_channels = filters

        if output_sigmoid:
            layers.append(jax.nn.sigmoid)
        self.layers = layers

    def __call__(self, x=None):
        net = self.z
        net = self.fc1(net)
        net = net.reshape(self.dense_shape)  # (h, w, C)
        net = net.transpose((2, 0, 1))
        for layer in self.layers:
            net = layer(net)
        # Squeeze the first dimension to get output in design_shape
        # Adjust the output to be consistent with SIREN/MLP output
        # Treats the first output elemnt as the top-left corner of the design
        # and progresses row-wise till the bottom-right corner
        output = net[0, :, :]
        return output.ravel().reshape(-1, 1)


if __name__ == "__main__":
    key = jax.random.PRNGKey(0)
    Ny, Nx = 32, 64
    design_shape = (Ny, Nx)
    model = HoyerCNN(key, design_shape=design_shape)
    x = jax.random.normal(key, (1,))
    y = model(x)
    print(y.shape)
    print(y)
