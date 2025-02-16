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
            "dimension")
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
