from .siren import get_siren_model, get_siren_residual_model


def get_model_by_name(name):
    if name == "siren":
        return get_siren_model
    elif name == "residual_siren":
        return get_siren_residual_model
    else:
        raise ValueError(f"Invalid model name: {name}")
