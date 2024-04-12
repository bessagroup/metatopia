
# Load the trained models
mtp.logger.info("Loading trained models.")

load_dir = "/home/igork/projects/metatopia/outputs/2024-04-11/first_reptile_run"
meta_model = eqx.tree_deserialise_leaves(f"{load_dir}/meta_model.eqx",
                                            model)
standard_model = eqx.tree_deserialise_leaves(
    f"{load_dir}/standard_model.eqx", model)

meta_params, static = eqx.partition(meta_model, eqx.is_inexact_array)
init_params, static = eqx.partition(standard_model,
                                    eqx.is_inexact_array)


