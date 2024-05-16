import jax.lax as lax
import jax

# Write a simple scan_fn as an example

init_state = {'counter': 0}

def scan_fn(carry, _):
    state = carry
    new_state = {'counter': state['counter'] + 1}
    return new_state, None

final_state, _ = lax.scan(scan_fn, init_state, None, length=0)
print(final_state)

