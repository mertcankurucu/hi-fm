"""Independent EMA model state and startup guards.

Flax 0.12 nnx.merge defaults to copy=False. split/merge alone is NOT a clone:
it shares mutable Variables and collapses raw/EMA into the same parameters.
"""
import jax
import flax.nnx as nnx


def assert_independent_parameters(raw, averaged):
    """Fail before training if parameters are absent or Variable objects alias."""
    states = [nnx.state(model, nnx.Param) for model in (raw, averaged)]
    arrays = [jax.tree_util.tree_leaves(state) for state in states]
    if not arrays[0] or not arrays[1]:
        raise ValueError("Raw/EMA parameter trees must both be nonempty")
    if (jax.tree_util.tree_structure(states[0]) != jax.tree_util.tree_structure(states[1])
            or any(a.shape != b.shape for a, b in zip(*arrays))):
        raise ValueError("Raw/EMA parameter structures differ")
    variable_ids = []
    for state in states:
        leaves = jax.tree_util.tree_leaves(
            state, is_leaf=lambda value: isinstance(value, nnx.Variable))
        variable_ids.append({id(value) for value in leaves if isinstance(value, nnx.Variable)})
    if raw is averaged or variable_ids[0] & variable_ids[1]:
        raise ValueError("Raw and EMA share mutable parameters; use nnx.clone")
    return len(arrays[0]), sum(value.size for value in arrays[0])


def create_ema_model(raw):
    """Copy all Variables, preserving equal initial values but not identity."""
    averaged = nnx.clone(raw)
    assert_independent_parameters(raw, averaged)
    return averaged
