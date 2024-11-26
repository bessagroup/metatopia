import jax.numpy as jnp
import jax.tree as jt
from metatopia.utils import tree_extend


def test_tree_append_simple_array():
    """Test appending to a simple array."""
    base = jnp.array([[1.0, 2.0], [3.0, 4.0]])
    appended = jnp.array([5.0, 6.0])
    result = tree_extend(base, appended)
    expected = jnp.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    assert jnp.array_equal(result, expected)


def test_tree_append_dictionary():
    """Test appending with dictionary trees."""
    base = {
        "a": jnp.array([[1.0, 2.0], [3.0, 4.0]]),
        "b": jnp.array([5.0, 6.0]),
    }
    appended = {"a": jnp.array([7.0, 8.0]), "b": jnp.array(9.0)}
    result = tree_extend(base, appended)
    expected = {
        "a": jnp.array([[1.0, 2.0], [3.0, 4.0], [7.0, 8.0]]),
        "b": jnp.array([5.0, 6.0, 9.0]),
    }
    assert jt.structure(result) == jt.structure(expected)
    assert all(
        jnp.array_equal(result[k], expected[k]) for k in expected.keys()
    )


def test_tree_append_nested():
    """Test appending with nested structures."""
    base = {"outer": {"inner": jnp.array([[1.0, 2.0], [3.0, 4.0]])}}
    appended = {"outer": {"inner": jnp.array([5.0, 6.0])}}
    result = tree_extend(base, appended)
    expected = {
        "outer": {"inner": jnp.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])}
    }
    assert jt.structure(result) == jt.structure(expected)
    assert jnp.array_equal(
        result["outer"]["inner"], expected["outer"]["inner"]
    )


def test_tree_append_different_axis():
    """Test appending along different axes."""
    base = jnp.array([[1.0, 2.0], [3.0, 4.0]])
    appended = jnp.array([5.0, 6.0])

    # Append along axis 0 (default)
    result0 = tree_extend(base, appended)
    expected0 = jnp.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    assert jnp.array_equal(result0, expected0)

    # Append along axis 1
    result1 = tree_extend(base, jnp.array([5, 6]), axis=1)
    expected1 = jnp.array([[1.0, 2.0, 5.0], [3.0, 4.0, 6.0]])
    assert jnp.array_equal(result1, expected1)


if __name__ == "__main__":
    test_tree_append_simple_array()
    test_tree_append_dictionary()
    test_tree_append_nested()
    test_tree_append_different_axis()
    print("All tests passed!")
