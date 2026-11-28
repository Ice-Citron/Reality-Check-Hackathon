from unittest.mock import Mock

from modal_app.flux_action_train import match_input_dtype


def test_qk_normalization_casts_back_to_the_projected_dtype():
    projected = Mock(dtype="bfloat16")
    normalized = Mock(dtype="float32")

    assert match_input_dtype(None, (projected,), normalized) is normalized.to.return_value
    normalized.to.assert_called_once_with(dtype="bfloat16")
