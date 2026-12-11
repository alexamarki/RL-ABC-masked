"""Small tests that work even before installing Elegant or SB3."""

import numpy as np
from rl_framework.Agents.masking_common import validate_mask, mask_from_obs_numpy


def test_masks_read_last_four_observation_values():
    observation=np.array([9.,8.,7.,1.,0.,1.,0.])
    np.testing.assert_array_equal(mask_from_obs_numpy(observation), [1,0,1,0])


def test_invalid_mask_rejected():
    import pytest
    with pytest.raises(ValueError):
        validate_mask([1,0,0.2,1])
