# src/data/reshape.py
"""
Reshape flat feature vectors into CNN-compatible 3D input.

For a 1D-CNN on tabular data:
  Input:  (n_samples, 12)       — flat feature matrix from StandardScaler
  Output: (n_samples, 12, 1)    — 12 timesteps, 1 channel per timestep

This treats each feature as a position in a 1D sequence.
The CNN learns local filter patterns across adjacent features.
Feature ordering matters — features are ordered by domain grouping:
  [vri_score, days_to_nearest_expiry, docs_expiring_in_30_days,
   historically_expired_count, avg_days_late_on_renewal,        <- document block
   unavailable_truck_ratio, driver_license_compliance_rate,     <- fleet/driver block
   trips_completed_last_30d, empty_return_rate,                 <- trip block
   activity_log_entries_7d,                                     <- engagement block
   vendor_age_days, active_driver_count]                        <- profile block
"""

import numpy as np
from numpy.typing import NDArray


def reshape_for_cnn(X: NDArray) -> NDArray:
    """
    Reshape a 2D feature array to 3D CNN input.

    Args:
        X: numpy array of shape (n_samples, n_features)

    Returns:
        numpy array of shape (n_samples, n_features, 1)
    """
    return X.reshape(X.shape[0], X.shape[1], 1)


def flatten_from_cnn(X: NDArray) -> NDArray:
    """
    Flatten CNN input back to 2D for non-CNN models.

    Args:
        X: numpy array of shape (n_samples, n_features, 1)

    Returns:
        numpy array of shape (n_samples, n_features)
    """
    return X.reshape(X.shape[0], -1)
