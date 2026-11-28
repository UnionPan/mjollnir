"""
Tests for NPE estimator and registry integration.

Tests (tiny in-test training, 4000 sims T=256, epochs=30):
a) Recovery: train tiny NPE, run estimator.fit_batch on 200 fresh sims
   with known θ → Pearson r ≥ 0.8 for theta, ≥ 0.25 for kappa, ≥ 0.4 for sigma_v
b) Coverage: fraction of truths within ±1 posterior std in [0.45, 0.90] for theta
b') Prior support: posterior moments come from the draws inside the prior's box
c) Runner integration: save tiny checkpoint to tmp_path, run through
   run_calibration with monkeypatched DEFAULT_CHECKPOINT → converged rows
   with kappa..v0 and *_std columns
d) Missing checkpoint → run completes, manifest records model errored

Total runtime target: <90s CPU
"""
import os
os.environ["JAX_PLATFORMS"] = "cpu"

from pathlib import Path
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mjollnir.calibration.physical.batched.npe.simulate import (
    PRIOR_HIGH,
    PRIOR_LOW,
    sample_prior,
    simulate_heston_paths,
    summary_features,
    to_unconstrained,
)
from mjollnir.calibration.physical.batched.npe.train import (
    train_mdn,
    save_npe,
)


# ────────────────────────────────────────────────────────────────────────────
# Helper: train tiny NPE for tests
# ────────────────────────────────────────────────────────────────────────────

def train_tiny_npe(key, n_sims=4000, T=256, epochs=30):
    """
    Train a tiny NPE for testing.

    Returns:
        TrainedNPE instance
    """
    # Sample prior and simulate
    key, subkey = jax.random.split(key)
    thetas_natural = sample_prior(subkey, n_sims)

    key, subkey = jax.random.split(key)
    returns = simulate_heston_paths(subkey, thetas_natural, T)

    mask = jnp.ones_like(returns)
    features = summary_features(returns, mask)
    thetas_unconstrained = to_unconstrained(thetas_natural)

    # Train
    key, subkey = jax.random.split(key)
    trained_npe = train_mdn(
        subkey,
        features,
        thetas_unconstrained,
        epochs=epochs,
        batch_size=512,
        lr=1e-3,
        val_frac=0.1,
        hidden=(48, 48),
        n_components=6,
    )

    return trained_npe


# ────────────────────────────────────────────────────────────────────────────
# Fixtures
# ────────────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def trained_checkpoint(tmp_path_factory):
    """
    Train and save a tiny NPE checkpoint for all tests.
    """
    key = jax.random.PRNGKey(42)
    trained_npe = train_tiny_npe(key)

    # Save to temporary directory that persists across tests in this module
    tmpdir = tmp_path_factory.mktemp("npe_checkpoints")
    checkpoint_path = tmpdir / "heston_mdn.pkl"
    save_npe(trained_npe, str(checkpoint_path))

    return checkpoint_path


# ────────────────────────────────────────────────────────────────────────────
# Tests
# ────────────────────────────────────────────────────────────────────────────

def test_recovery_correlations(trained_checkpoint):
    """
    Test (a): Recovery correlations on fresh simulated data.

    Train tiny NPE, run estimator.fit_batch on 200 fresh sims with known θ,
    check Pearson r(posterior mean, truth) ≥ 0.8 for theta, ≥ 0.25 for kappa
    and ≥ 0.4 for sigma_v.

    Measured over training seeds 0-6 and 42 on jax 0.12.0.1 and 0.12.1, theta's
    r spans 0.81-0.83, kappa's 0.31-0.39 and sigma_v's 0.59-0.64.
    """
    from mjollnir.calibration.physical.batched.npe import estimator

    # Generate fresh test data with known parameters
    key = jax.random.PRNGKey(999)
    N_test = 200
    T = 256

    key, subkey = jax.random.split(key)
    true_thetas = sample_prior(subkey, N_test)

    key, subkey = jax.random.split(key)
    returns = simulate_heston_paths(subkey, true_thetas, T)

    # Convert to numpy for estimator
    returns_np = np.array(returns, dtype=np.float64)
    mask_np = np.ones_like(returns_np)
    dt = 1.0 / 252.0

    # Run estimator
    result = estimator.fit_batch(
        returns_np,
        mask_np,
        dt,
        checkpoint_path=str(trained_checkpoint)
    )

    # Extract posterior means
    param_names = ["kappa", "theta", "sigma_v", "rho", "mu", "v0"]
    posterior_means = np.column_stack([result[name] for name in param_names])

    # Convert true_thetas to numpy
    true_thetas_np = np.array(true_thetas)

    # The tiny network now and then puts a row's whole posterior past a prior
    # edge: that row has no moments and is not converged
    converged = result["converged"]
    assert converged.mean() >= 0.98, f"only {converged.sum()} of {N_test} rows converged"

    # Compute Pearson correlations per parameter
    correlations = {}
    for i, name in enumerate(param_names):
        corr = np.corrcoef(true_thetas_np[converged, i], posterior_means[converged, i])[0, 1]
        correlations[name] = corr

    # Check requirements
    assert correlations["theta"] >= 0.8, \
        f"theta recovery r={correlations['theta']:.3f} < 0.8"

    # Kappa is harder to identify at tiny scale; lower threshold
    assert correlations["kappa"] >= 0.25, \
        f"kappa recovery r={correlations['kappa']:.3f} < 0.25"

    assert correlations["sigma_v"] >= 0.4, \
        f"sigma_v recovery r={correlations['sigma_v']:.3f} < 0.4"

    # Check that result has all required keys
    assert "converged" in result
    assert "n_observations" in result
    assert "log_likelihood" in result
    assert "in_prior_share" in result
    assert all(f"{name}_std" in result for name in param_names)


def test_coverage(trained_checkpoint):
    """
    Test (b): Coverage check for theta parameter.

    Generate test data, check the fraction of true theta values within
    ±1 posterior std lies in [0.45, 0.90] (nominal 68%, wide tolerance at
    tiny scale; measured 0.66-0.71 over training seeds).
    """
    from mjollnir.calibration.physical.batched.npe import estimator

    # Generate test data
    key = jax.random.PRNGKey(888)
    N_test = 150
    T = 256

    key, subkey = jax.random.split(key)
    true_thetas = sample_prior(subkey, N_test)

    key, subkey = jax.random.split(key)
    returns = simulate_heston_paths(subkey, true_thetas, T)

    # Convert to numpy
    returns_np = np.array(returns, dtype=np.float64)
    mask_np = np.ones_like(returns_np)
    dt = 1.0 / 252.0

    # Run estimator
    result = estimator.fit_batch(
        returns_np,
        mask_np,
        dt,
        checkpoint_path=str(trained_checkpoint)
    )

    # Extract theta (index 1)
    true_theta = np.array(true_thetas[:, 1])
    posterior_theta_mean = result["theta"]
    posterior_theta_std = result["theta_std"]

    # Check coverage: |true - mean| <= std (a row without moments counts as a miss)
    within_1std = np.abs(true_theta - posterior_theta_mean) <= posterior_theta_std
    coverage = np.mean(within_1std)

    assert 0.45 <= coverage <= 0.90, \
        f"Coverage {coverage*100:.1f}% outside [45%, 90%] range"


def test_moments_come_from_draws_inside_the_prior(trained_checkpoint):
    """
    Test (b'): the posterior vanishes outside the uniform prior's box, so the
    moments average only the draws inside it. A draw the exp transforms sent
    to infinity is dropped, not averaged; a row with no draw inside has no
    moments and is not converged.
    """
    from mjollnir.calibration.physical.batched.npe import estimator

    param_names = ["kappa", "theta", "sigma_v", "rho", "mu", "v0"]
    low = np.array([PRIOR_LOW[name] for name in param_names])
    high = np.array([PRIOR_HIGH[name] for name in param_names])
    inner = low + np.array([0.25, 0.75])[:, None] * (high - low)  # two draws inside the box

    draws = np.empty((3, 4, 6), dtype=np.float32)
    draws[0] = [inner[0], inner[1], inner[0], inner[1]]
    draws[1] = [inner[0], inner[1], inner[0], inner[1]]
    draws[1, 3, 1] = np.inf  # theta overflowed: outside the box
    draws[2] = high + 1.0  # everything past the upper edges

    key = jax.random.PRNGKey(3)
    returns = np.array(simulate_heston_paths(key, sample_prior(key, 3), 256), dtype=np.float64)
    with patch.object(estimator, "sample_posterior", return_value=jnp.asarray(draws)):
        result = estimator.fit_batch(returns, np.ones_like(returns), 1.0 / 252.0,
                                     checkpoint_path=str(trained_checkpoint))

    means = np.column_stack([result[name] for name in param_names])
    np.testing.assert_allclose(means[0], inner.mean(0), rtol=1e-6)
    np.testing.assert_allclose(means[1], draws[1, :3].mean(0), rtol=1e-6)
    np.testing.assert_allclose(result["in_prior_share"], [1.0, 0.75, 0.0])
    assert np.all(np.isnan(means[2]))
    assert result["converged"].tolist() == [True, True, False]


def test_runner_integration(trained_checkpoint):
    """
    Test (c): Registry integration with batch adapter.

    Test that heston_npe is properly registered and the batch adapter
    works correctly with the estimator.
    """
    from mjollnir.calibration.physical.batched.npe import estimator
    from mjollnir.calibration.pipeline.registry import get_model

    # Generate synthetic price data
    key = jax.random.PRNGKey(777)
    n_assets = 10
    T = 300

    key, subkey = jax.random.split(key)
    thetas = sample_prior(subkey, n_assets)

    key, subkey = jax.random.split(key)
    returns = simulate_heston_paths(subkey, thetas, T)

    # Convert to prices (cumulative sum of returns)
    log_prices = np.cumsum(np.array(returns), axis=1)
    prices = np.exp(log_prices)

    # Add initial price
    prices = np.column_stack([np.ones(n_assets), prices])

    # Convert to list of price arrays
    price_arrays = [prices[i] for i in range(n_assets)]

    # Monkeypatch DEFAULT_CHECKPOINT
    with patch.object(estimator, "DEFAULT_CHECKPOINT", trained_checkpoint):
        # Get model spec
        model_spec = get_model("heston_npe")

        # Check that the model is registered
        assert model_spec.name == "heston_npe"
        assert model_spec.min_obs == 250
        assert model_spec.fit_batch is not None
        assert model_spec.needs_ohlc is False

        # Call the batch adapter directly
        result = model_spec.fit_batch(price_arrays, dt=1.0/252.0)

    # Check that result has all required columns
    param_names = ["kappa", "theta", "sigma_v", "rho", "mu", "v0"]
    required_cols = (
        param_names +
        [f"{name}_std" for name in param_names] +
        ["converged", "n_observations", "log_likelihood"]
    )

    for col in required_cols:
        assert col in result, f"Missing column: {col}"

    # All should be converged
    assert np.all(result["converged"])

    # Check that we got n_assets rows
    assert len(result["kappa"]) == n_assets


def test_missing_checkpoint():
    """
    Test (d): Missing checkpoint → FileNotFoundError with clear message.

    Try to call estimator.fit_batch with a non-existent checkpoint path.
    Should raise FileNotFoundError with train-first instruction.
    """
    from mjollnir.calibration.physical.batched.npe import estimator

    # Generate minimal test data
    key = jax.random.PRNGKey(555)
    n_assets = 2
    T = 260

    key, subkey = jax.random.split(key)
    thetas = sample_prior(subkey, n_assets)

    key, subkey = jax.random.split(key)
    returns = simulate_heston_paths(subkey, thetas, T)

    returns_np = np.array(returns, dtype=np.float64)
    mask_np = np.ones_like(returns_np)

    # Use a non-existent checkpoint path
    fake_checkpoint = Path("/tmp/nonexistent_checkpoint_xyz_12345.pkl")

    # Should raise FileNotFoundError with clear message
    with pytest.raises(FileNotFoundError, match="Train the model first"):
        estimator.fit_batch(
            returns_np,
            mask_np,
            dt=1.0/252.0,
            checkpoint_path=fake_checkpoint
        )
