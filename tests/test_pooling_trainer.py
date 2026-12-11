import os
import json
import pytest
import numpy as np

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import tensorflow as tf

from multitask.config import ModelConfig, TrainingConfig
from multitask.models.hierarchical import MultiTaskModel
from multitask.trainers.trainer import Trainer

# Helpers: build models and fake datasets for testing
TASK_NAMES_4 = ['t0', 't1', 't2', 't3']


def make_model(output_pools=None, num_tasks=4, embedding_dim=32):
    """Build a small 4-task model with optional pools."""
    config = ModelConfig(
        task_structure=[[2], [2, 2]],
        task_names=TASK_NAMES_4[:num_tasks],
        output_pools=output_pools,
    )
    return MultiTaskModel(config=config, embedding_dim=embedding_dim)


def make_dataset(num_samples=64, embedding_dim=32, task_names=None, seed=42):
    """Create a fake dataset of (embeddings, labels_dict) pairs.
    
    Labels are random binary {0, 1} for each task. No masking by default.
    """
    task_names = task_names or TASK_NAMES_4
    rng = np.random.RandomState(seed)
    
    x = rng.randn(num_samples, embedding_dim).astype(np.float32)
    labels = {
        name: rng.randint(0, 2, size=(num_samples,)).astype(np.float32)
        for name in task_names
    }
    
    ds = tf.data.Dataset.from_tensor_slices((x, labels)).batch(16)
    return ds


def make_dataset_with_masking(num_samples=64, embedding_dim=32,
                               task_names=None, mask_rate=0.3, seed=42):
    """Create a fake dataset with some labels masked (-1)."""
    task_names = task_names or TASK_NAMES_4
    rng = np.random.RandomState(seed)
    
    x = rng.randn(num_samples, embedding_dim).astype(np.float32)
    labels = {}
    for name in task_names:
        y = rng.randint(0, 2, size=(num_samples,)).astype(np.float32)
        mask = rng.rand(num_samples) < mask_rate
        y[mask] = -1
        labels[name] = y
    
    ds = tf.data.Dataset.from_tensor_slices((x, labels)).batch(16)
    return ds


# ######################################################################
#  SECTION 1: REGRESSION TESTS
# ######################################################################

class TestRegressionTrainerNoPools:
    """Trainer behavior must be unchanged when no pools are configured."""

    def test_fit_returns_thresholds_for_tasks_only(self):
        model = make_model()
        trainer = Trainer(model, TrainingConfig(epochs=1))
        ds = make_dataset()
        
        history, thresholds = trainer.fit(ds, ds, num_tasks=4, verbose=0)
        
        assert set(thresholds.keys()) == set(TASK_NAMES_4)

    def test_evaluate_returns_task_metrics_only(self):
        model = make_model()
        trainer = Trainer(model, TrainingConfig(epochs=1))
        ds = make_dataset()
        
        trainer.fit(ds, ds, num_tasks=4, verbose=0)
        results = trainer.evaluate(ds)
        
        assert 'task_metrics' in results
        assert 'pool_metrics' not in results
        assert set(results['task_metrics'].keys()) == set(TASK_NAMES_4)

    def test_evaluate_overall_metrics_present(self):
        model = make_model()
        trainer = Trainer(model, TrainingConfig(epochs=1))
        ds = make_dataset()
        
        trainer.fit(ds, ds, num_tasks=4, verbose=0)
        results = trainer.evaluate(ds)
        
        assert 'overall_metrics' in results
        assert isinstance(results['overall_metrics'], dict)

    def test_fit_with_optimize_thresholds(self):
        model = make_model()
        trainer = Trainer(model, TrainingConfig(epochs=1))
        ds = make_dataset()
        
        history, thresholds = trainer.fit(
            ds, ds, num_tasks=4, optimize_thresholds=True, verbose=0
        )
        
        # Should have thresholds for all 4 tasks
        assert set(thresholds.keys()) == set(TASK_NAMES_4)
        for name in TASK_NAMES_4:
            assert isinstance(thresholds[name], float)


# ######################################################################
#  SECTION 2: UNIT TESTS — _derive_pooled_labels
# ######################################################################

class TestDerivePooledLabelsMax:
    """Max pooling on ground truth labels."""

    def test_max_no_masking(self):
        model = make_model(output_pools={
            'pool': {'tasks': ['t0', 't1'], 'strategy': 'max'}
        })
        trainer = Trainer(model)
        
        y_true = {
            't0': np.array([0, 1, 0, 1], dtype=np.float32),
            't1': np.array([1, 0, 0, 1], dtype=np.float32),
            't2': np.array([0, 0, 1, 1], dtype=np.float32),
            't3': np.array([1, 1, 0, 0], dtype=np.float32),
        }
        result = trainer._derive_pooled_labels(y_true)
        expected = np.array([1, 1, 0, 1], dtype=np.float32)
        np.testing.assert_array_equal(result['pool'], expected)

    def test_max_with_partial_masking(self):
        model = make_model(output_pools={
            'pool': {'tasks': ['t0', 't1'], 'strategy': 'max'}
        })
        trainer = Trainer(model)
        
        y_true = {
            't0': np.array([0, -1, 0, -1], dtype=np.float32),
            't1': np.array([1,  0, -1, -1], dtype=np.float32),
            't2': np.array([0,  0,  0,  0], dtype=np.float32),
            't3': np.array([0,  0,  0,  0], dtype=np.float32),
        }
        result = trainer._derive_pooled_labels(y_true)
        # obs0: max(0,1)=1; obs1: t0 masked→max(0)=0; obs2: t1 masked→max(0)=0; obs3: both masked→-1
        expected = np.array([1, 0, 0, -1], dtype=np.float32)
        np.testing.assert_array_equal(result['pool'], expected)

    def test_max_all_masked(self):
        model = make_model(output_pools={
            'pool': {'tasks': ['t0', 't1'], 'strategy': 'max'}
        })
        trainer = Trainer(model)
        
        y_true = {
            't0': np.array([-1, -1], dtype=np.float32),
            't1': np.array([-1, -1], dtype=np.float32),
            't2': np.array([0, 0], dtype=np.float32),
            't3': np.array([0, 0], dtype=np.float32),
        }
        result = trainer._derive_pooled_labels(y_true)
        np.testing.assert_array_equal(result['pool'], np.array([-1, -1], dtype=np.float32))


class TestDerivePooledLabelsMean:
    """Mean pooling on ground truth labels."""

    def test_mean_no_masking(self):
        model = make_model(output_pools={
            'pool': {'tasks': ['t0', 't1'], 'strategy': 'mean'}
        })
        trainer = Trainer(model)
        
        y_true = {
            't0': np.array([0, 1, 0, 1], dtype=np.float32),
            't1': np.array([1, 0, 0, 1], dtype=np.float32),
            't2': np.array([0, 0, 0, 0], dtype=np.float32),
            't3': np.array([0, 0, 0, 0], dtype=np.float32),
        }
        result = trainer._derive_pooled_labels(y_true)
        expected = np.array([0.5, 0.5, 0.0, 1.0], dtype=np.float32)
        np.testing.assert_allclose(result['pool'], expected, atol=1e-6)

    def test_mean_with_masking_excludes_masked(self):
        """Mean should only average over non-masked constituents."""
        model = make_model(output_pools={
            'pool': {'tasks': ['t0', 't1'], 'strategy': 'mean'}
        })
        trainer = Trainer(model)
        
        y_true = {
            't0': np.array([1, -1], dtype=np.float32),
            't1': np.array([0,  1], dtype=np.float32),
            't2': np.array([0,  0], dtype=np.float32),
            't3': np.array([0,  0], dtype=np.float32),
        }
        result = trainer._derive_pooled_labels(y_true)
        # obs0: mean(1, 0) = 0.5; obs1: t0 masked → mean(1) = 1.0
        expected = np.array([0.5, 1.0], dtype=np.float32)
        np.testing.assert_allclose(result['pool'], expected, atol=1e-6)


class TestDerivePooledLabelsMin:
    """Min pooling on ground truth labels."""

    def test_min_no_masking(self):
        model = make_model(output_pools={
            'pool': {'tasks': ['t0', 't1'], 'strategy': 'min'}
        })
        trainer = Trainer(model)
        
        y_true = {
            't0': np.array([0, 1, 0, 1], dtype=np.float32),
            't1': np.array([1, 0, 0, 1], dtype=np.float32),
            't2': np.array([0, 0, 0, 0], dtype=np.float32),
            't3': np.array([0, 0, 0, 0], dtype=np.float32),
        }
        result = trainer._derive_pooled_labels(y_true)
        expected = np.array([0, 0, 0, 1], dtype=np.float32)
        np.testing.assert_array_equal(result['pool'], expected)


class TestDerivePooledLabelsNoPools:
    """No pools configured → empty dict."""

    def test_returns_empty_dict(self):
        model = make_model()  # no pools
        trainer = Trainer(model)
        result = trainer._derive_pooled_labels({'t0': np.zeros(4), 't1': np.zeros(4)})
        assert result == {}


class TestDerivePooledLabels2DInput:
    """Labels with shape [n, 1] should be handled correctly."""

    def test_2d_input_flattened(self):
        model = make_model(output_pools={
            'pool': {'tasks': ['t0', 't1'], 'strategy': 'max'}
        })
        trainer = Trainer(model)
        
        y_true = {
            't0': np.array([[0], [1]], dtype=np.float32),
            't1': np.array([[1], [0]], dtype=np.float32),
            't2': np.array([[0], [0]], dtype=np.float32),
            't3': np.array([[0], [0]], dtype=np.float32),
        }
        result = trainer._derive_pooled_labels(y_true)
        expected = np.array([1, 1], dtype=np.float32)
        np.testing.assert_array_equal(result['pool'], expected)


# ######################################################################
#  SECTION 3: INTEGRATION TESTS
# ######################################################################

class TestFitWithPools:
    """fit() should include pool thresholds."""

    def test_default_thresholds_include_pools(self):
        model = make_model(output_pools={
            'pool': {'tasks': ['t0', 't1'], 'strategy': 'max'}
        })
        trainer = Trainer(model, TrainingConfig(epochs=1))
        ds = make_dataset()
        
        history, thresholds = trainer.fit(ds, ds, num_tasks=4, verbose=0)
        
        # Should have thresholds for 4 tasks + 1 pool
        assert 'pool' in thresholds
        assert thresholds['pool'] == 0.5  # default
        assert set(TASK_NAMES_4).issubset(thresholds.keys())

    def test_optimized_thresholds_include_pools(self):
        model = make_model(output_pools={
            'pool': {'tasks': ['t0', 't1'], 'strategy': 'max'}
        })
        trainer = Trainer(model, TrainingConfig(epochs=1))
        ds = make_dataset()
        
        history, thresholds = trainer.fit(
            ds, ds, num_tasks=4, optimize_thresholds=True, verbose=0
        )
        
        assert 'pool' in thresholds
        assert isinstance(thresholds['pool'], float)

    def test_multiple_pools_thresholds(self):
        model = make_model(output_pools={
            'pool_a': {'tasks': ['t0', 't1'], 'strategy': 'max'},
            'pool_b': {'tasks': ['t2', 't3'], 'strategy': 'mean'},
        })
        trainer = Trainer(model, TrainingConfig(epochs=1))
        ds = make_dataset()
        
        history, thresholds = trainer.fit(ds, ds, num_tasks=4, verbose=0)
        
        assert 'pool_a' in thresholds
        assert 'pool_b' in thresholds


class TestEvaluateWithPools:
    """evaluate() should produce pool_metrics alongside task_metrics."""

    def _train_and_evaluate(self, output_pools=None, optimize_thresholds=False):
        """Helper: train for 1 epoch, then evaluate."""
        model = make_model(output_pools=output_pools)
        trainer = Trainer(model, TrainingConfig(epochs=1))
        ds = make_dataset()
        
        trainer.fit(ds, ds, num_tasks=4,
                    optimize_thresholds=optimize_thresholds, verbose=0)
        results = trainer.evaluate(ds)
        return results

    def test_pool_metrics_present(self):
        results = self._train_and_evaluate(
            output_pools={'pool': {'tasks': ['t0', 't1'], 'strategy': 'max'}}
        )
        assert 'pool_metrics' in results
        assert 'pool' in results['pool_metrics']

    def test_pool_metrics_has_expected_keys(self):
        results = self._train_and_evaluate(
            output_pools={'pool': {'tasks': ['t0', 't1'], 'strategy': 'max'}}
        )
        pm = results['pool_metrics']['pool']
        # Should have at least some metrics
        assert len(pm) > 0

    def test_task_metrics_unchanged(self):
        """task_metrics should still only contain architectural tasks."""
        results = self._train_and_evaluate(
            output_pools={'pool': {'tasks': ['t0', 't1'], 'strategy': 'max'}}
        )
        assert set(results['task_metrics'].keys()) == set(TASK_NAMES_4)
        assert 'pool' not in results['task_metrics']

    def test_overall_metrics_excludes_pools(self):
        """overall_metrics should average over tasks only, not pools."""
        results = self._train_and_evaluate(
            output_pools={'pool': {'tasks': ['t0', 't1'], 'strategy': 'max'}}
        )
        # overall_metrics should be the same whether or not pools exist
        results_no_pool = self._train_and_evaluate()
        
        # Both should have the same metric keys
        assert set(results['overall_metrics'].keys()) == set(results_no_pool['overall_metrics'].keys())

    def test_probabilities_dict_includes_pools(self):
        results = self._train_and_evaluate(
            output_pools={'pool': {'tasks': ['t0', 't1'], 'strategy': 'max'}}
        )
        assert 'pool' in results['probabilities_dict']

    def test_predictions_dict_includes_pools(self):
        results = self._train_and_evaluate(
            output_pools={'pool': {'tasks': ['t0', 't1'], 'strategy': 'max'}}
        )
        if 'predictions_dict' in results:
            assert 'pool' in results['predictions_dict']

    def test_thresholds_used_includes_pools(self):
        results = self._train_and_evaluate(
            output_pools={'pool': {'tasks': ['t0', 't1'], 'strategy': 'max'}}
        )
        if 'thresholds_used' in results:
            assert 'pool' in results['thresholds_used']

    def test_evaluate_with_optimized_thresholds(self):
        results = self._train_and_evaluate(
            output_pools={'pool': {'tasks': ['t0', 't1'], 'strategy': 'max'}},
            optimize_thresholds=True,
        )
        assert 'pool_metrics' in results
        pm = results['pool_metrics']['pool']
        # With optimized thresholds, should have binary metrics
        assert 'f1' in pm or 'accuracy' in pm

    def test_evaluate_prob_only_metrics(self):
        """When no thresholds, only probability metrics should be computed."""
        model = make_model(output_pools={
            'pool': {'tasks': ['t0', 't1'], 'strategy': 'max'}
        })
        trainer = Trainer(model, TrainingConfig(epochs=1))
        ds = make_dataset()
        trainer.fit(ds, ds, num_tasks=4, verbose=0)
        
        # Evaluate with probability-only metrics
        results = trainer.evaluate(ds, metrics=['auc', 'average_precision'])
        
        assert 'pool_metrics' in results


class TestEvaluateWithMasking:
    """evaluate() should handle masked labels correctly for pools."""

    def test_pool_metrics_with_masked_data(self):
        model = make_model(output_pools={
            'pool': {'tasks': ['t0', 't1'], 'strategy': 'max'}
        })
        trainer = Trainer(model, TrainingConfig(epochs=1))
        ds_train = make_dataset()
        ds_eval = make_dataset_with_masking(mask_rate=0.3)
        
        trainer.fit(ds_train, ds_train, num_tasks=4, verbose=0)
        results = trainer.evaluate(ds_eval)
        
        assert 'pool_metrics' in results
        # Pool metrics should still be computed (some samples are valid)
        assert results['pool_metrics']['pool'] is not None


class TestLossFunctionIgnoresPools:
    """The training loss should only iterate over architectural tasks."""

    def test_loss_function_task_count(self):
        """Loss function should be built for 4 tasks, not 4+pools."""
        model = make_model(output_pools={
            'pool': {'tasks': ['t0', 't1'], 'strategy': 'max'}
        })
        trainer = Trainer(model, TrainingConfig(epochs=1))
        ds = make_dataset()
        
        # Fit should work — loss function only iterates task_names
        history, _ = trainer.fit(ds, ds, num_tasks=4, verbose=0)
        
        # Should complete without errors about pool keys in loss
        assert history is not None


class TestMultiplePoolsIntegration:
    """Multiple pools should all work through the full pipeline."""

    def test_two_pools_full_pipeline(self):
        model = make_model(output_pools={
            'pool_a': {'tasks': ['t0', 't1'], 'strategy': 'max'},
            'pool_b': {'tasks': ['t2', 't3'], 'strategy': 'min'},
        })
        trainer = Trainer(model, TrainingConfig(epochs=1))
        ds = make_dataset()
        
        history, thresholds = trainer.fit(
            ds, ds, num_tasks=4, optimize_thresholds=True, verbose=0
        )
        
        assert 'pool_a' in thresholds
        assert 'pool_b' in thresholds
        
        results = trainer.evaluate(ds)
        
        assert 'pool_metrics' in results
        assert 'pool_a' in results['pool_metrics']
        assert 'pool_b' in results['pool_metrics']


# ######################################################################
#  Run without pytest if needed
# ######################################################################

if __name__ == "__main__":
    pytest.main([__file__, "-v"])

# ######################################################################
#  SECTION: POOLED LOSS ("loss": "pooled")
# ######################################################################

POOLED = {'p': {'tasks': ['t2', 't3'], 'strategy': 'max', 'loss': 'pooled'}}
TYPES = {'t0': 'a', 't1': 'a', 't2': 'b', 't3': 'b'}


def _bce(y, p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def _batch(seed=0, n=8):
    rng = np.random.RandomState(seed)
    y_true = {t: rng.randint(0, 2, size=(n, 1)).astype(np.float32) for t in TASK_NAMES_4}
    y_true['t0'][0] = -1
    y_true['t2'][1] = -1                      # one constituent masked: pool still labelled
    y_true['t2'][2] = y_true['t3'][2] = -1    # every constituent masked: pool masked
    y_pred = {t: rng.uniform(0.05, 0.95, size=(n, 1)).astype(np.float32) for t in TASK_NAMES_4}
    return y_true, y_pred


class TestPooledLossConfig:

    def test_default_is_constituents(self):
        cfg = ModelConfig(task_structure=[[2], [2, 2]], task_names=TASK_NAMES_4,
                          output_pools={'p': {'tasks': ['t2', 't3'], 'strategy': 'max'}})
        assert cfg.get_pool_config('p')['loss'] == 'constituents'

    def test_pooled_accepted(self):
        cfg = ModelConfig(task_structure=[[2], [2, 2]], task_names=TASK_NAMES_4,
                          output_pools=POOLED)
        assert cfg.get_pool_config('p')['loss'] == 'pooled'

    @pytest.mark.parametrize("pool,match", [
        ({'tasks': ['t2', 't3'], 'strategy': 'max', 'loss': 'sum'}, "not valid"),
        ({'tasks': ['t2', 't3'], 'strategy': 'mean', 'loss': 'pooled'}, "strategy 'max'"),
    ])
    def test_invalid(self, pool, match):
        with pytest.raises(ValueError, match=match):
            ModelConfig(task_structure=[[2], [2, 2]], task_names=TASK_NAMES_4,
                        output_pools={'p': pool})

    def test_pooled_needs_binary_constituents(self):
        with pytest.raises(ValueError, match="binary constituent"):
            ModelConfig(task_structure=[[2], [2, 2]], task_names=TASK_NAMES_4,
                        task_types=['binary', 'binary', 'multiclass', 'binary'],
                        num_classes_per_task=[2, 2, 3, 2], output_pools=POOLED)


class TestPooledLoss:

    def test_constituents_default_is_unchanged(self):
        """A pool without 'loss' leaves the loss exactly as with no pool."""
        y_true, y_pred = _batch()
        cw = [{0: 1.0, 1: 2.0}, {0: 0.7, 1: 1.5}, {0: 1.2, 1: 0.4}, {0: 1.0, 1: 1.0}]
        tw = [1.0, 1.0, 2.0, 2.0]
        plain = Trainer(make_model(), TrainingConfig())._build_loss_function(
            4, cw, tw, task_type_mapping=TYPES)
        pooled_off = Trainer(make_model({'p': {'tasks': ['t2', 't3'], 'strategy': 'max'}}),
                             TrainingConfig())._build_loss_function(
            4, cw, tw, task_type_mapping=TYPES)
        assert float(plain(y_true, y_pred)) == float(pooled_off(y_true, y_pred))

    def test_matches_hand_computation(self):
        y_true, y_pred = _batch()
        cw = [{0: 1.0, 1: 2.0}, {0: 0.7, 1: 1.5}, {0: 9.0, 1: 9.0}, {0: 9.0, 1: 9.0}]
        tw = [1.0, 1.0, 2.0, 2.0]
        pw = {'p': {0: 0.5, 1: 3.0}}
        loss = Trainer(make_model(POOLED), TrainingConfig())._build_loss_function(
            4, cw, tw, task_type_mapping=TYPES, pool_class_weights=pw)

        total, count = 0.0, 0.0
        for i, t in enumerate(['t0', 't1']):      # type 'a': nu 1, |T_a| = 2
            y, p = y_true[t].ravel(), y_pred[t].ravel()
            m = y != -1
            w = np.where(y == 0, cw[i][0], cw[i][1])
            total += np.sum(_bce(np.where(m, y, 0), p) * w * m) * 1.0 / 2
            count += m.sum()
        # type 'b' is the pool alone: nu 2, |T_b| = 1; the constituents'
        # own class weights (9) are not used
        y = np.maximum(y_true['t2'], y_true['t3']).ravel()
        p = np.maximum(y_pred['t2'], y_pred['t3']).ravel()
        m = y != -1
        w = np.where(y == 0, 0.5, 3.0)
        total += np.sum(_bce(np.where(m, y, 0), p) * w * m) * 2.0
        count += m.sum()
        assert m.sum() == 7  # only the row with both constituents masked drops
        np.testing.assert_allclose(float(loss(y_true, y_pred)), total / (count + 1e-7),
                                   rtol=1e-5)

    def test_pool_counts_as_one_task_in_a_shared_type(self):
        """With t1 in the pool's task-type, |T_k| = 2 (t1 + the pool)."""
        y_true, y_pred = _batch()
        cw = [{0: 1.0, 1: 1.0}] * 4
        types = {'t0': 'a', 't1': 'b', 't2': 'b', 't3': 'b'}
        loss = Trainer(make_model(POOLED), TrainingConfig())._build_loss_function(
            4, cw, [1.0] * 4, task_type_mapping=types)
        terms, count = 0.0, 0.0
        for t, f in (('t0', 1.0), ('t1', 0.5)):
            y, p = y_true[t].ravel(), y_pred[t].ravel()
            m = y != -1
            terms += np.sum(_bce(np.where(m, y, 0), p) * m) * f
            count += m.sum()
        y = np.maximum(y_true['t2'], y_true['t3']).ravel()
        p = np.maximum(y_pred['t2'], y_pred['t3']).ravel()
        m = y != -1
        terms += np.sum(_bce(np.where(m, y, 0), p) * m) * 0.5
        count += m.sum()
        np.testing.assert_allclose(float(loss(y_true, y_pred)), terms / (count + 1e-7),
                                   rtol=1e-5)

    def test_gradient_reaches_only_the_highest_head(self):
        y_true, y_pred = _batch()
        loss = Trainer(make_model(POOLED), TrainingConfig())._build_loss_function(
            4, [{0: 1.0, 1: 1.0}] * 4, [1.0] * 4, task_type_mapping=TYPES)
        preds = {t: tf.Variable(v) for t, v in y_pred.items()}
        with tf.GradientTape() as tape:
            value = loss(y_true, {t: v * 1.0 for t, v in preds.items()})
        g2, g3 = (g.numpy().ravel() for g in tape.gradient(value, [preds['t2'], preds['t3']]))
        top2 = y_pred['t2'].ravel() > y_pred['t3'].ravel()
        labelled = (np.maximum(y_true['t2'], y_true['t3']) != -1).ravel()
        assert np.all(g3[top2] == 0) and np.all(g2[~top2] == 0)
        assert np.all((g2 + g3)[labelled] != 0) and np.all((g2 + g3)[~labelled] == 0)

    def test_constituents_must_share_a_task_type(self):
        types = {'t0': 'a', 't1': 'a', 't2': 'a', 't3': 'b'}
        with pytest.raises(ValueError, match="share one task-type"):
            Trainer(make_model(POOLED), TrainingConfig())._build_loss_function(
                4, [{0: 1.0, 1: 1.0}] * 4, [1.0] * 4, task_type_mapping=types)

    def test_pool_class_weights_from_training_labels(self):
        ds = make_dataset_with_masking()
        trainer = Trainer(make_model(POOLED), TrainingConfig())
        got = trainer._compute_pool_class_weights(ds)
        y = np.concatenate([np.maximum(l['t2'].numpy(), l['t3'].numpy()) for _, l in ds])
        y = y[y != -1].astype(int)
        n0, n1 = np.bincount(y, minlength=2)
        assert got['p'] == pytest.approx({0: len(y) / (2 * n0), 1: len(y) / (2 * n1)})

    def test_fit_and_evaluate(self):
        model = make_model(POOLED)
        trainer = Trainer(model, TrainingConfig(epochs=1))
        ds = make_dataset_with_masking()
        history, thresholds = trainer.fit(ds, ds, num_tasks=4, verbose=0,
                                          task_type_mapping=TYPES)
        assert np.isfinite(history.history['loss'][0])
        assert 'p' in thresholds
        results = trainer.evaluate(ds)
        assert 'p' in results['pool_metrics']
