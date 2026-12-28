import numpy as np
from ml.train import predict


def test_metrics_come_from_real_test_set(bundle):
    m = bundle["metrics"]
    assert set(m.model) == {"decision_tree", "random_forest", "mlp"}
    assert ((m.accuracy > 0.5) & (m.accuracy <= 1)).all()
    cm = bundle["confusion"]["random_forest"]
    assert cm.sum() == bundle["n_test"]                       # confusion matrix covers exactly the test set
    assert abs(np.trace(cm) / cm.sum() - float(m[m.model == "random_forest"].accuracy.iloc[0])) < 1e-9


def test_probabilities_sum_to_one(bundle):
    out = predict(bundle, "random_forest", bundle["test_flows"].head(50))
    assert np.allclose(out[[c for c in out if c.startswith("p_")]].sum(axis=1), 1.0)
    assert out.attack_prob.between(0, 1).all()
