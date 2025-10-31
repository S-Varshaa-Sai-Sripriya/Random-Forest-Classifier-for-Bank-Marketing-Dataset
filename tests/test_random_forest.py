import unittest
import numpy as np

from src.models.random_forest import RandomForest


class TestRandomForest(unittest.TestCase):
    def test_fit_predict_simple(self):
        # Simple XOR-like separable data
        X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
        y = np.array([0, 1, 1, 0])
        rf = RandomForest(n_trees=3, max_depth=3, random_state=1)
        rf.fit(X, y)
        preds = rf.predict(X)
        self.assertEqual(preds.shape, y.shape)


if __name__ == "__main__":
    unittest.main()
