"""Local smoke tests. Run: python -m unittest test_project.py"""
import unittest
import numpy as np
import pandas as pd
from train_model import WINDOW_SIZE, extract_features, build_dataset
from project_utils import normalize_columns, predict_windows

class ProjectTests(unittest.TestCase):
    def test_feature_vector_shape(self):
        window = np.zeros((WINDOW_SIZE, 3))
        self.assertEqual(extract_features(window).shape, (11,))

    def test_column_aliases(self):
        frame = pd.DataFrame({"X": np.zeros(WINDOW_SIZE), "Y": np.zeros(WINDOW_SIZE), "Z": np.ones(WINDOW_SIZE)})
        clean = normalize_columns(frame)
        self.assertEqual(list(clean.columns), ["ax", "ay", "az"])
        self.assertEqual(len(clean), WINDOW_SIZE)

    def test_missing_axis_rejected(self):
        frame = pd.DataFrame({"x": np.zeros(WINDOW_SIZE), "y": np.zeros(WINDOW_SIZE)})
        with self.assertRaises(ValueError):
            normalize_columns(frame)

    def test_dataset_has_six_classes(self):
        _, labels = build_dataset(samples_per_class=2)
        self.assertEqual(set(labels), {"Walking", "Sitting", "Standing", "Turning", "Lying", "Stairs"})

if __name__ == "__main__":
    unittest.main(verbosity=2)
