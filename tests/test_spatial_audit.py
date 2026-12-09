import unittest

import numpy as np
import pandas as pd

from spatial_audit.core import alignment, common_support, run_benchmark


class SpatialAuditTests(unittest.TestCase):
    def data(self):
        rows = []
        for patient in ("p1", "p2", "p3"):
            for visit in ("a", "b"):
                for i, (x, y) in enumerate([(20, 20), (30, 55), (75, 40), (65, 65)]):
                    rows.append({"patient": patient, "section": patient + visit, "spot": str(i),
                                 "x": x, "y": y, "label": i % 2, "expr_a": i % 2,
                                 "img_a": i % 2 + i / 10, "geom_area": i})
        return pd.DataFrame(rows)

    def test_patient_holdout_keeps_serial_sections_together(self):
        d = self.data()
        results, preds, folds = run_benchmark(d, "patient", 11, 2, 4, ["geom_area"])
        for fold in folds:
            self.assertNotIn(fold["held_out"], fold["training_groups"])
            self.assertEqual(fold["test_rows"], 8)
            held = preds[preds.held_out.eq(fold["held_out"])]
            self.assertTrue(held.patient.eq(fold["held_out"]).all())
            self.assertEqual(held.section.nunique(), 2)
        self.assertEqual(len(results), 18)
        self.assertFalse(preds.duplicated(["patient", "section", "spot", "model"]).any())

    def test_alignment_perturbations_and_unverified_status(self):
        d = self.data().query("section == 'p1a'").copy()
        lm = d[["patient", "section", "spot", "x", "y"]].rename(columns={"x": "expected_x", "y": "expected_y"})
        sizes = {"p1a": (100, 100)}
        self.assertEqual(alignment(d, sizes, lm, 8).status.iloc[0], "landmarks passed")
        self.assertEqual(alignment(d, sizes, None, 8).status.iloc[0], "landmark alignment unverified")
        for x in (100-d.x, d.x+15, d.x*.325):
            with self.subTest(x=x.to_list()):
                self.assertEqual(alignment(d.assign(x=x), sizes, lm, 8).status.iloc[0], "flag")

    def test_common_support_excludes_strata_without_both_classes(self):
        y = np.array([0, 0, 1, 0, 0])
        area = np.array([[1], [2], [3], [9], [10]])
        np.testing.assert_allclose(common_support(y, area, np.array([5])), [.5, .5, 1, 0, 0])


if __name__ == "__main__":
    unittest.main()
