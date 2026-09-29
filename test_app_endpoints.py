"""
test_app_endpoints.py - Automated Endpoint & Pipeline Verification Suite
"""

import unittest
from app import app


class TestPlacementPredictionApp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        app.testing = True
        cls.client = app.test_client()

    def test_dashboard_route(self):
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Placement Prediction ML Platform", resp.data)

    def test_data_loading_route(self):
        resp = self.client.get("/data-loading")
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Data Loading", resp.data)
        self.assertIn(b"50,000", resp.data)

    def test_eda_route(self):
        resp = self.client.get("/eda")
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Placement Target Distribution", resp.data)

    def test_preprocessing_route(self):
        resp = self.client.get("/preprocessing")
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Data Leakage Audit", resp.data)
        self.assertIn(b"Salary Package", resp.data)

    def test_logistic_regression_route(self):
        resp = self.client.get("/logistic-regression")
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Logistic Regression", resp.data)
        self.assertIn(b"Regularization", resp.data)

    def test_decision_tree_route(self):
        resp = self.client.get("/decision-tree")
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Decision Tree", resp.data)
        self.assertIn(b"Optimal Depth", resp.data)

    def test_random_forest_route(self):
        resp = self.client.get("/random-forest")
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Random Forest", resp.data)
        self.assertIn(b"Out-of-Bag (OOB) Score", resp.data)

    def test_evaluation_route(self):
        resp = self.client.get("/evaluation")
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Leaderboard", resp.data)
        self.assertIn(b"Random Forest", resp.data)

    def test_api_plot_data(self):
        resp = self.client.get("/api/plot-data?column=CGPA&chart_type=histogram")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertTrue(data["success"])
        self.assertEqual(data["plot"]["column"], "CGPA")

    def test_api_models_random_forest(self):
        resp = self.client.get("/api/models/random-forest")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertTrue(data["success"])
        self.assertIn("oob_score", data["metrics"])
        self.assertGreater(data["metrics"]["oob_score"], 0.90)

    def test_api_imputation_comparison(self):
        resp = self.client.get("/api/imputation-comparison")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertTrue(data["success"])
        self.assertTrue(data["validation_passed"])
        self.assertEqual(len(data["comparison_table"]), 5)


if __name__ == "__main__":
    unittest.main()
