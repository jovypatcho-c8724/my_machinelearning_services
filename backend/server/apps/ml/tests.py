import inspect

from django.test import TestCase

from apps.ml.shipping_classifier.random_forest import RandomForestClassifier
from apps.ml.registry import MLRegistry


class MLTests(TestCase):
    def test_rf_algorithm(self):
        input_data = {
            "year": 2024,
            "month": 4,
            "baltic_dry_index": 2088.0,
            "container_rate_usd_40ft": 2870.0,
            "air_cargo_rate_usd_kg": 4.2,
            "bdi_mom_change_pct": -1.0,
            "container_yoy_pct": -11.42,
            "tanker_rate_aframax_usd_day": 32381.0,
            "bulk_carrier_handysize_usd_day": 14640.0,
            "on_time_delivery_pct": 0.887
        }
        my_alg = RandomForestClassifier()
        response = my_alg.compute_prediction(input_data)
        self.assertEqual("OK", response["status"], response.get("message", "No message"))
        self.assertIn("label", response)

    def test_registry(self):
        registry = MLRegistry()
        self.assertEqual(len(registry.endpoints), 0)

        endpoint_name = "shipping_classifier"
        algorithm_object = RandomForestClassifier()
        algorithm_name = "random forest"
        algorithm_status = "production"
        algorithm_version = "0.0.1"
        algorithm_owner = "Piotr"
        algorithm_description = "Random Forest with simple pre- and post-processing"
        algorithm_code = inspect.getsource(RandomForestClassifier)

        registry.add_algorithm(
            endpoint_name,
            algorithm_object,
            algorithm_name,
            algorithm_status,
            algorithm_version,
            algorithm_owner,
            algorithm_description,
            algorithm_code,
        )

        self.assertEqual(len(registry.endpoints), 1)