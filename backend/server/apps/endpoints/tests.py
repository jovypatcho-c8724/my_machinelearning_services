import inspect

from django.test import TestCase
from rest_framework.test import APIClient


class EndpointTests(TestCase):
    def test_predict_view(self):
        client = APIClient()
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
        classifier_url = "/api/v1/shipping_classifier/predict"
        response = client.post(classifier_url, input_data, format="json")
        self.assertEqual(response.status_code, 200)
        self.assertTrue("label" in response.data)
        self.assertTrue("request_id" in response.data)
        self.assertTrue("status" in response.data)