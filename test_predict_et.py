import urllib.request, json

PORT = 8001

data = json.dumps({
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
}).encode()

req = urllib.request.Request(
    f"http://127.0.0.1:{PORT}/api/v1/shipping_classifier/predict?status=testing",
    data=data, headers={"Content-Type": "application/json"}, method="POST"
)
res = urllib.request.urlopen(req)
print(res.read().decode())
