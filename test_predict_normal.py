import urllib.request, json

PORT = 8001

data = json.dumps({
    "year": 2008,
    "month": 8,
    "baltic_dry_index": 420.0,
    "container_rate_usd_40ft": 1780.0,
    "air_cargo_rate_usd_kg": 3.22,
    "bdi_mom_change_pct": -28.57,
    "container_yoy_pct": -22.94,
    "tanker_rate_aframax_usd_day": 17616.0,
    "bulk_carrier_handysize_usd_day": 17844.0,
    "on_time_delivery_pct": 0.94
}).encode()

req = urllib.request.Request(
    f"http://127.0.0.1:{PORT}/api/v1/shipping_classifier/predict",
    data=data, headers={"Content-Type": "application/json"}, method="POST"
)
res = urllib.request.urlopen(req)
print(res.read().decode())
