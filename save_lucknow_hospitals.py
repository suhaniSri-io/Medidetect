import json
import time
from pathlib import Path

import requests

OUT = Path("data/lucknow_hospitals.json")
SERVERS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://z.overpass-api.de/api/interpreter",
]

# Bounding box covering Lucknow city
QUERY = """
[out:json][timeout:60];
(
  node["amenity"~"^(hospital|clinic)$"](26.70,80.80,26.95,81.10);
  way["amenity"~"^(hospital|clinic)$"](26.70,80.80,26.95,81.10);
);
out center;
"""

def fetch():
    for url in SERVERS:
        print("Trying", url)
        try:
            r = requests.post(url, data={"data": QUERY},
                              headers={"User-Agent": "AI-MediDetect/1.0 (educational)"},
                              timeout=(10, 90))
            if r.status_code == 200:
                return r.json()["elements"]
            print("  HTTP", r.status_code)
        except Exception as exc:
            print("  failed:", type(exc).__name__)
        time.sleep(2)
    return None

def main():
    elements = fetch()
    if not elements:
        print("\nNo server responded. Wait 10 minutes and run this again.")
        return

    hospitals, seen = [], set()
    for e in elements:
        tags = e.get("tags", {})
        center = e.get("center", {})
        lat = e.get("lat", center.get("lat"))
        lon = e.get("lon", center.get("lon"))
        if lat is None or lon is None:
            continue
        name = tags.get("name") or tags.get("official_name") or "Unnamed healthcare facility"
        key = (name.lower(), round(lat, 4), round(lon, 4))
        if key in seen:
            continue
        seen.add(key)
        hospitals.append({
            "name": name,
            "lat": lat,
            "lon": lon,
            "address": tags.get("addr:full") or tags.get("addr:street") or "Lucknow",
            "phone": tags.get("phone") or tags.get("contact:phone") or "",
            "website": tags.get("website") or "",
            "type": tags.get("amenity", "healthcare facility"),
            "emergency": tags.get("emergency", "").lower() == "yes",
        })

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(hospitals, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {len(hospitals)} facilities to {OUT}")

if __name__ == "__main__":
    main()