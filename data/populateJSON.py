import json
import time
from datetime import date, timedelta
from pathlib import Path
import requests

# https://scrandle.com/history/2026-11-20
outputDirectory = Path("rawJSON")

session = requests.Session()
session.headers["User-Agent"] = "personal ML project"

yesterday = date.today() - timedelta(days=1)

for i in range(569):
    day = yesterday - timedelta(days=i)
    outputFile = outputDirectory / f"{day.isoformat()}.json"

    if outputFile.exists():
        continue

    url = f"https://scrandle.com/history/{day}"
    try:
        r = session.get(url,timeout=15)
    except requests.RequestException as e:
        print(f"{day} failed: {e}")
        continue

    if(r.status_code != 200):
        print(f"{day}: HTTP {r.status_code}, skipping")
        continue

    try:
        data = r.json()
    except ValueError:
        print(f"{day}: response wasn't valid JSON, skipping")
        continue

    outputFile.write_text(json.dumps(data, indent=2))
    print(f"{day} saved")
    time.sleep(0.05)

'''
yesterday = date.today() - timedelta(days=1)
for i in range(40):
    day = yesterday - timedelta(days=i)
    print(f"https://scrandle.com/history/{day}")'''