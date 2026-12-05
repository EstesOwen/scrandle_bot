import json
from pathlib import Path
import pandas as pd

rows = []
for path in sorted(Path("../rawJSON").glob("*.json")):
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    date_str = payload["date_str"]
    for scroundex, scround in enumerate(payload["data"]):
        for index, entry in enumerate(scround):
            rows.append({
                "id": str(entry["id"]),
                "price": entry["price"],
                "rating": entry["rating"],
                "year": entry["year"],
                "title": entry["title"],
                "subtitle": entry["subtitle"],
                "country": entry["country"],
                "imagePath": f"data/images/{date_str}/{date_str}_{scroundex}_{index}.jpg",
            })
df = pd.DataFrame(rows)
df.to_csv("../dataframes/baseDataframe.csv", index=False)
