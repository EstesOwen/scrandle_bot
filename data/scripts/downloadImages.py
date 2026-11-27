import json
import time
from pathlib import Path
import requests
from urllib.parse import urlparse

def main():
    '''
    for each json file in the rawJSON directory:
        create a directory in the images directory named jsonFile["date_str"]
        for round in jsonFile["data"]:
            for i in range(2): # this is where we save the two images from that round
                make http request for the image at jsonFile["data"][round][i]["images_new"]
                create path object named f"{jsonFile["date_str"]}_{round}_0"
                save the image in images/date with the file name specified above
    '''

    rawDir = Path("../rawJSON")
    picsDir = Path("../images")
    picsDir.mkdir(exist_ok=True)

    session = requests.Session()
    session.headers["User-Agent"] = "personal ML project"

    total = len(list(rawDir.glob("*.json")))
    current = 0

    for jsonFile in rawDir.glob("*.json"): # go through all the json files I scraped
        print(f"Progress: {(current/total)*100:.1f}%")
        current += 1
        data = json.loads(jsonFile.read_text())
        dayDir = Path(f"../images/{data["date_str"]}")
        dayDir.mkdir(exist_ok=True)
        for round in range(len(data["data"])):
            for i in range(2):
                path = dayDir / f"{data["date_str"]}_{round}_{i}.jpg"
                url = data["data"][round][i]["images_new"][0]
                if path.exists():
                    continue
                try:
                    r = session.get(url, timeout=20)
                    r.raise_for_status()
                    path.write_bytes(r.content)
                except requests.RequestException as e:
                    print(f"failed: {url} ({e})")

if __name__ == "__main__":
    main()