# imports
import requests
from transformers import CLIPProcessor, CLIPModel
import torch
import torch.nn as nn
from sklearn.preprocessing import RobustScaler
import joblib
from pathlib import Path
from PIL import Image
import pandas as pd
import os

# constants
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMAGE_PATH = "image.jpg"

countryCodes = {
    "ENG": "England",
    "USA": "USA",
    "CAN": "Canada",
    "BRA": "Brazil",
    "SCO": "Scotland",
    "GER": "Germany",
    "CZE": "Czechia",
    "AUS": "Australia",
    "NIR": "Northern Ireland",
    "POR": "Portugal",
    "JPN": "Japan",
    "ESP": "Spain",
    "HUN": "Hungary",
    "ITA": "Italy",
    "SWE": "Sweden",
    "THA": "Thailand",
    "SLV": "El Salvador",
    "MEX": "Mexico",
    "TUR": "Turkey",
    "POL": "Poland",
    "IRL": "Ireland",
    "NED": "Netherlands",
    "FRA": "France",
    "IDN": "Indonesia",
    "BEL": "Belgium",
    "WAL": "Wales",
    "AUT": "Austria",
    "JAM": "Jamaica",
    "NZL": "New Zealand",
    "IND": "India",
    "SRB": "Serbia",
    "QAT": "Qatar",
    "CRC": "Costa Rica",
    "NOR": "Norway",
    "VIE": "Vietnam",
    "CAM": "Cambodia",
    "TAN": "Tanzania",
    "CHI": "Chile",
    "ARG": "Argentina",
    "PAR": "Paraguay",
    "COL": "Colombia",
    "DEN": "Denmark",
    "SUI": "Switzerland",
    "KOR": "South Korea",
    "GRE": "Greece",
    "GUA": "Guatemala",
    "VEN": "Venezuela",
    "URU": "Uruguay",
    "MAS": "Malaysia",
    "MKD": "North Macedonia",
    "FIN": "Finland",
    "CYP": "Cyprus",
    "UAE": "United Arab Emirates",
    "ROU": "Romania",
    "SMR": "San Marino",
    "CHN": "China",
    "HON": "Honduras",
    "SGP": "Singapore",
    "LIE": "Liechtenstein",
    "PER": "Peru",
    "BRB": "Barbados",
    "SVK": "Slovakia",
    "FRO": "Faroe Islands",
    "GRL": "Greenland",
    "ISL": "Iceland",
    "MLT": "Malta",
    "LVA": "Latvia",
    "SPA": "Spain",
    "TKM": "Turkmenistan",
    "BOL": "Bolivia",
    "UK": "United Kingdom",
    "SUR": "Suriname",
    "UKR": "Ukraine",
    "RUS": "Russia",
    "EST": "Estonia",
    "CRO": "Croatia",
    "IOM": "Isle of Man",
    "BUL": "Bulgaria",
    "EGY": "Egypt",
    "RSA": "South Africa",
    "SIN": "Singapore",
    "BLZ": "Belize",
    "KAZ": "Kazakhstan",
    "PHI": "Philippines",
    "MNG": "Mongolia",
    "AFG": "Afghanistan",
    "AUS": "Australia",
    "BHR": "Bahrain",
    "BAN": "Bangladesh",
    "BHU": "Bhutan",
    "BRU": "Brunei Darussalam",
    "CAM": "Cambodia",
    "CHN": "China PR",
    "TPE": "Chinese Taipei",
    "GUM": "Guam",
    "HKG": "Hong Kong",
    "IND": "India",
    "IDN": "Indonesia",
    "IRN": "IR Iran",
    "IRQ": "Iraq",
    "JPN": "Japan",
    "JOR": "Jordan",
    "PRK": "Korea DPR",
    "KOR": "Korea Republic",
    "KUW": "Kuwait",
    "KGZ": "Kyrgyz Republic",
    "LAO": "Laos",
    "LIB": "Lebanon",
    "MAC": "Macau",
    "MAS": "Malaysia",
    "MDV": "Maldives",
    "MNG": "Mongolia",
    "MYA": "Myanmar",
    "NEP": "Nepal",
    "OMA": "Oman",
    "PAK": "Pakistan",
    "PLE": "Palestine",
    "PHI": "Philippines",
    "QAT": "Qatar",
    "KSA": "Saudi Arabia",
    "SIN": "Singapore",
    "SRI": "Sri Lanka",
    "SYR": "Syria",
    "TJK": "Tajikistan",
    "THA": "Thailand",
    "TLS": "Timor-Leste",
    "TKM": "Turkmenistan",
    "UAE": "United Arab Emirates",
    "UZB": "Uzbekistan",
    "VIE": "Vietnam",
    "YEM": "Yemen",
    "ALG": "Algeria",
    "ANG": "Angola",
    "BEN": "Benin",
    "BOT": "Botswana",
    "BFA": "Burkina Faso",
    "BDI": "Burundi",
    "CMR": "Cameroon",
    "CPV": "Cabo Verde",
    "CTA": "Central African Republic",
    "CHA": "Chad",
    "COM": "Comoros",
    "CGO": "Congo",
    "COD": "Congo DR",
    "CIV": "Côte d'Ivoire",
    "DJI": "Djibouti",
    "EGY": "Egypt",
    "EQG": "Equatorial Guinea",
    "ERI": "Eritrea",
    "SWZ": "Eswatini",
    "ETH": "Ethiopia",
    "GAB": "Gabon",
    "GAM": "Gambia",
    "GHA": "Ghana",
    "GUI": "Guinea",
    "GNB": "Guinea-Bissau",
    "KEN": "Kenya",
    "LES": "Lesotho",
    "LBR": "Liberia",
    "LBY": "Libya",
    "MAD": "Madagascar",
    "MWI": "Malawi",
    "MLI": "Mali",
    "MTN": "Mauritania",
    "MRI": "Mauritius",
    "MAR": "Morocco",
    "MOZ": "Mozambique",
    "NAM": "Namibia",
    "NIG": "Niger",
    "NGA": "Nigeria",
    "RWA": "Rwanda",
    "STP": "São Tomé and Príncipe",
    "SEN": "Senegal",
    "SEY": "Seychelles",
    "SLE": "Sierra Leone",
    "SOM": "Somalia",
    "RSA": "South Africa",
    "SSD": "South Sudan",
    "SDN": "Sudan",
    "TAN": "Tanzania",
    "TOG": "Togo",
    "TUN": "Tunisia",
    "UGA": "Uganda",
    "ZAM": "Zambia",
    "ZIM": "Zimbabwe",
    "AIA": "Anguilla",
    "ATG": "Antigua and Barbuda",
    "ARU": "Aruba",
    "BAH": "Bahamas",
    "BRB": "Barbados",
    "BLZ": "Belize",
    "BER": "Bermuda",
    "VGB": "British Virgin Islands",
    "CAN": "Canada",
    "CAY": "Cayman Islands",
    "CRC": "Costa Rica",
    "CUB": "Cuba",
    "CUW": "Curaçao",
    "DMA": "Dominica",
    "DOM": "Dominican Republic",
    "SLV": "El Salvador",
    "GRN": "Grenada",
    "GUA": "Guatemala",
    "GUY": "Guyana",
    "HAI": "Haiti",
    "HON": "Honduras",
    "JAM": "Jamaica",
    "MEX": "Mexico",
    "MSR": "Montserrat",
    "NCA": "Nicaragua",
    "PAN": "Panama",
    "PUR": "Puerto Rico",
    "SKN": "St. Kitts and Nevis",
    "LCA": "St. Lucia",
    "VIN": "St. Vincent and the Grenadines",
    "SUR": "Suriname",
    "TRI": "Trinidad and Tobago",
    "TCA": "Turks and Caicos Islands",
    "USA": "United States",
    "VIR": "US Virgin Islands",
    "ARG": "Argentina",
    "BOL": "Bolivia",
    "BRA": "Brazil",
    "CHI": "Chile",
    "COL": "Colombia",
    "ECU": "Ecuador",
    "PAR": "Paraguay",
    "PER": "Peru",
    "URU": "Uruguay",
    "VEN": "Venezuela",
    "ASA": "American Samoa",
    "COK": "Cook Islands",
    "FIJ": "Fiji",
    "NCL": "New Caledonia",
    "NZL": "New Zealand",
    "PNG": "Papua New Guinea",
    "SAM": "Samoa",
    "SOL": "Solomon Islands",
    "TAH": "Tahiti",
    "TGA": "Tonga",
    "VAN": "Vanuatu",
    "ALB": "Albania",
    "AND": "Andorra",
    "ARM": "Armenia",
    "AUT": "Austria",
    "AZE": "Azerbaijan",
    "BLR": "Belarus",
    "BEL": "Belgium",
    "BIH": "Bosnia and Herzegovina",
    "BUL": "Bulgaria",
    "CRO": "Croatia",
    "CYP": "Cyprus",
    "CZE": "Czechia",
    "DEN": "Denmark",
    "ENG": "England",
    "EST": "Estonia",
    "FRO": "Faroe Islands",
    "FIN": "Finland",
    "FRA": "France",
    "GEO": "Georgia",
    "GER": "Germany",
    "GIB": "Gibraltar",
    "GRE": "Greece",
    "HUN": "Hungary",
    "ISL": "Iceland",
    "ISR": "Israel",
    "ITA": "Italy",
    "KAZ": "Kazakhstan",
    "KVX": "Kosovo",
    "LVA": "Latvia",
    "LIE": "Liechtenstein",
    "LTU": "Lithuania",
    "LUX": "Luxembourg",
    "MLT": "Malta",
    "MDA": "Moldova",
    "MNE": "Montenegro",
    "NED": "Netherlands",
    "MKD": "North Macedonia",
    "NIR": "Northern Ireland",
    "NOR": "Norway",
    "POL": "Poland",
    "POR": "Portugal",
    "IRL": "Republic of Ireland",
    "ROU": "Romania",
    "RUS": "Russia",
    "SMR": "San Marino",
    "SCO": "Scotland",
    "SRB": "Serbia",
    "SVK": "Slovakia",
    "SVN": "Slovenia",
    "ESP": "Spain",
    "SWE": "Sweden",
    "SUI": "Switzerland",
    "TUR": "Türkiye",
    "UKR": "Ukraine",
    "WAL": "Wales",
}

def main():
    """
    get the dictionary for the day
    set up the CLIP models for embedding
    set up the MLP from weights
    set up the scaler from weights
    loop through each round for the day:
        scores = save a list whose contents are tuples that look like (side, pred_score)
        for each instance in the round:
            fetch and download the image from the round
            put the image and text together and run it through CLIP, which returns embedding tensors
            scale the price and the year
            turn the price, year, image, and text embeddings into a tensor with only one entry
            feed the tensor into the model to get the output
            save scores = (side, pred_score)
        print out that for the current round you're on, left if the left is higher and right otherwise 
    get rid of image.jpg
    """
    # create a session so we can hit the apis
    session = requests.Session()
    session.headers["User-Agent"] = "scrandle predictor"
    # load in the day's dictionary
    day_dict = getDaysDict(session)
    # load in the pretrained models
    clipModel = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
    clipProcessor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    # load in the mlp from weights
    mlpModel = MLP().to(DEVICE)
    state_dict = torch.load("mlp_weights.pt", map_location=DEVICE, weights_only=True)
    mlpModel.load_state_dict(state_dict)
    mlpModel.eval()
    # load in the scaler from weights
    scaler = joblib.load("scaler.joblib")
    for round_idx, scround in enumerate(day_dict["data"]):
        predictions = []
        for instance_idx, instance in enumerate(scround):
            # save the image and create the embeddings
            loadImage(instance["images_new"][0], session)
            textEmbedding, imageEmbedding = generateEmbeddings(instance, clipModel, clipProcessor)
            # now turn all the inputs into a tensor to feed into the mlp
            features_df = pd.DataFrame(
                [[float(instance["price"]) if instance["price"] else 0, float(instance["year"])]],
                columns=["price", "year"],
            )
            scaledFeatures = scaler.transform(features_df)
            numericalTensor = torch.tensor(scaledFeatures, dtype=torch.float32, device=DEVICE)      
            x = torch.cat([
                    numericalTensor,
                    textEmbedding.to(DEVICE),
                    imageEmbedding.to(DEVICE),
                ], dim=1,)
            # make the prediction
            with torch.no_grad():
                pred_score = mlpModel(x).item() * 100
            predictions.append(pred_score)
        # see which side is better and tell them how to vote
        print(f"Round {round_idx+1}: {"Left" if predictions[0] > predictions[1] else "Right"}")
    # get rid of the file we created
    try:
        os.remove(IMAGE_PATH)
    except FileNotFoundError:
        pass



def getDaysDict(session):
    day = input("Day of prediction(in the form YYYY-MM-DD): ")
    url = f"https://scrandle.com/history/{day}"
    try:
        r = session.get(url,timeout=15)
    except requests.RequestException as e:
        print(f"{day} failed: {e}")
        return None
    try:
        data = r.json()
    except ValueError:
        print(f"{day}: response wasn't valid JSON, skipping")
    return data

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(1026, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.model(x)

def loadImage(url, session):
    path = Path(IMAGE_PATH)
    try:
        r = session.get(url, timeout=20)
        path.write_bytes(r.content)
    except requests.RequestException as e:
        print(f"failed: {url} ({e})")
    return None

def generateEmbeddings(instance, model, processor):
    image = Image.open(IMAGE_PATH)
    title = instance["title"]
    subtitle = instance["subtitle"]
    country = countryCodes[instance["country"]]
    sentence = f"{title} {subtitle}, from {country}"
    inputs = processor(text=[sentence], images=image, return_tensors="pt", padding=True, truncation=True)
    outputs = model(**inputs)
    text_embeddings = outputs.text_embeds
    image_embeddings = outputs.image_embeds
    return text_embeddings, image_embeddings

if __name__ == "__main__":
    main()