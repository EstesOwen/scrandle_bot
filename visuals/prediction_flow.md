# Prediction Pipeline Flow

```mermaid
%%{init: {'theme': 'base', 'themeVariables': { 'fontSize': '18px', 'primaryColor': '#eef4ff', 'primaryTextColor': '#1e293b', 'primaryBorderColor': '#64748b', 'lineColor': '#64748b', 'secondaryColor': '#f1f5f9', 'tertiaryColor': '#f8fafc' }}}%%
flowchart LR
    Setup["Setup: CLIPModel + CLIPProcessor, MLP (mlp_weights.pt), RobustScaler (scaler.joblib)"] -.-> Loop
    JSON["Raw JSON (day_dict['data'])"] --> Loop["For each round (Left & Right)"]

    Loop --> Img["Get image"]
    Loop --> Txt["Format text: '{title} {subtitle}, from {country}'"]
    Loop --> Num["Extract [price or 0, year]"]

    Img --> CLIP["CLIP -> text_embeds [1,512] + image_embeds [1,512]"]
    Txt --> CLIP
    Num --> Scale["scaler.transform -> [1,2]"]

    CLIP --> Cat["torch.cat -> x [1,1026]"]
    Scale --> Cat

    Cat --> MLP["MLP (1026->512->256->128->1->Sigmoid) * 100"]
    MLP --> Vote{"Left > Right?"}
    Vote -- Yes --> L["Round N: Left"]
    Vote -- No --> R["Round N: Right"]
```
