# MLP Architecture & Math Flow

Detailed layer-by-layer view of `MLP` from `finalPredictor/finalPredictor.py` (trained in `src/train.ipynb`):

```mermaid
%%{init: {'theme': 'base', 'themeVariables': { 'fontSize': '16px', 'primaryColor': '#f8fafc', 'primaryTextColor': '#1e293b', 'primaryBorderColor': '#334155', 'lineColor': '#475569' }}}%%
flowchart TB
    subgraph Row1[" "]
        direction LR
        X["input\nx\nshape: 1026"]
        Z1["linear\nz^(1) = W^(1)x + b^(1)\nshape: 512"]
        A1["activation + dropout\na^(1) = Dropout(ReLU(z^(1)))\nshape: 512"]
        Z2["linear\nz^(2) = W^(2)a^(1) + b^(2)\nshape: 256"]
        A2["activation + dropout\na^(2) = Dropout(ReLU(z^(2)))\nshape: 256"]
        X --> Z1 --> A1 --> Z2 --> A2
    end

    subgraph Row2[" "]
        direction LR
        Z3["linear\nz^(3) = W^(3)a^(2) + b^(3)\nshape: 128"]
        A3["activation\na^(3) = ReLU(z^(3))\nshape: 128"]
        Z4["linear\nz^(4) = W^(4)a^(3) + b^(4)\nshape: 1"]
        Yhat["output act.\nŷ = σ(z^(4))\nshape: 1"]
        Loss["loss (train)\nL(ŷ, y) = MSE(ŷ, y)\nshape: 1"]
        Z3 --> A3 --> Z4 --> Yhat --> Loss
    end

    A2 --> Z3

    classDef io fill:#f8fafc,stroke:#334155,stroke-width:2px,color:#1e293b;
    classDef lin fill:#f0fdfa,stroke:#0d9488,stroke-width:2px,color:#134e4a;
    classDef act fill:#fff7ed,stroke:#ea580c,stroke-width:2px,color:#7c2d12;

    class X,Loss io;
    class Z1,Z2,Z3,Z4 lin;
    class A1,A2,A3,Yhat act;

    style Row1 fill:transparent,stroke:none;
    style Row2 fill:transparent,stroke:none;
```

### Parameter Shapes & Operations
- **Input `x`** (`1026`): `[price_scaled, year_scaled]` (`2`) + `text_embeds` (`512`) + `image_embeds` (`512`)
- **Layer 1**: `W^(1): 512 × 1026`, `b^(1): 512` → `ReLU` → `Dropout(p = 0.2)` *(train only)*
- **Layer 2**: `W^(2): 256 × 512`, `b^(2): 256` → `ReLU` → `Dropout(p = 0.2)` *(train only)*
- **Layer 3**: `W^(3): 128 × 256`, `b^(3): 128` → `ReLU`
- **Output Layer**: `W^(4): 1 × 128`, `b^(4): 1` → `Sigmoid` `σ(z) = 1 / (1 + e^-z)` ∈ `(0, 1)`
- **Training vs. Inference**:
  - **Training (`train.ipynb`)**: Mini-batch `X` of shape `n × 1026` (`n = 64`), `Z^(1) = X W^(1)ᵀ + b^(1)` (`n × 512`), optimized with `MSELoss` and `AdamW`.
  - **Inference (`finalPredictor.py`)**: `mlpModel.eval()` disables dropout, and `pred_score = ŷ * 100`.
