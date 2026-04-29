# Navon MinePlan Optimiser™

A Streamlit mine planning optimisation prototype by **Navon Labs** for short-term and long-term production scheduling.

The app includes:

- Copper open-pit block model scheduling
- Diamond mine scheduling using diamond grade in cpht and value per carat
- Uploadable CSV block model support
- Simplified slope precedence constraints
- Mining capacity and plant capacity constraints
- Grade cut-off, minimum/target/maximum plant feed grade constraints
- Stockpile capacity, stockpile reclaim and rehandle cost
- NPV/cash-flow optimisation
- Conventional greedy economic scheduling method
- Reinforcement-learning scheduling policy using tabular Q-learning
- Downloadable schedule CSV outputs
- 3D block model and scheduled extraction visualisation

> This is a decision-support demonstration app. It is not a certified reserve statement, feasibility study, or operational production plan. Validate all outputs with site-specific geotechnical, geometallurgical, processing, haulage, fleet, environmental, permitting and financial constraints before operational use.

---

## How to run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

---

## How to deploy on Streamlit Cloud

1. Create a new GitHub repository.
2. Upload all files in this folder to the repository.
3. Go to Streamlit Community Cloud.
4. Create a new app from your GitHub repository.
5. Set the main file path to:

```text
app.py
```

6. Deploy.

---

## Required CSV columns

Your uploaded block model should contain at least:

```text
block_id, x, y, z, bench, tonnes, grade
```

Optional columns:

```text
ore_tonnes, recovery, material, geo_domain, phase,
mining_cost_usd_t, processing_cost_usd_t,
selling_cost_usd_unit, commodity_price_usd_unit,
stockpile_eligible, predecessor_ids
```

If `predecessor_ids` is missing, the app creates a simplified 45-degree style bench precedence relationship from `x`, `y`, and `bench`.

---

## Copper model convention

- `grade` = copper grade in %Cu
- payable units = ore tonnes × grade/100 × recovery
- revenue = payable copper tonnes × copper price

## Diamond model convention

- `grade` = diamond grade in cpht (carats per hundred tonnes)
- recoverable carats = ore tonnes × cpht/100 × recovery
- revenue = recoverable carats × value per carat

---

## Planning methods

### Normal method

The normal method is a greedy economic scheduling heuristic. It ranks available blocks using a combined score based on value per tonne, grade, blend distance and the number of deeper blocks unlocked by mining the current block.

### Reinforcement-learning method

The RL method uses a lightweight tabular Q-learning agent. Each period, the agent chooses one of five scheduling policies:

- Value First
- Balanced
- Blend Control
- Stockpile Builder
- Pushback Unlock

The reward is based on period cash flow, discounted value, plant utilisation and grade constraint penalties.

---

## Folder structure

```text
.
├── app.py
├── requirements.txt
├── runtime.txt
├── README.md
├── assets/
│   └── navon_labs_logo.png
├── data/
│   ├── copper_block_model.csv
│   └── diamond_block_model.csv
└── .streamlit/
    └── config.toml
```
