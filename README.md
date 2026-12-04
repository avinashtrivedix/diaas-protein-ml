# Prescriptive AI: Inverse Plant Protein Formulation Engine

[![Live App](https://img.shields.io/badge/Streamlit-Live%20Demo-FF4B4B?logo=streamlit&logoColor=white)](https://diaas-protein-ml.streamlit.app)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Solver](https://img.shields.io/badge/SciPy-HiGHS%20LP-8CAAE6?logo=scipy&logoColor=white)](https://scipy.org/)
[![Tests](https://img.shields.io/badge/Tests-5%2F5%20Pytest%20Passing-2EA44F?logo=pytest&logoColor=white)](#automated-verification)

An end-to-end prescriptive optimization system that translates messy natural-language dietary and commercial constraints into mathematically optimal, complete-protein plant blends ($\text{DIAAS} \ge 1.0$).

![Dashboard Preview](assets/dashboard_preview.png)

---

## Why This Exists

Individual plant proteins are nutritionally incomplete—legumes (e.g., Pea) are limited in sulfur amino acids (SAA), while grains (e.g., Rice) are limited in Lysine. Finding the exact blend that hits complete-protein quality (FAO adult DIAAS $\ge 1.0$) while minimizing cost or calories under allergen and sensory caps is a constrained multi-objective optimization problem.

Pure LLMs parse natural language well but fail at exact constrained arithmetic and silently hallucinate recipes for impossible requests. Pure linear solvers guarantee exact mathematical optima but cannot interpret human intent. This engine strictly decouples the two: **the LLM only translates intent into a validated schema; SQLite and SciPy HiGHS enforce every hard constraint and compute the exact blend.**

### End-to-End Example

**Input Prompt:**
> *"Build me the cheapest soy-free and gluten-free blend, and keep Hemp Seed under 20% because of the taste."*

**1. Validated Pydantic $\rightarrow$ Solver Payload:**
```json
{
  "objective": "min_cost",
  "excluded_allergens": ["Soy", "Gluten"],
  "bounds_config": { "Hemp Seed": [0.0, 0.2] },
  "min_leucine": null
}
```

**2. Verified HiGHS Optimal Output (25g Target Protein, DIAAS Floor = 1.00):**

| Achieved DIAAS | Physical Scoop Size | Cost / Serving | Calories / Serving | Optimal Powder Blend |
| :---: | :---: | :---: | :---: | :--- |
| **1.000** | **31.2 g** | **$0.40** | **117.7 kcal** | **66.9%** Pea Isolate + **33.1%** Rice Isolate |

---

## System Architecture

```mermaid
flowchart TD
    A[Plain-English Prompt / Manual UI Controls] --> B{Input Mode}
    B -->|AI Parser Tab| C[Hybrid LLM Router<br/>Cloud Gemini 3.8 Flash / Local Ollama Llama 3.2]
    C --> D[Native JSON Schema + Pydantic<br/>FormulationConstraints]
    D --> E[Deterministic Guardrail<br/>_sanitize_bounds]
    E --> F[Parameterized SQLite Filter<br/>Excludes Allergens Before Solving]
    B -->|Manual Lab Controls| F
    F --> G[SciPy HiGHS Linear Programming Solver<br/>Protein-Space Optimization]
    G --> H[Physical Scoop Conversion & KPI Output<br/>Plotly Donut + FAO 9-EAA Radar Chart]
```

---

## Mathematical Formulation

### 1. Why Optimize in Protein-Contribution Space?
Optimizing directly over physical powder weights ($g_i$) creates a non-linear fractional program because each ingredient has a distinct protein density ($p_i$). Defining decision variables as **protein contribution shares** $w_i \ge 0$ with $\sum_{i} w_i = 1$ keeps every amino acid digestibility constraint strictly linear.

### 2. Multi-Objective Linear Programs
Let $a_{i,k}$ denote digestible essential amino acid $k$ (mg/g protein) in ingredient $i$, $R_k$ the FAO adult reference requirement for amino acid $k \in \{1, \dots, 9\}$, $c_i$ the cost per gram of powder, and $e_i$ the calories per gram of powder.

* **Maximize Protein Quality (`max_diaas`) — Epigraph (Maximin) Linearization:**
  Because $\text{DIAAS} = \min_{k} \left( \frac{\sum_i w_i a_{i,k}}{R_k} \right)$ is non-linear, an auxiliary variable $t$ linearizes the objective:

$$\max_{w, t} \; t \quad \text{subject to} \quad \sum_{i} w_i \frac{a_{i,k}}{R_k} \ge t \;\; \forall k \in \{1,\dots,9\}, \quad \sum_{i} w_i = 1, \quad l_i \le w_i \le u_i$$

* **Minimize Cost (`min_cost`) or Calories (`min_calories`) under a DIAAS Floor ($D_{\min}$):**
  Objective coefficients are normalized by protein fraction $p_i$ to reflect physical powder required per unit of protein:

$$\min_{w} \sum_{i} \left(\frac{c_i}{p_i}\right) w_i \quad \text{subject to} \quad \sum_{i} w_i \frac{a_{i,k}}{R_k} \ge D_{\min} \;\; \forall k \in \{1,\dots,9\}, \quad \sum_{i} w_i = 1, \quad l_i \le w_i \le u_i$$

### 3. Physical Scoop Mapping
Once HiGHS returns the optimal protein shares $w_i^*$, physical powder grams per ingredient for a target protein serving $P_{\text{target}}$ (default `25g`) are recovered deterministically:

$$g_i = \frac{w_i^* \cdot P_{\text{target}}}{p_i}, \qquad \text{Scoop Weight} = \sum_{i} g_i$$

---

## Key Engineering & Design Decisions

| Design Choice | Alternative Considered | Why This Architecture Won |
| :--- | :--- | :--- |
| **Parameterized SQL Allergen Filtering** | Asking the LLM to avoid allergens in its prompt | Removes restricted ingredients at the database layer before the solver ever sees them—zero chance of probabilistic allergen leakage. |
| **Pydantic + `_sanitize_bounds` Guardrail** | Raw JSON parsing / trusting LLM output | Enforces strict schema types via native `json_schema`, then deterministically normalizes casing, strips hallucinated ingredient names, and drops inverted bounds ($\min > \max$). |
| **Hybrid Cloud / Local LLM Routing** | Hardcoding a single cloud API or local Ollama | Uses Google Gemini 3.8 Flash when `GEMINI_API_KEY` is configured (Streamlit Secrets or env var) and automatically falls back to zero-cost local `ChatOllama` (`llama3.2`) for offline development. |
| **Self-Healing SQLite Bootstrap** | Committing binary `.db` files to Git | `app.py` detects missing database files on fresh clones or ephemeral cloud containers and auto-builds `data/formulation_engine.db` via `setup_db.py`. |

---

## Automated Verification

Unit tests in `tests/test_engine.py` stay strictly deterministic (no external LLM/network calls) so they execute in under 2 seconds in any CI environment.

| Test Case | Invariant Verified |
| :--- | :--- |
| `test_sql_allergen_excludes_soy` | SQL `WHERE` filter completely excludes Soy-tagged ingredients before optimization. |
| `test_sanitize_bounds_blocks_bad_llm_outputs` | Normalizes whitespace/casing, drops hallucinated ingredients, and rejects inverted bounds (`0.8 > 0.2`). |
| `test_impossible_diaas_returns_infeasible` | Unsatisfiable targets (`min_diaas=1.5`) return a clean `Infeasible` status instead of crashing or hallucinating. |
| `test_min_cost_is_not_more_expensive_than_max_diaas` | Verifies objective monotonicity: cost-minimized serving cost $\le$ max-DIAAS serving cost. |
| `test_scoop_percentage_sum_to_100` | Physical powder share percentages sum to `100.0%` ($\pm 0.2\%$ rounding tolerance). |

---

## Project Structure

```text
diaas-protein-ml/
├── app.py                        # Streamlit UI (AI Parser + Manual Lab Controls + Plotly charts)
├── setup_db.py                   # SQLite database builder (15 plant protein sources)
├── src/
│   ├── agent_parser.py           # Pydantic schema, hybrid Gemini/Ollama router, bound sanitizer
│   └── optimize_formulation.py   # SQLite loader + SciPy HiGHS multi-objective LP solver
├── tests/
│   └── test_engine.py            # 5 deterministic boundary unit tests
├── assets/
│   └── dashboard_preview.png     # Live dashboard screenshot
├── pytest.ini                    # Pytest root pythonpath configuration
└── requirements.txt              # Slim production dependencies for Streamlit Cloud
```

---

## Local Setup & Quickstart

```bash
git clone [https://github.com/avinashtrivedix/diaas-protein-ml.git](https://github.com/avinashtrivedix/diaas-protein-ml.git)
cd diaas-protein-ml
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Build SQLite library & verify all 5 boundary tests
python setup_db.py
pytest -v

# 2. Launch dashboard
# Uses local Ollama (llama3.2) by default; export GEMINI_API_KEY to route via Gemini 3.8 Flash
streamlit run app.py
```

---

## Known Limitations & Future Work

* **Sensory & Functional Constraints:** Linear programming optimizes nutritional and cost targets only; real commercial formulation also requires solubility, viscosity, and flavor-masking bounds (currently handled via manual upper-share caps such as capping Hemp Seed at 20%).
* **Ingredient Scale & Batch Variance:** Reference values cover 15 standardized plant sources; scaling to 80+ USDA/FAO sources with stochastic uncertainty bounds would better capture real agricultural lot-to-lot amino acid variance.