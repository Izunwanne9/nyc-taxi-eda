# NYC Taxi Trips: Exploratory Data Analysis

An exploratory analysis of **6,433 real NYC yellow and green taxi trips** (March 2019, a sample of NYC TLC trip records distributed in the open [seaborn-data](https://github.com/mwaskom/seaborn-data) repository). The notebook moves from a data quality audit and cleaning decisions to fare modelling, tipping behaviour, demand patterns and a yellow-vs-green comparison.

**Open the notebook:** [`nyc_taxi_eda.ipynb`](nyc_taxi_eda.ipynb). It is fully executed, so it renders on GitHub.

## Findings
| Question | Finding |
|---|---|
| Data quality | 99% of trips kept. Removed zero-distance trips, bad timestamps and impossible speeds (over 60 mph). Missing zones and payment types were filled rather than dropped. |
| What drives the fare? | Distance alone explains 92% of fare variance. Adding duration lifts R² to 0.95 (≈ $2.08 per mile + $0.29 per minute). The $52 JFK flat fare shows up as a distinct band. |
| Tipping | **Cash tips are never recorded** (every cash trip shows $0), so tip metrics must use card trips only. Card median tip is 25.6% of fare. |
| Demand | Peak 6–7 pm, low around 5 am. Friday is busiest and Monday quietest. 76% of trips are Manhattan → Manhattan. |
| Yellow vs green | 31% of green pickups are in Manhattan vs 92% for yellow. Green trips are slightly longer and faster, and cheaper per mile ($5.00 vs $5.50, Mann–Whitney p < 0.001). |

| | |
|---|---|
| ![Fare](figures/fare_vs_distance.png) | ![Tips](figures/tip_pct_card.png) |
| ![Time](figures/time_patterns.png) | ![Flows](figures/borough_flows.png) |

## Why it matters
The tipping result is a good example of reading data critically. A naive "average tip by payment type" chart would suggest cash riders never tip, when the real explanation is how the data is collected. Checking how a dataset is generated before drawing conclusions is a core analyst habit.

## How to run
```bash
pip install -r requirements.txt
jupyter notebook nyc_taxi_eda.ipynb
# or rebuild and re-execute from source:
python build_notebook.py
```

## Skills demonstrated
Data profiling and cleaning decisions · pandas feature engineering · visualisation (matplotlib, seaborn) · linear regression · non-parametric testing · critical interpretation of data-collection bias · clear communication of findings

---
**Hero Izunwanne**, Data Analyst & BI Specialist · [LinkedIn](https://linkedin.com/in/hero-izunwanne-97a496332)
