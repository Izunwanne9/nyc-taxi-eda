"""Builds and executes nyc_taxi_eda.ipynb so outputs render on GitHub."""
import nbformat as nbf
from nbclient import NotebookClient

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# NYC Taxi Trips: Exploratory Data Analysis
**Author:** Hero Izunwanne

**Data:** 6,433 NYC yellow and green taxi trips from March 2019 (a sample of NYC TLC trip records, distributed in the open [seaborn-data](https://github.com/mwaskom/seaborn-data) repository).

**Questions**
1. How clean is the data, and what needs fixing before analysis?
2. What drives fares, and how well does distance alone explain them?
3. How do tipping patterns differ by payment type, and what does that reveal about the data itself?
4. When and where are trips concentrated (hour, weekday, borough)?
5. How do yellow and green taxis differ?"""),
code("""import pandas as pd, numpy as np, matplotlib.pyplot as plt, seaborn as sns
from scipy import stats
sns.set_theme(style="whitegrid"); plt.rcParams["figure.dpi"] = 110
df = pd.read_csv("data/taxis.csv", parse_dates=["pickup", "dropoff"])
print(df.shape); df.head()"""),
md("## 1. Data quality audit"),
code("""audit = pd.DataFrame({
    "dtype": df.dtypes.astype(str),
    "missing": df.isna().sum(),
    "missing_pct": (df.isna().mean() * 100).round(2),
    "n_unique": df.nunique(),
})
audit"""),
code("""df["duration_min"] = (df["dropoff"] - df["pickup"]).dt.total_seconds() / 60
checks = {
    "duplicate rows": df.duplicated().sum(),
    "zero-distance trips": (df["distance"] == 0).sum(),
    "zero-passenger trips": (df["passengers"] == 0).sum(),
    "non-positive duration": (df["duration_min"] <= 0).sum(),
    "trips > 3 hours": (df["duration_min"] > 180).sum(),
    "total != fare+tip+tolls (>$1.50 gap)": ((df["total"] - df[["fare","tip","tolls"]].sum(axis=1)) > 1.5).sum(),
    "missing payment type": df["payment"].isna().sum(),
}
pd.Series(checks, name="rows")"""),
md("""**Cleaning decisions**
- Drop trips with zero distance or non-positive duration. These are meter errors or cancelled trips, and they would distort per-mile and speed metrics.
- Drop trips with implausible average speeds (over 60 mph within NYC).
- Keep zero-passenger trips. The driver-entered passenger count is known to be unreliable, but the trip itself is valid.
- Keep the `total > fare + tip + tolls` rows. The gap is the MTA tax, surcharges and improvement fees, which are not separate columns here.
- Fill missing zones and boroughs with "Unknown" rather than dropping trips that have valid fares."""),
code("""clean = df[(df["distance"] > 0) & (df["duration_min"] > 0)].copy()
clean["speed_mph"] = clean["distance"] / (clean["duration_min"] / 60)
clean = clean[clean["speed_mph"] <= 60]
for c in ["pickup_zone", "dropoff_zone", "pickup_borough", "dropoff_borough", "payment"]:
    clean[c] = clean[c].fillna("Unknown")
clean["hour"] = clean["pickup"].dt.hour
clean["weekday"] = clean["pickup"].dt.day_name()
clean["fare_per_mile"] = clean["fare"] / clean["distance"]
clean["tip_pct"] = 100 * clean["tip"] / clean["fare"]
print(f"Kept {len(clean):,} of {len(df):,} trips ({100*len(clean)/len(df):.1f}%)")
clean[["distance","duration_min","speed_mph","fare","tip","total","fare_per_mile"]].describe().round(2)"""),
md("## 2. What drives the fare?"),
code("""fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
sns.histplot(clean["distance"], bins=60, ax=axes[0]); axes[0].set_title("Trip distance (miles)")
axes[0].axvline(clean["distance"].median(), color="r", ls="--", label=f"median {clean['distance'].median():.2f} mi"); axes[0].legend()
sns.scatterplot(data=clean, x="distance", y="fare", hue="color", alpha=0.35, s=12, ax=axes[1])
axes[1].set_title("Fare vs distance"); plt.tight_layout(); plt.savefig("figures/fare_vs_distance.png"); plt.show()"""),
code("""lr = stats.linregress(clean["distance"], clean["fare"])
lr_t = stats.linregress(clean[["distance","duration_min"]].assign(c=1)["distance"], clean["fare"])
X = np.column_stack([np.ones(len(clean)), clean["distance"], clean["duration_min"]])
beta, *_ = np.linalg.lstsq(X, clean["fare"], rcond=None)
pred = X @ beta; r2_multi = 1 - ((clean["fare"] - pred)**2).sum() / ((clean["fare"] - clean["fare"].mean())**2).sum()
print(f"fare ≈ ${lr.intercept:.2f} + ${lr.slope:.2f} × miles      R² = {lr.rvalue**2:.3f}")
print(f"fare ≈ ${beta[0]:.2f} + ${beta[1]:.2f} × miles + ${beta[2]:.2f} × minutes   R² = {r2_multi:.3f}")"""),
md("""Distance alone explains most of the fare variation. Adding trip duration improves the fit, which matches how NYC meters charge for both distance and slow-moving or waiting time. The horizontal band at exactly $52 is the JFK–Manhattan flat fare (126 trips, nearly all to or from JFK)."""),
md("## 3. Tipping and a data-collection gotcha"),
code("""tip_by_pay = clean.groupby("payment").agg(trips=("tip","size"), avg_tip=("tip","mean"),
    pct_zero_tip=("tip", lambda s: 100*(s == 0).mean()), median_tip_pct=("tip_pct","median")).round(2)
tip_by_pay"""),
code("""card = clean[clean["payment"] == "credit card"]
fig, ax = plt.subplots(figsize=(9, 4))
sns.histplot(card["tip_pct"].clip(upper=50), bins=50, ax=ax)
ax.set_title("Tip as % of fare, credit-card trips (clipped at 50%)"); ax.set_xlabel("tip %")
plt.tight_layout(); plt.savefig("figures/tip_pct_card.png"); plt.show()
print(f"Card trips: median tip {card['tip_pct'].median():.1f}% of fare; {100*(card['tip']==0).mean():.1f}% of card trips have no tip")"""),
md("""**Key insight:** cash trips show almost no tips. That isn't because cash riders don't tip. Cash tips are simply **not recorded** by the meter. Any "average tip" metric computed across all trips would be biased downward, so tip analysis should be restricted to card payments. Card tips cluster between roughly 23% and 29% of the base fare. That is consistent with riders tapping the in-cab preset buttons, which are calculated on the total including surcharges, not on the fare alone."""),
md("## 4. When and where"),
code("""fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
clean.groupby("hour").size().plot(ax=axes[0], marker="o"); axes[0].set_title("Trips by pickup hour"); axes[0].set_ylabel("trips")
order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
clean["weekday"].value_counts().reindex(order).plot.bar(ax=axes[1], color="#2E6F9E"); axes[1].set_title("Trips by weekday")
plt.tight_layout(); plt.savefig("figures/time_patterns.png"); plt.show()"""),
code("""flows = pd.crosstab(clean["pickup_borough"], clean["dropoff_borough"], normalize="all").mul(100).round(1)
plt.figure(figsize=(8, 5.5)); sns.heatmap(flows, annot=True, fmt=".1f", cmap="Blues", cbar_kws={"label": "% of trips"})
plt.title("Pickup → drop-off borough (% of all trips)"); plt.tight_layout(); plt.savefig("figures/borough_flows.png"); plt.show()"""),
code("""clean["pickup_zone"].value_counts().head(10).rename("trips").to_frame()"""),
code("""airport = clean["pickup_zone"].str.contains("Airport") | clean["dropoff_zone"].str.contains("Airport")
pd.DataFrame({"airport": clean[airport][["distance","fare","tip","total"]].mean(),
              "non-airport": clean[~airport][["distance","fare","tip","total"]].mean()}).round(2).T.assign(
    share_of_trips_pct=[round(100*airport.mean(),1), round(100*(~airport).mean(),1)])"""),
md("## 5. Yellow vs green taxis"),
code("""comp = clean.groupby("color").agg(trips=("fare","size"), median_distance=("distance","median"),
    median_fare=("fare","median"), median_speed=("speed_mph","median"),
    manhattan_pickup_pct=("pickup_borough", lambda s: 100*(s=="Manhattan").mean()),
    card_pct=("payment", lambda s: 100*(s=="credit card").mean())).round(2)
comp"""),
code("""y = clean.loc[clean.color=="yellow","fare_per_mile"]; g = clean.loc[clean.color=="green","fare_per_mile"]
u = stats.mannwhitneyu(y, g)
print(f"Median fare/mile — yellow ${y.median():.2f}, green ${g.median():.2f}; Mann-Whitney p = {u.pvalue:.2e}")"""),
md("""Green taxis can only pick up street hails outside central Manhattan, and the data reflects that: just 31% of green pickups are in Manhattan (mostly the northern part), compared with 92% for yellow cabs. Green trips are slightly longer and faster, and cost less per mile ($5.00 vs $5.50, p < 0.001). Yellow cabs serve short, congested Manhattan trips where the time component of the fare matters more."""),
md("""## Summary
| Question | Finding |
|---|---|
| Data quality | ~1% of trips removed (zero distance, bad timestamps, impossible speeds). Missing zones filled rather than dropped. |
| Fare drivers | Distance alone gives R² = 0.92, and adding duration lifts it to 0.95 (≈ $2.08/mile + $0.29/minute). JFK $52 flat fares form a visible band. |
| Tipping | Cash tips aren't recorded (100% show $0), so tip analysis must use card trips only. Card median tip is 25.6% of fare. |
| Demand | Evening peak around 6–7 pm and a low around 5 am. Friday is the busiest day and Monday the quietest. 76% of trips start and end in Manhattan. |
| Yellow vs green | Green: 31% Manhattan pickups, slightly longer and faster trips, cheaper per mile. Yellow: 92% Manhattan, short congested trips. |

**Next steps:** model fares with time-of-day and airport flags, and analyse a full month of TLC data to confirm these sample patterns."""),
]

nb = nbf.v4.new_notebook(); nb.cells = cells
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
NotebookClient(nb, timeout=180, kernel_name="python3", resources={"metadata": {"path": "."}}).execute()
nbf.write(nb, "nyc_taxi_eda.ipynb")
print("notebook executed")
