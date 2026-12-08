import pandas as pd
import numpy as np

train = pd.read_csv("train-test.csv")
val = pd.read_csv("validation.csv")

for name, df in [("train", train), ("validation", val)]:
    print(f"\n===== {name} =====")
    print("shape:", df.shape)
    print(df.dtypes)

    # nulls
    print("\nnull counts:\n", df.isna().sum()[df.isna().sum() > 0])

    # duplicates
    print("\nfull-row duplicates:", df.duplicated().sum())
    if "load_id" in df:
        print("duplicate load_id:", df["load_id"].duplicated().sum())
    feat_cols = [c for c in df.columns if c not in ("load_id", "posted_rate")]
    print("duplicate feature rows:", df.duplicated(subset=feat_cols).sum())

    # dates
    d = pd.to_datetime(df["date"], errors="coerce")
    print("\nunparseable dates:", d.isna().sum())
    print("date range:", d.min(), "to", d.max())
    print("raw date samples:", df["date"].sample(5, random_state=0).tolist())

    # numeric sanity
    for col in ["distance", "weight", "market_index", "quote_signal"]:
        if col in df:
            s = pd.to_numeric(df[col], errors="coerce")
            print(f"\n{col}: non-numeric={s.isna().sum() - df[col].isna().sum()}, "
                  f"negative={(s < 0).sum()}, zero={(s == 0).sum()}")
            print(s.describe())

    # categoricals
    for col in ["pickup", "delivery", "equipment"]:
        print(f"\n{col} unique values ({df[col].nunique()}):")
        print(df[col].value_counts(dropna=False).head(15))

# target
print("\nposted_rate:\n", train["posted_rate"].describe())
print("non-positive rates:", (train["posted_rate"] <= 0).sum())

# train vs validation overlap
print("\nvalidation pickups not in train:",
      set(val["pickup"]) - set(train["pickup"]))
print("validation equipment not in train:",
      set(val["equipment"]) - set(train["equipment"]))

train["date"] = pd.to_datetime(train["date"])
val["date"] = pd.to_datetime(val["date"])
train["rpm"] = train["posted_rate"] / train["distance"]
train["month"] = train["date"].dt.to_period("M")

# monthly trend of rate and market signals
print(train.groupby("month")[["posted_rate", "rpm", "market_index", "quote_signal"]].mean())
print(val.groupby(val["date"].dt.to_period("M"))[["market_index", "quote_signal"]].mean())

# how strongly do signals drive the rate?
train["w"] = train["weight"].abs()
print(train[["posted_rate", "rpm", "distance", "w", "market_index", "quote_signal"]].corr()["rpm"])

# unseen cities: delivery too, and share of validation rows affected
unseen_p = set(val.pickup) - set(train.pickup)
unseen_d = set(val.delivery) - set(train.delivery)
print("unseen delivery:", unseen_d)
print("val rows touching unseen city:",
      (val.pickup.isin(unseen_p) | val.delivery.isin(unseen_d)).mean())

# does negative weight look like a sign flip?
print(train.assign(neg=train.weight < 0).groupby("neg")[["rpm", "distance"]].mean())

# distance sanity and coordinate consistency
print(train.groupby("pickup")[["pickup_lat", "pickup_lon"]].nunique().query("pickup_lat>1 or pickup_lon>1"))

# top outliers
print(train.nlargest(10, "posted_rate")[["distance", "equipment", "weight", "posted_rate", "rpm"]])

import numpy as np
train["w"] = train["weight"].abs()

# 1. rate per mile by equipment and the distribution tails
print(train.groupby("equipment")["rpm"].describe())
print(train["rpm"].quantile([.01, .05, .5, .95, .99, .999]))

# 2. are high-rpm loads concentrated on certain cities or lanes?
hi = train[train["rpm"] > train["rpm"].quantile(0.995)]
print(hi["pickup"].value_counts().head(8))
print(hi["delivery"].value_counts().head(8))
print(hi["equipment"].value_counts())
print(hi["date"].dt.to_period("M").value_counts().sort_index())

# 3. distance vs haversine, plus delivery coordinates
def haversine(lat1, lon1, lat2, lon2):
    R = 3958.8
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2-p1)/2)**2 + np.cos(p1)*np.cos(p2)*np.sin(np.radians(lon2-lon1)/2)**2
    return 2*R*np.arcsin(np.sqrt(a))
train["geo"] = haversine(train.pickup_lat, train.pickup_lon, train.delivery_lat, train.delivery_lon)
print((train["distance"]/train["geo"]).describe())
print(train.groupby("delivery")[["delivery_lat","delivery_lon"]].nunique().query("delivery_lat>1 or delivery_lon>1"))

# 4. does the signal relationship depend on equipment, in log space?
train["lrpm"] = np.log(train["rpm"])
print(train.groupby("equipment")[["lrpm","market_index","quote_signal","w","distance"]].corr()["lrpm"])

# 1. how many extreme rows, and is there a clean gap?
print((train.rpm > 4).sum(), (train.rpm > 5).sum(), (train.rpm > 8).sum())
print(np.histogram(train.rpm, bins=[0,1.5,2,2.5,3,3.5,4,5,6,8,10,15]))

# 2. bad distance rows, and do they overlap with the rate outliers?
train["ratio"] = train.distance / train.geo
bad = train.ratio > 1.4
print("ratio>1.4:", bad.sum(), "| ratio<1.1:", (train.ratio < 1.1).sum())
print(train.loc[bad, ["pickup","delivery","distance","geo","rpm"]].head(10))
print("overlap with rpm>4:", (bad & (train.rpm > 4)).sum())

# 3. are market_index / quote_signal daily values (same for all loads on a date)?
print(train.groupby("date")["market_index"].nunique().describe())
print(train.groupby("date")["quote_signal"].nunique().describe())

# 4. weekday and day-of-month effects (outliers removed)
core = train[train.rpm < 4]
print(core.groupby(core.date.dt.dayofweek)["rpm"].mean())
print(core.groupby(core.date.dt.day)["rpm"].mean().round(3).to_string())

train["grp"] = np.select([train.rpm > 4, train.rpm < 1.5], ["high", "low"], "normal")
print(train.groupby("grp").size())

# do the outlier groups look different on any feature?
print(train.groupby("grp")[["distance", "w", "market_index", "quote_signal"]].describe().T.to_string())
print(train.groupby("grp")["equipment"].value_counts(normalize=True).unstack())

# quote_signal tails: train groups vs validation
print(train.groupby("grp")["quote_signal"].quantile([.01, .5, .99]).unstack())
print(val["quote_signal"].quantile([.001, .01, .5, .99, .999]))

# the low group: what are they?
print(train[train.grp == "low"][["pickup", "delivery", "distance", "equipment", "posted_rate", "rpm"]].describe())

# the really weird distance ratios
print((train.ratio > 2).sum())
print(train[train.ratio > 2][["pickup", "delivery", "distance", "geo", "rpm"]].head(10))