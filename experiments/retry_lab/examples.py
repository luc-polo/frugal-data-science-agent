"""A single unrelated worked example for each kind of data operation."""


LINEAR = (
    "Predict the cost of parcel 42 using weight and distance. Fit OLS with an intercept "
    "on training rows from 2020 or later. Round to two decimals. "
    "Fields are parcel id pid, year yr, weight kg, distance km and cost fee.",
    """from sklearn.linear_model import LinearRegression
d = tables['train.csv']
t = tables['test.csv']
x = ['kg', 'km']
d = d[d['yr'] >= 2020].dropna(subset=x + ['fee'])
m = LinearRegression().fit(d[x], d['fee'])
RESULT = round(float(m.predict(t.loc[t['pid'] == 42, x])[0]), 2)""",
)

LOGISTIC = (
    "Fit unregularized logistic regression of late arrival (Y = 1, N = 0) on parcel weight "
    "and distance using 2018 and earlier. Count predicted probabilities >= 0.6 on test. "
    "Fields are year yr, weight kg, distance km and late arrival delayed.",
    """from sklearn.linear_model import LogisticRegression
d = tables['train.csv']
t = tables['test.csv']
x = ['kg', 'km']
d = d[d['yr'] <= 2018].dropna(subset=x + ['delayed'])
y = d['delayed'].eq('Y').astype(int)
m = LogisticRegression(penalty=None, max_iter=1500, tol=1e-9).fit(d[x], y)
p = m.predict_proba(t[x])[:, 1]
RESULT = int((p >= 0.6).sum())""",
)

JOIN = (
    "Find mean weight of parcels from depots with a capacity of at least 500. "
    "parcels.csv has weight kg and depot key dep. depots.csv has depot id id and capacity cap.",
    """df = tables['parcels.csv'].merge(tables['depots.csv'], left_on='dep', right_on='id')
RESULT = round(float(df.loc[df['cap'] >= 500, 'kg'].mean()), 2)""",
)

SINGLE = (
    "Mean cost per kilogram rounded to two decimals. parcels.csv has cost fee and weight kg.",
    """df = tables['parcels.csv']
RESULT = round(float((df['fee'] / df['kg']).mean()), 2)""",
)


def example_prompt(objective, route, schema, error, prefix):
    if route == "fit":
        example = LOGISTIC if "logistic" in objective.lower() else LINEAR
        hint = ("Target appears only in train.csv. Use only requested predictors. "
                "For a coefficient use m.coef_.ravel()[x.index(column)], "
                "for R² use m.score on the same training rows.")
    else:
        example = JOIN if ".merge(" in prefix else SINGLE
        hint = f"Start with {prefix}" if prefix else "Use the given tables directly."
    return [
        {"role": "system", "content": (
            "Return only short Python. Follow the style of the example. "
            "tables already holds cleaned pandas DataFrames. All file parsing, units, "
            "missing markers, requested deduplication and join key normalization are handled. "
            "No read_csv. End with a single number in RESULT."
        )},
        {"role": "user", "content": example[0]},
        {"role": "assistant", "content": example[1]},
        {"role": "user", "content": (
            f"Previous error: {error}\nAvailable fields:\n{schema}\n"
            f"\n{objective}\n{hint}\nReturn code only."
        )},
    ]
