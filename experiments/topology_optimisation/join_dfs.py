import pandas as pd


results_1 = {
    "meta": [0, 1, 2, 3],
    "target_vf": [0.2, 0.3, 0.1, 0.4],
}

results_2 = {
    "std": [4, 5, 6, 7],
    "target_vf": [0.1, 0.2, 0.3, 0.4],
}

df1 = pd.DataFrame(results_1)
df2 = pd.DataFrame(results_2)

# Merge the two dataframes by matching the target_vf column
df = pd.merge(df1, df2, on="target_vf", how="inner")
# print(df)

 
