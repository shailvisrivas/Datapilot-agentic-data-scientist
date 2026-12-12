import seaborn as sns

df = sns.load_dataset("titanic")
df.to_csv("data/titanic.csv", index=False)
print("Saved", df.shape)