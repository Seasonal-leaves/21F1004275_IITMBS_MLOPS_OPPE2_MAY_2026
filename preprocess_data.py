import pandas as pd

# Load the original dataset
df = pd.read_csv("data/data.csv")

print("Original shape:", df.shape)
print("\nMissing values before cleaning:")
print(df.isnull().sum())

# Match the preprocessing used in the original training notebook
df["gender"] = pd.factorize(df["gender"])[0]

# Remove rows containing missing values
cleaned_df = df.dropna()

# Save the cleaned dataset as a reproducible artifact
cleaned_df.to_csv("cleaned_data.csv", index=False)

print("\nCleaned shape:", cleaned_df.shape)
print("\nMissing values after cleaning:")
print(cleaned_df.isnull().sum().sum())

print("\nSaved: cleaned_data.csv")
