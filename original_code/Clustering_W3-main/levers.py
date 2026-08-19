import pandas as pd

# set the path to model_doc.csv
MODEL_DOC_PATH = r"C:\Users\ASUS\Desktop\world3_stage1_full\model_doc.csv"

df = pd.read_csv(MODEL_DOC_PATH)

# Normalize column names
df.columns = [c.strip() for c in df.columns]


def classify(row):
    t = str(row["Type"]).strip()
    st = str(row["Subtype"]).strip()

    if t == "Constant" and st == "Normal":
        return "SAFE (adjustable)"

    if t == "Auxiliary" and st == "Normal":
        return "RISKY (not recommended)"

    return "DO NOT TOUCH (breaks the model)"


df["CALIBRATION_STATUS"] = df.apply(classify, axis=1)

# Summary
print("\nSUMMARY:")
print(df["CALIBRATION_STATUS"].value_counts())

# Separate lists
safe = df[df["CALIBRATION_STATUS"].str.contains("SAFE")]
risky = df[df["CALIBRATION_STATUS"].str.contains("RISKY")]
danger = df[df["CALIBRATION_STATUS"].str.contains("DO NOT TOUCH")]

# Save
safe.to_csv("playable_SAFE.csv", index=False)
risky.to_csv("playable_RISKY.csv", index=False)
danger.to_csv("playable_DO_NOT_TOUCH.csv", index=False)

print("\nFiles written:")
print(" - playable_SAFE.csv")
print(" - playable_RISKY.csv")
print(" - playable_DO_NOT_TOUCH.csv")
