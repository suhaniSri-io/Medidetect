import random
from pathlib import Path
import pandas as pd
import sys

sys.path.insert(0, "model")
import train_model as tm  # reuses your existing 140 rows

random.seed(42)
OUT = Path("data/training_data_expanded.csv")
TARGET_PER_DISEASE = 100
SYMPTOMS = tm.ALL_SYMPTOMS

# Typical symptoms for each disease (based on common clinical descriptions)
PROFILES = {
    "common cold": {
        "primary": ["cough", "runny_nose", "sore_throat"],
        "secondary": ["fever", "headache", "fatigue", "sneezing"],
    },
    "viral fever": {
        "primary": ["fever", "body_pain", "headache", "chills"],
        "secondary": ["fatigue", "nausea", "vomiting", "muscle_pain", "joint_pain", "weakness"],
    },
    "pneumonia": {
        "primary": ["cough", "shortness_of_breath", "chest_pain", "fever"],
        "secondary": ["fatigue", "chills", "body_pain", "weakness"],
    },
    "asthma": {
        "primary": ["wheezing", "shortness_of_breath", "cough", "chest_pain"],
        "secondary": ["fatigue"],
    },
    "heart disease": {
        "primary": ["chest_pain", "shortness_of_breath", "dizziness"],
        "secondary": ["fatigue", "nausea", "weakness", "body_pain"],
    },
    "diabetes": {
        "primary": ["fatigue", "dizziness", "weakness"],
        "secondary": ["nausea", "loss_of_appetite", "headache", "body_pain"],
    },
    "allergic rhinitis": {
        "primary": ["sneezing", "runny_nose"],
        "secondary": ["headache", "fatigue", "cough", "sore_throat"],
    },
}


def sample_row(profile):
    """Create one symptom pattern from the disease profile."""
    while True:
        row = {}
        for s in SYMPTOMS:
            if s in profile["primary"]:
                p = 0.75
            elif s in profile["secondary"]:
                p = 0.35
            else:
                p = 0.05
            row[s] = int(random.random() < p)
        if sum(row.values()) >= 2:  # avoid rows with a single symptom
            return row


def main():
    X, y = tm.build_training_data()
    original = X.copy()
    original["disease"] = y
    original["source"] = "original"

    frames = [original]
    for disease, profile in PROFILES.items():
        existing = original[original["disease"] == disease]
        need = max(0, TARGET_PER_DISEASE - len(existing))
        seen = {tuple(r) for r in existing[SYMPTOMS].values}
        new_rows, tries = [], 0

        while len(new_rows) < need and tries < 50000:
            tries += 1
            row = sample_row(profile)
            key = tuple(row[s] for s in SYMPTOMS)
            if key in seen:
                continue
            seen.add(key)
            row["disease"] = disease
            row["source"] = "generated"
            new_rows.append(row)

        frames.append(pd.DataFrame(new_rows))

    df = pd.concat(frames, ignore_index=True)

    # Remove any symptom pattern that appears under two different diseases
    key = df[SYMPTOMS].astype(str).agg("".join, axis=1)
    is_generated = df["source"] == "generated"
    original_keys = set(key[df["source"] == "original"])
    clash_with_original = key.isin(original_keys) & is_generated
    clash_within = key.duplicated(keep=False) & is_generated
    before = len(df)
    df = df[~(clash_with_original | clash_within)]
    print(f"Removed {before - len(df)} generated rows that clashed")
    df.to_csv(OUT, index=False)
    print(f"Saved {len(df)} rows to {OUT}")
    print(df["disease"].value_counts())
    print(df["source"].value_counts())


if __name__ == "__main__":
    main()