# ╔══════════════════════════════════════════════════════════════════╗
# ║   Hostel Roommate Compatibility — Preprocessing Pipeline         ║
# ║                                                                  ║
# ║   Stages:                                                        ║
# ║     1  Load & clean                                              ║
# ║     2  Missing value handling                                    ║
# ║     3  Encoding (ordinal + one-hot)                              ║
# ║     4  Normalisation (MinMaxScaler)                              ║
# ║     5  Custom compatibility matrices (food, smoking)             ║
# ║     6  Compatibility scoring function (gender-split weights)     ║
# ║     7  PCA (separate per gender)                                 ║
# ║     8  KMeans clustering (separate per gender)                   ║
# ║                                                                  ║
# ║   Run independently. No dependency on eda.py.                    ║
# ╚══════════════════════════════════════════════════════════════════╝

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder, MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# ── Config ───────────────────────────────────────────────────────────
DATA_PATH = r"/Users/kirtinagori/Downloads/roommate-ml/Final Hostel Roommate Compatibility Profile (Responses) - Form Responses 1 (2).csv"

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# STAGE 1 — Load & Clean
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

df_raw = pd.read_csv(DATA_PATH)
df_raw = df_raw[df_raw["Timestamp"].notna() & (df_raw["Timestamp"] != "")].copy()
df_raw = df_raw.reset_index(drop=True)

df_raw.columns = [
    "timestamp", "gender", "sleep_time", "wake_time", "late_return",
    "cleanliness", "evening_pref", "guest_leaves", "convo_level",
    "study_env", "music_bother", "food_pref", "nonveg_sensitivity",
    "smoke_drink", "conflict_style", "sharing", "temp_pref",
    "light_pref", "dealbreaker1", "dealbreaker2", "dealbreaker3",
    "optional_notes",
]
df_raw = df_raw.drop(columns=["timestamp", "optional_notes"])

# Canonical Jain spelling — must match eda.py exactly
JAIN_VARIANTS = [
    "Jain(no root vegetable)", "Jain (no root vegetable)", "Jain(no root vegetables)",
]
df_raw["food_pref"] = df_raw["food_pref"].replace(JAIN_VARIANTS, "Jain (no root vegetables)")

# music_bother: extract digit from string format "4 - Very bothered"
if df_raw["music_bother"].dtype == object:
    df_raw["music_bother"] = (
        df_raw["music_bother"].str.extract(r"(\d)")[0]
        .astype(float).astype("Int64")
    )

df_raw["convo_level"]  = pd.to_numeric(df_raw["convo_level"],  errors="coerce")
df_raw["music_bother"] = pd.to_numeric(df_raw["music_bother"], errors="coerce")

print(f"Loaded {len(df_raw)} responses, {df_raw.shape[1]} columns")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# STAGE 2 — Missing Value Handling
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

df = df_raw.copy()

# Categorical columns: mode fill
CAT_COLS = [
    "sleep_time", "wake_time", "late_return", "cleanliness", "evening_pref",
    "guest_leaves", "study_env", "food_pref", "nonveg_sensitivity",
    "smoke_drink", "conflict_style", "sharing", "temp_pref", "light_pref",
]
for col in CAT_COLS:
    mode = df[col].mode()
    if not mode.empty and df[col].isna().any():
        n_filled = df[col].isna().sum()
        df[col] = df[col].fillna(mode[0])
        print(f"  {col}: filled {n_filled} missing with mode '{mode[0]}'")

# Numeric columns: median fill
for col in ["convo_level", "music_bother"]:
    median = df[col].median()
    if df[col].isna().any():
        n_filled = df[col].isna().sum()
        df[col] = df[col].fillna(median)
        print(f"  {col}: filled {n_filled} missing with median {median:.2f}")

# Dealbreaker slots: 'None' string so they don't interfere with valid option matching
for col in ["dealbreaker1", "dealbreaker2", "dealbreaker3"]:
    df[col] = df[col].fillna("None")

# Gender: mode fill — needed so every student enters the pipeline.
# The mode-filled rows are flagged so gender-split analysis can exclude them.
gender_mode = df["gender"].mode()[0]
df["gender_imputed"] = df["gender"].isna()
df["gender"] = df["gender"].fillna(gender_mode)
n_gender_filled = df["gender_imputed"].sum()
if n_gender_filled > 0:
    print(f"  gender: filled {n_gender_filled} missing with mode '{gender_mode}' "
          f"(flagged in 'gender_imputed' column)")

# Verify no NaNs remain in feature columns
remaining = df[CAT_COLS + ["convo_level", "music_bother", "gender"]].isnull().sum()
assert remaining.sum() == 0, f"NaNs remain: {remaining[remaining > 0]}"
print("✅ Missing values handled — no NaNs in feature columns")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# STAGE 3 — Encoding
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#
# Ordinal: columns with a natural order — encoded as rank integers.
# One-hot: columns where order is arbitrary (gender, food_pref, study_env).
# Dealbreakers: binary flag per valid option.
# Numeric: convo_level, music_bother — kept as-is.

ORDINAL_COLS_ORDERS = [
    ("sleep_time",    ["10 PM – 11:30 PM", "11:30 PM – 1 AM", "1 AM – 3 AM",
                       "After 3 AM", "Varies wildly day to day"]),
    ("wake_time",     ["Before 6 AM", "6 – 8 AM", "8 – 10 AM", "After 10 AM"]),
    ("cleanliness",   ["Daily", "Every 2–3 days", "Weekly",
                       "When it gets messy enough to bother me", "Rarely / Never"]),
    ("late_return",   ["I almost never return after 11 PM",
                       "Use phone torch, try to stay quiet",
                       "Stay out until I know roommate is awake",
                       "Turn on the main light and move normally"]),
    ("conflict_style",["I stay quiet to keep the peace",
                       "Dropped a hint but haven't addressed it directly",
                       "Had one direct conversation about it",
                       "Set a clear boundary and expect it to be respected",
                       "Involved a third person or authority"]),
    ("sharing",       ["Never — always ask first", "Only small things like a pen",
                       "Most daily-use items are fine", "Basically anything is fine"]),
    ("nonveg_sensitivity", ["Very — it's a dealbreaker", "I'd prefer it not happen",
                             "Doesn't bother me", "I eat non-veg myself"]),
    ("guest_leaves",  ["I don't bring friends", "10 PM", "Midnight", "2 AM or later"]),
    ("evening_pref",  ["Alone in the room — lights dim, silence",
                       "Low-key — one person, quiet chat or a show",
                       "Friends in the room, casual hangout",
                       "Out with people, barely in the room"]),
    ("light_pref",    ["Complete darkness — lights off by 10 PM",
                       "Dim lamp is fine, main light off",
                       "Main light on is okay if someone's working",
                       "I wear a sleep mask — doesn't matter"]),
    ("temp_pref",     ["Cool (Cooler/AC at 18–20°C)", "Comfortable (Cooler/Fan at 22–24°C)",
                       "Warm (fan, no AC or AC at 26°C+)", "No strong preference"]),
    ("smoke_drink",   ["I don't smoke/drink at all",
                       "I smoke/drink only outside / designated areas",
                       "I smoke/drink in presence of peers",
                       "I sometimes smoke/drink in the room",
                       "I smoke/drink regularly in shared spaces"]),
]

# food_pref and study_env are one-hot (no meaningful rank)
OHE_COLS = ["food_pref", "study_env", "gender"]

VALID_DEALBREAKERS = [
    "Smoking Habits", "Sleep Schedule", "Cleanliness",
    "Loud Noise / Music", "Frequent guests at night",
    "Lack of privacy", "Roommate avoids all conflict",
]

# ── Ordinal encoding ──────────────────────────────────────────────────
ordinal_encoder = OrdinalEncoder(
    categories=[order for _, order in ORDINAL_COLS_ORDERS],
    handle_unknown="use_encoded_value",
    unknown_value=-1,
)
ordinal_col_names = [col for col, _ in ORDINAL_COLS_ORDERS]
df_ordinal = pd.DataFrame(
    ordinal_encoder.fit_transform(df[ordinal_col_names]),
    columns=ordinal_col_names,
    index=df.index,
)

# ── One-hot encoding ──────────────────────────────────────────────────
ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
ohe_array = ohe.fit_transform(df[OHE_COLS])
ohe_col_names = ohe.get_feature_names_out(OHE_COLS).tolist()
df_ohe = pd.DataFrame(ohe_array, columns=ohe_col_names, index=df.index)

# ── Dealbreaker binary flags ──────────────────────────────────────────
db_flags = {}
for db in VALID_DEALBREAKERS:
    safe_name = "db_" + db.lower().replace(" ", "_").replace("/", "_")
    db_flags[safe_name] = (
        (df["dealbreaker1"] == db) |
        (df["dealbreaker2"] == db) |
        (df["dealbreaker3"] == db)
    ).astype(int)
df_dealbreakers = pd.DataFrame(db_flags, index=df.index)

# ── Numeric columns ───────────────────────────────────────────────────
df_numeric = df[["convo_level", "music_bother"]].copy().astype(float)

# ── Combine all encoded features ─────────────────────────────────────
df_encoded = pd.concat([df_ordinal, df_ohe, df_dealbreakers, df_numeric], axis=1)

print(f"Encoded shape: {df_encoded.shape}  "
      f"({len(ordinal_col_names)} ordinal, {len(ohe_col_names)} OHE, "
      f"{len(db_flags)} dealbreaker flags, 2 numeric)")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# STAGE 4 — Normalisation
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#
# MinMaxScaler applied to ordinal + numeric columns only.
# OHE and dealbreaker binary columns are already in [0, 1] — do not scale.

SCALE_COLS  = ordinal_col_names + ["convo_level", "music_bother"]
NOSCALE_COLS = ohe_col_names + list(db_flags.keys())

scaler   = MinMaxScaler()
scaled   = scaler.fit_transform(df_encoded[SCALE_COLS])
df_scaled_part = pd.DataFrame(scaled, columns=SCALE_COLS, index=df.index)

df_final = pd.concat([df_scaled_part, df_encoded[NOSCALE_COLS]], axis=1)

# Verify all values in [0, 1]
assert df_final.min().min() >= 0.0, "Values below 0 after scaling"
assert df_final.max().max() <= 1.0, "Values above 1 after scaling"
print(f"Normalised shape: {df_final.shape}  — all values in [0.0, 1.0] ✅")

# Attach raw categorical columns for matrix lookups in Stage 6
df_final["food_pref_raw"]   = df["food_pref"].values
df_final["smoke_drink_raw"] = df["smoke_drink"].values
df_final["gender"]          = df["gender"].values
df_final["gender_imputed"]  = df["gender_imputed"].values
df_final["student_id"]      = df.index


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# STAGE 5 — Custom Compatibility Matrices
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#
# These replace ordinal distance for food and smoking because the domain
# incompatibility between categories is not captured by numeric distance.
# Vegan + Non-veg = 0.1 is a qualitative assessment, not |4 - 1| = 3.
#
# How they're used:
#   In total_compatibility() (Stage 6), instead of
#     1 - abs(encoded_A["food"] - encoded_B["food"])
#   we call:
#     get_food_score(raw_food_A, raw_food_B)
#
# Matrix is symmetric. Missing pairs return DEFAULT_SCORE = 0.5.

DEFAULT_SCORE = 0.5

FOOD_MATRIX = {
    ("Strictly vegetarian",     "Strictly vegetarian")    : 1.0,
    ("Strictly vegetarian",     "Jain (no root vegetables)"): 0.9,
    ("Strictly vegetarian",     "Vegan")                  : 0.85,
    ("Strictly vegetarian",     "Vegetarian + eggs")      : 0.7,
    ("Strictly vegetarian",     "No preference")          : 0.5,
    ("Strictly vegetarian",     "Non-vegetarian")         : 0.2,
    ("Jain (no root vegetables)","Jain (no root vegetables)"): 1.0,
    ("Jain (no root vegetables)","Vegan")                 : 0.8,
    ("Jain (no root vegetables)","Vegetarian + eggs")     : 0.6,
    ("Jain (no root vegetables)","No preference")         : 0.4,
    ("Jain (no root vegetables)","Non-vegetarian")        : 0.1,
    ("Vegan",                   "Vegan")                  : 1.0,
    ("Vegan",                   "Vegetarian + eggs")      : 0.6,
    ("Vegan",                   "No preference")          : 0.4,
    ("Vegan",                   "Non-vegetarian")         : 0.1,
    ("Vegetarian + eggs",       "Vegetarian + eggs")      : 1.0,
    ("Vegetarian + eggs",       "No preference")          : 0.7,
    ("Vegetarian + eggs",       "Non-vegetarian")         : 0.4,
    ("No preference",           "No preference")          : 1.0,
    ("No preference",           "Non-vegetarian")         : 0.9,
    ("Non-vegetarian",          "Non-vegetarian")         : 1.0,
}

SMOKE_MATRIX = {
    ("I don't smoke/drink at all",                  "I don't smoke/drink at all")                  : 1.0,
    ("I don't smoke/drink at all",                  "I smoke/drink only outside / designated areas"): 0.8,
    ("I don't smoke/drink at all",                  "I smoke/drink in presence of peers")           : 0.4,
    ("I don't smoke/drink at all",                  "I sometimes smoke/drink in the room")          : 0.1,
    ("I don't smoke/drink at all",                  "I smoke/drink regularly in shared spaces")     : 0.0,
    ("I smoke/drink only outside / designated areas","I smoke/drink only outside / designated areas"): 1.0,
    ("I smoke/drink only outside / designated areas","I smoke/drink in presence of peers")          : 0.7,
    ("I smoke/drink only outside / designated areas","I sometimes smoke/drink in the room")         : 0.3,
    ("I smoke/drink only outside / designated areas","I smoke/drink regularly in shared spaces")    : 0.1,
    ("I smoke/drink in presence of peers",          "I smoke/drink in presence of peers")           : 1.0,
    ("I smoke/drink in presence of peers",          "I sometimes smoke/drink in the room")          : 0.6,
    ("I smoke/drink in presence of peers",          "I smoke/drink regularly in shared spaces")     : 0.4,
    ("I sometimes smoke/drink in the room",         "I sometimes smoke/drink in the room")          : 1.0,
    ("I sometimes smoke/drink in the room",         "I smoke/drink regularly in shared spaces")     : 0.8,
    ("I smoke/drink regularly in shared spaces",    "I smoke/drink regularly in shared spaces")     : 1.0,
}

def get_matrix_score(matrix, val_a, val_b):
    """Symmetric lookup — tries both orderings, returns DEFAULT if missing."""
    score = matrix.get((val_a, val_b)) or matrix.get((val_b, val_a))
    return score if score is not None else DEFAULT_SCORE

def get_food_score(food_a, food_b):
    return get_matrix_score(FOOD_MATRIX, food_a, food_b)

def get_smoke_score(smoke_a, smoke_b):
    return get_matrix_score(SMOKE_MATRIX, smoke_a, smoke_b)

print("✅ Custom compatibility matrices defined")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# STAGE 6 — Compatibility Scoring Function
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#
# HOW WEIGHTS WERE DERIVED (from EDA inferences):
#
#   - Dealbreaker frequency (Cell 4):
#       Smoking Habits and Sleep Schedule dominate #1 slot →
#       sleep_time and smoke_drink get the highest weights.
#
#   - Correlation heatmap (Cell 7):
#       If sleep_time and evening_pref correlate strongly (|r|>0.3),
#       they capture the same trait — one is discounted.
#       evening_pref is kept but at a lower weight.
#
#   - Gender differences (Cell 4b):
#       Female students show stronger divergence on cleanliness and
#       conflict_style → female weights are higher on those axes.
#       Male students show stronger divergence on smoke_drink and
#       guest_leaves → male weights are higher on those.
#
#   - conflict_style (Cell 9 recommendation):
#       Not in original scoring. Added with weight 0.07 because
#       silent mismatch is flagged as high-risk in the EDA summary.
#
#   - nonveg_sensitivity:
#       Global weight is low (0.03). For veg/Jain/Vegan students,
#       this is handled by the food matrix (which already penalises
#       the Veg/NonVeg pair heavily). Keeping it as a small global
#       signal is intentional.
#
#   Weights normalised to sum to 1.0 per gender.
#
# SMOKING IS A HARD FILTER:
#   If smoke score = 0.0, the pair is incompatible regardless of
#   all other scores. total_compatibility() returns 0.0 immediately.
#
# FOOD IS THE FIRST CONSTRAINT:
#   food_score is computed via matrix (not ordinal distance).
#   A score < 0.2 (e.g. Vegan + Non-veg) hard-caps the total at 0.0.

# Weights derived from EDA — Female cohort
WEIGHTS_FEMALE = {
    "sleep_time"        : 0.18,
    "wake_time"         : 0.06,
    "cleanliness"       : 0.12,   # higher for female (EDA Cell 4b)
    "late_return"       : 0.05,
    "conflict_style"    : 0.10,   # higher for female (EDA Cell 9 + 4b)
    "sharing"           : 0.05,
    "nonveg_sensitivity": 0.03,
    "guest_leaves"      : 0.06,
    "evening_pref"      : 0.07,
    "light_pref"        : 0.05,
    "temp_pref"         : 0.04,
    "convo_level"       : 0.07,
    "music_bother"      : 0.05,
    "food"              : 0.07,   # uses matrix, not ordinal distance
}

# Weights derived from EDA — Male cohort
WEIGHTS_MALE = {
    "sleep_time"        : 0.20,
    "wake_time"         : 0.07,
    "cleanliness"       : 0.08,
    "late_return"       : 0.06,
    "conflict_style"    : 0.07,
    "sharing"           : 0.05,
    "nonveg_sensitivity": 0.03,
    "guest_leaves"      : 0.08,   # higher for male (EDA Cell 4b)
    "evening_pref"      : 0.08,
    "light_pref"        : 0.04,
    "temp_pref"         : 0.04,
    "convo_level"       : 0.06,
    "music_bother"      : 0.07,
    "food"              : 0.07,
}

# Verify weights sum to 1.0
for name, weights in [("Female", WEIGHTS_FEMALE), ("Male", WEIGHTS_MALE)]:
    total = round(sum(weights.values()), 4)
    assert abs(total - 1.0) < 1e-6, f"{name} weights sum to {total}, not 1.0"
print("✅ Weight sets validated (both sum to 1.0)")


def ordinal_sim(val_a, val_b, max_val):
    """Similarity between two ordinal values: 1 - normalised distance."""
    if pd.isna(val_a) or pd.isna(val_b) or max_val == 0:
        return 0.5
    return 1.0 - abs(val_a - val_b) / max_val


def total_compatibility(idx_a, idx_b):
    """
    Returns compatibility score [0.0, 1.0] between two students.

    Uses gender of student A to select the weight set.
    Hard filter: returns 0.0 if smoking is incompatible or food score < 0.2.

    Parameters:
        idx_a, idx_b : integer row indices into df_final
    """
    a = df_final.iloc[idx_a]
    b = df_final.iloc[idx_b]

    weights = WEIGHTS_FEMALE if a["gender"] == "Female" else WEIGHTS_MALE

    # ── Hard filter 1: smoking ────────────────────────────────────────
    smoke_score = get_smoke_score(a["smoke_drink_raw"], b["smoke_drink_raw"])
    if smoke_score == 0.0:
        return 0.0

    # ── Hard filter 2: food incompatibility ───────────────────────────
    food_score = get_food_score(a["food_pref_raw"], b["food_pref_raw"])
    if food_score < 0.2:
        return 0.0

    # ── Ordinal feature similarities ──────────────────────────────────
    # max_val for each ordinal column = number of categories - 1
    ordinal_maxes = {col: (len(order) - 1) for col, order in ORDINAL_COLS_ORDERS}

    def osim(col):
        return ordinal_sim(a[col], b[col], ordinal_maxes.get(col, 1))

    score = (
        osim("sleep_time")         * weights["sleep_time"]
      + osim("wake_time")          * weights["wake_time"]
      + osim("cleanliness")        * weights["cleanliness"]
      + osim("late_return")        * weights["late_return"]
      + osim("conflict_style")     * weights["conflict_style"]
      + osim("sharing")            * weights["sharing"]
      + osim("nonveg_sensitivity") * weights["nonveg_sensitivity"]
      + osim("guest_leaves")       * weights["guest_leaves"]
      + osim("evening_pref")       * weights["evening_pref"]
      + osim("light_pref")         * weights["light_pref"]
      + osim("temp_pref")          * weights["temp_pref"]
      + (1 - abs(a["convo_level"] - b["convo_level"]))  * weights["convo_level"]
      + (1 - abs(a["music_bother"] - b["music_bother"])) * weights["music_bother"]
      + food_score                 * weights["food"]
    )

    # smoking contributes as a soft modifier too (already passed hard filter)
    # handled implicitly — if score is needed explicitly, add to weights

    return round(min(max(score, 0.0), 1.0), 4)


print("✅ total_compatibility() defined")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# STAGE 7 — PCA (separate per gender)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#
# PCA is used ONLY for clustering (Stage 8), not for compatibility scoring.
# Weights are irrelevant here — PCA finds variance structure in the data.
# Separate PCA per gender: female and male students have different
# distributions (confirmed in EDA Cell 4b). Fitting one PCA across both
# would dilute the structure within each group.

# Feature columns for PCA — exclude raw strings, gender flags, and id
PCA_FEATURE_COLS = [c for c in df_final.columns
                    if c not in ("food_pref_raw", "smoke_drink_raw",
                                 "gender", "gender_imputed", "student_id")]

def run_pca_for_subset(subset_df, label, n_components=0.90):
    """
    Runs PCA on a gender subset.

    n_components=0.90 retains components explaining 90% of variance.
    Returns (pca_object, transformed_array, feature_names).
    """
    features = subset_df[PCA_FEATURE_COLS].values

    pca = PCA(n_components=n_components, random_state=42)
    transformed = pca.fit_transform(features)

    explained = pca.explained_variance_ratio_
    cumulative = np.cumsum(explained)

    print(f"\n{label} PCA:")
    print(f"  Input features  : {features.shape[1]}")
    print(f"  Components kept : {pca.n_components_}  "
          f"(explain {cumulative[-1]*100:.1f}% of variance)")
    for i, (e, c) in enumerate(zip(explained, cumulative)):
        print(f"    PC{i+1:02d}  {e*100:.1f}%  cumulative {c*100:.1f}%")

    # Scree plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle(f"PCA — {label}", fontsize=13, fontweight="bold")

    axes[0].bar(range(1, len(explained) + 1), explained * 100,
                color="#378ADD", edgecolor="white")
    axes[0].set_title("Explained variance per component")
    axes[0].set_xlabel("Principal component")
    axes[0].set_ylabel("Variance explained (%)")

    axes[1].plot(range(1, len(cumulative) + 1), cumulative * 100,
                 marker="o", color="#D85A30", linewidth=2)
    axes[1].axhline(90, color="#7F77DD", linestyle="--", linewidth=1,
                    label="90% threshold")
    axes[1].set_title("Cumulative explained variance")
    axes[1].set_xlabel("Number of components")
    axes[1].set_ylabel("Cumulative variance (%)")
    axes[1].legend()

    plt.tight_layout()
    plt.show()

    return pca, transformed

# Split by gender — exclude imputed rows from PCA/clustering
# (gender_imputed rows stay in df_final for scoring but not for clustering)
df_female_clean = df_final[(df_final["gender"] == "Female") &
                            (~df_final["gender_imputed"])].copy()
df_male_clean   = df_final[(df_final["gender"] == "Male") &
                            (~df_final["gender_imputed"])].copy()

print(f"\nPCA/Clustering input:")
print(f"  Female (confirmed only): {len(df_female_clean)}")
print(f"  Male   (confirmed only): {len(df_male_clean)}")

pca_female, pca_female_data = run_pca_for_subset(df_female_clean, "Female")
pca_male,   pca_male_data   = run_pca_for_subset(df_male_clean,   "Male")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# STAGE 8 — KMeans Clustering (separate per gender)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#
# KMeans runs on PCA-reduced data, separately per gender.
# Clustering groups students into lifestyle archetypes so that
# total_compatibility() only runs within clusters (not O(n²) globally).
#
# K selection: elbow method (inertia) + silhouette score.
# Range tested: 2 to min(10, n_students // 3).
# Final k is chosen at the elbow — visually inspect the plots.
# CHOSEN_K below can be set manually after inspection.

CHOSEN_K_FEMALE = 4   # update after inspecting elbow plot
CHOSEN_K_MALE   = 4   # update after inspecting elbow plot

CLUSTER_NAMES_FEMALE = {
    0: "Night Owl Introverts",
    1: "Early Bird Socials",
    2: "Flexible Peacekeepers",
    3: "Structured Cleaners",
}

CLUSTER_NAMES_MALE = {
    0: "Late Night Gamers",
    1: "Morning Grinders",
    2: "Chill Sharers",
    3: "Social Night Owls",
}

def select_k_and_cluster(pca_data, subset_df, label, chosen_k):
    """
    Runs elbow + silhouette analysis, then fits KMeans with chosen_k.
    Returns the subset_df with a 'cluster' column added.
    """
    n = len(pca_data)
    k_range = range(2, min(11, n // 3 + 1))

    if len(k_range) < 2:
        print(f"\n{label}: too few students ({n}) for meaningful clustering. "
              f"Assigning all to cluster 0.")
        subset_df = subset_df.copy()
        subset_df["cluster"] = 0
        return subset_df, None

    inertias, sil_scores = [], []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(pca_data)
        inertias.append(km.inertia_)
        sil_scores.append(silhouette_score(pca_data, labels))

    # Elbow + silhouette plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle(f"KMeans K Selection — {label}", fontsize=13, fontweight="bold")

    axes[0].plot(list(k_range), inertias, marker="o",
                 color="#378ADD", linewidth=2)
    axes[0].axvline(chosen_k, color="#D85A30", linestyle="--",
                    label=f"Chosen k={chosen_k}")
    axes[0].set_title("Inertia (elbow method)")
    axes[0].set_xlabel("k")
    axes[0].set_ylabel("Inertia")
    axes[0].legend()

    axes[1].plot(list(k_range), sil_scores, marker="o",
                 color="#1D9E75", linewidth=2)
    axes[1].axvline(chosen_k, color="#D85A30", linestyle="--",
                    label=f"Chosen k={chosen_k}")
    axes[1].set_title("Silhouette score (higher = better)")
    axes[1].set_xlabel("k")
    axes[1].set_ylabel("Silhouette score")
    axes[1].legend()

    plt.tight_layout()
    plt.show()

    # Fit final model with chosen_k
    km_final = KMeans(n_clusters=chosen_k, random_state=42, n_init=10)
    cluster_labels = km_final.fit_predict(pca_data)

    subset_df = subset_df.copy()
    subset_df["cluster"] = cluster_labels

    print(f"\n{label} — KMeans with k={chosen_k}:")
    for c in range(chosen_k):
        n_c = (subset_df["cluster"] == c).sum()
        print(f"  Cluster {c}: {n_c} students  ({n_c / len(subset_df) * 100:.0f}%)")

    sil_final = silhouette_score(pca_data, cluster_labels)
    print(f"  Silhouette score : {sil_final:.3f}  "
          f"(>0.5 = strong, 0.2–0.5 = moderate, <0.2 = weak)")

    return subset_df, km_final


df_female_clustered, km_female = select_k_and_cluster(
    pca_female_data, df_female_clean, "Female", CHOSEN_K_FEMALE
)
df_male_clustered, km_male = select_k_and_cluster(
    pca_male_data, df_male_clean, "Male", CHOSEN_K_MALE
)

# ── Cluster profile summary ───────────────────────────────────────────
def print_cluster_profiles(clustered_df, label, k):
    """Prints the mode answer for each key column per cluster."""
    KEY_PROFILE_COLS = [
        "sleep_time", "cleanliness", "food_pref_raw",
        "smoke_drink_raw", "conflict_style", "study_env",
    ]
    print(f"\n{'=' * 55}")
    print(f"{label} Cluster Profiles")
    print(f"{'=' * 55}")
    for c in range(k):
        cluster_rows = clustered_df[clustered_df["cluster"] == c]
        print(f"\n  Cluster {c}  (n={len(cluster_rows)})")
        for col in KEY_PROFILE_COLS:
            raw_col = col if col in cluster_rows.columns else col.replace("_raw", "")
            if raw_col in cluster_rows.columns:
                mode_val = cluster_rows[raw_col].mode()
                val = str(mode_val.iloc[0])[:60] if not mode_val.empty else "N/A"  # ← fixed
                print(f"    {raw_col.replace('_raw',''):<20} : {val}")


def plot_clusters(pca_data, clustered_df, label, k, cluster_names):
    """
    Scatter plot of clusters using PC1 and PC2.
    Each cluster gets a distinct color and a designated name label.
    """
    COLORS = ["#378ADD", "#D85A30", "#1D9E75", "#9B59B6",
              "#E67E22", "#2ECC71", "#E74C3C", "#3498DB",
              "#F39C12", "#1ABC9C"]

    fig, ax = plt.subplots(figsize=(10, 7))
    cluster_labels = clustered_df["cluster"].values

    for c in range(k):
        mask = cluster_labels == c
        ax.scatter(
            pca_data[mask, 0],
            pca_data[mask, 1],
            c=COLORS[c % len(COLORS)],
            label=f"Cluster {c}: {cluster_names.get(c, f'Group {c}')}",
            s=80,
            alpha=0.85,
            edgecolors="white",
            linewidths=0.5,
        )

        # Centroid marker
        cx = pca_data[mask, 0].mean()
        cy = pca_data[mask, 1].mean()
        ax.scatter(cx, cy, c=COLORS[c % len(COLORS)],
                   s=250, marker="*", edgecolors="black",
                   linewidths=0.8, zorder=5)

        # Centroid label
        ax.annotate(
            cluster_names.get(c, f"Cluster {c}"),
            xy=(cx, cy),
            xytext=(cx + 0.05, cy + 0.05),
            fontsize=9,
            fontweight="bold",
            color=COLORS[c % len(COLORS)],
            bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.7, ec="none"),
        )

    ax.set_title(f"{label} Student Clusters (PC1 vs PC2)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Principal Component 1", fontsize=11)
    ax.set_ylabel("Principal Component 2", fontsize=11)
    ax.legend(loc="best", fontsize=9, framealpha=0.9)
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.show()


# ── Calls ─────────────────────────────────────────────────────────────
print_cluster_profiles(df_female_clustered, "Female", CHOSEN_K_FEMALE)
print_cluster_profiles(df_male_clustered,   "Male",   CHOSEN_K_MALE)

plot_clusters(pca_female_data, df_female_clustered, "Female",
              CHOSEN_K_FEMALE, CLUSTER_NAMES_FEMALE)
plot_clusters(pca_male_data,   df_male_clustered,   "Male",
              CHOSEN_K_MALE,   CLUSTER_NAMES_MALE)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# OUTPUT
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("\n✅ Preprocessing pipeline complete")
print(f"   df_final shape            : {df_final.shape}")
print(f"   Female clusters           : {CHOSEN_K_FEMALE}")
print(f"   Male clusters             : {CHOSEN_K_MALE}")
print(f"   Female clustered students : {len(df_female_clustered)}")
print(f"   Male clustered students   : {len(df_male_clustered)}")


# ════════════════════════════════════════════════════════════════
# MATCHING PIPELINE — STAGES 9–12 (matching__1_.py)
# ════════════════════════════════════════════════════════════════

# ╔══════════════════════════════════════════════════════════════════╗
# ║   Hostel Roommate Compatibility — Matching Pipeline             ║
# ║                                                                  ║
# ║   Stages:                                                        ║
# ║     9   Cosine similarity pairing (within gender + cluster)     ║
# ║     10  Compatibility scoring (top-3 pairs per student)         ║
# ║     11  Feature-level match explanation                         ║
# ║     12  Model accuracy via silhouette analysis                  ║
# ║                                                                  ║
# ║   HOW TO CONCATENATE WITH preprocessing.py:                     ║
# ║     Simply append this file after preprocessing.py.             ║
# ║     All variables it needs are already live in scope:           ║
# ║       df_final, df_female_clustered, df_male_clustered          ║
# ║       pca_female_data, pca_male_data                            ║
# ║       CHOSEN_K_FEMALE, CHOSEN_K_MALE                            ║
# ║       WEIGHTS_FEMALE, WEIGHTS_MALE                              ║
# ║       ORDINAL_COLS_ORDERS, PCA_FEATURE_COLS                     ║
# ║       get_food_score, get_smoke_score, total_compatibility()    ║
# ║       CLUSTER_NAMES_FEMALE, CLUSTER_NAMES_MALE                  ║
# ╚══════════════════════════════════════════════════════════════════╝

# No extra imports needed — all dependencies come from preprocessing.py
# If running standalone for testing, uncomment the line below:
# exec(open("preprocessing.py").read())

from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import silhouette_samples, silhouette_score
import warnings
warnings.filterwarnings("ignore")

print("\n" + "=" * 60)
print("MATCHING PIPELINE — STAGES 9 TO 12")
print("=" * 60)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# STAGE 9 — Cosine Similarity Pairing
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#
# WHY COSINE SIMILARITY:
#   After MinMaxScaler all features sit in [0,1].
#   Cosine similarity measures the ANGLE between two student vectors,
#   not their raw distance. Students with similar lifestyle *patterns*
#   score high even if absolute values differ slightly.
#
# HOW IT CONNECTS TO CLUSTERING:
#   Cosine similarity runs WITHIN each (gender, cluster) bucket.
#   KMeans already grouped students into lifestyle archetypes.
#   Computing cosine only within a cluster avoids comparing students
#   who are fundamentally incompatible (e.g. night owl vs early bird).
#
# TWO-STEP PIPELINE:
#   Step A — Cosine similarity  : fast angle-based shortlisting
#   Step B — total_compatibility: precise weighted score + hard filters
#   A high-cosine pair that fails a hard filter is dropped in step B.

COSINE_FEATURE_COLS = PCA_FEATURE_COLS


def build_cosine_candidates(clustered_df, label, top_n=10):
    """
    For every student, compute cosine similarity against all others in
    the same cluster, return top_n candidates per student.

    Returns:
        candidates : dict { student_row_index: [(candidate_idx, cosine_score), ...] }
    """
    candidates = {}

    for cluster_id in sorted(clustered_df["cluster"].unique()):
        cluster_rows = clustered_df[clustered_df["cluster"] == cluster_id]

        if len(cluster_rows) < 2:
            for idx in cluster_rows.index:
                candidates[idx] = []
            continue

        feature_matrix = cluster_rows[COSINE_FEATURE_COLS].values.astype(float)
        row_indices    = cluster_rows.index.tolist()
        cos_matrix     = cosine_similarity(feature_matrix)

        for i, student_idx in enumerate(row_indices):
            scored_pairs = [
                (row_indices[j], float(cos_matrix[i][j]))
                for j in range(len(row_indices))
                if j != i
            ]
            scored_pairs.sort(key=lambda x: x[1], reverse=True)
            candidates[student_idx] = scored_pairs[:top_n]

    avg_c = np.mean([len(v) for v in candidates.values()])
    print(f"\n{label} — cosine candidates computed:")
    print(f"  Students processed         : {len(candidates)}")
    print(f"  Avg candidates per student : {avg_c:.1f}")
    return candidates


cosine_candidates_female = build_cosine_candidates(df_female_clustered, "Female", top_n=10)
cosine_candidates_male   = build_cosine_candidates(df_male_clustered,   "Male",   top_n=10)

print("\n✅ Stage 9 complete")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# STAGE 10 — Top-3 Compatibility Scoring
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#
# For each student, take the cosine shortlist and run
# total_compatibility() on each candidate, which applies:
#   - Hard filters (smoking=0, food<0.2 → disqualify)
#   - Gender-conditional weights
#   - Custom food and smoking matrices
#
# SCORE INTERPRETATION:
#   >= 0.80  : Excellent match
#   0.65–0.79: Good match
#   0.50–0.64: Moderate match
#   < 0.50   : Poor match


def score_top3_matches(clustered_df, candidates_dict, label):
    """
    Scores cosine candidates via total_compatibility(), returns top 3.

    Returns:
        results : dict { student_idx: [ {rank, match_idx, cosine, score}, ... ] }
    """
    results = {}

    # Build a lookup: clustered_df row index → position in df_final
    # df_final uses its own integer index; we match via student_id
    sid_to_pos = {
        int(df_final.loc[pos, "student_id"]): pos
        for pos in df_final.index
    } if "student_id" in df_final.columns else {}

    def get_final_pos(row_idx):
        if "student_id" in df_final.columns:
            sid = int(clustered_df.loc[row_idx, "student_id"]) \
                  if "student_id" in clustered_df.columns \
                  else row_idx
            return sid_to_pos.get(sid, row_idx)
        return row_idx

    for student_idx, candidate_list in candidates_dict.items():
        if not candidate_list:
            results[student_idx] = []
            continue

        pos_a  = get_final_pos(student_idx)
        scored = []

        for candidate_idx, cosine_val in candidate_list:
            pos_b        = get_final_pos(candidate_idx)
            compat_score = total_compatibility(pos_a, pos_b)
            if compat_score > 0.0:
                scored.append({
                    "match_idx": candidate_idx,
                    "cosine"   : round(cosine_val, 4),
                    "score"    : compat_score,
                })

        scored.sort(key=lambda x: (x["score"], x["cosine"]), reverse=True)
        top3 = []
        for rank, entry in enumerate(scored[:3], start=1):
            entry["rank"] = rank
            top3.append(entry)

        results[student_idx] = top3

    n_matched   = sum(1 for v in results.values() if v)
    n_unmatched = sum(1 for v in results.values() if not v)
    all_scores  = [e["score"] for v in results.values() for e in v]

    print(f"\n{label} — top-3 scoring:")
    print(f"  Students with ≥1 match   : {n_matched}")
    print(f"  Students with no match   : {n_unmatched}  (hard filters eliminated all candidates)")
    if all_scores:
        top1 = [v[0]["score"] for v in results.values() if v]
        print(f"  Score range              : {min(all_scores):.3f} – {max(all_scores):.3f}")
        print(f"  Mean top-1 score         : {np.mean(top1):.3f}")

    return results


top3_female = score_top3_matches(df_female_clustered, cosine_candidates_female, "Female")
top3_male   = score_top3_matches(df_male_clustered,   cosine_candidates_male,   "Male")

print("\n✅ Stage 10 complete")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# STAGE 11 — Feature-Level Match Explanation
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#
# For each match, shows which features AGREE, PARTIALLY match, or DIFFER.
#
# Thresholds:
#   similarity >= 0.75 → ✅  Match
#   similarity  < 0.35 → ⚠   Differ
#   otherwise          → 〜  Partial

FEATURE_LABELS = {
    "sleep_time"         : "Sleep time",
    "wake_time"          : "Wake time",
    "cleanliness"        : "Cleanliness",
    "late_return"        : "Late return",
    "conflict_style"     : "Conflict style",
    "sharing"            : "Sharing habits",
    "nonveg_sensitivity" : "Non-veg sensitivity",
    "guest_leaves"       : "Guest timing",
    "evening_pref"       : "Evening preference",
    "light_pref"         : "Light preference",
    "temp_pref"          : "Temp preference",
    "convo_level"        : "Conversation level",
    "music_bother"       : "Music tolerance",
    "food_pref_raw"      : "Food preference",
    "smoke_drink_raw"    : "Smoking / drinking",
}

AGREE_THRESHOLD    = 0.75
CONFLICT_THRESHOLD = 0.35
ORDINAL_MAXES      = {col: len(order) - 1 for col, order in ORDINAL_COLS_ORDERS}


def explain_match(pos_a, pos_b):
    """
    Returns feature-level agreement between two students.
    pos_a, pos_b are row positions in df_final.
    """
    a = df_final.iloc[pos_a]
    b = df_final.iloc[pos_b]

    matches, partials, conflicts = [], [], []

    def classify(label, raw_a, raw_b, sim):
        entry = (label, str(raw_a)[:40], str(raw_b)[:40], round(sim, 3))
        if sim >= AGREE_THRESHOLD:
            matches.append(entry)
        elif sim <= CONFLICT_THRESHOLD:
            conflicts.append(entry)
        else:
            partials.append(entry)

    # Ordinal features
    for col, order in ORDINAL_COLS_ORDERS:
        max_val = len(order) - 1
        va, vb  = a[col], b[col]
        sim     = (1.0 - abs(va - vb) / max_val) if (not pd.isna(va) and not pd.isna(vb) and max_val > 0) else 0.5
        try:
            ra = order[int(va)] if not pd.isna(va) else "?"
            rb = order[int(vb)] if not pd.isna(vb) else "?"
        except (IndexError, ValueError):
            ra, rb = str(va), str(vb)
        classify(FEATURE_LABELS.get(col, col), ra, rb, sim)

    # Numeric features
    for col in ["convo_level", "music_bother"]:
        va, vb = a[col], b[col]
        sim    = (1.0 - abs(va - vb)) if (not pd.isna(va) and not pd.isna(vb)) else 0.5
        classify(FEATURE_LABELS.get(col, col), f"{va:.1f}/5", f"{vb:.1f}/5", sim)

    # Matrix features
    food_score  = get_food_score(a["food_pref_raw"],   b["food_pref_raw"])
    smoke_score = get_smoke_score(a["smoke_drink_raw"], b["smoke_drink_raw"])
    classify(FEATURE_LABELS["food_pref_raw"],  a["food_pref_raw"],   b["food_pref_raw"],   food_score)
    classify(FEATURE_LABELS["smoke_drink_raw"], a["smoke_drink_raw"], b["smoke_drink_raw"], smoke_score)

    for lst in [matches, partials]:
        lst.sort(key=lambda x: x[3], reverse=True)
    conflicts.sort(key=lambda x: x[3])

    return {
        "matches"    : matches,
        "partials"   : partials,
        "conflicts"  : conflicts,
        "food_score" : food_score,
        "smoke_score": smoke_score,
    }


def get_final_pos_safe(idx, clustered_df):
    """Maps a clustered_df row index to a df_final position."""
    if "student_id" in df_final.columns and "student_id" in clustered_df.columns:
        sid = clustered_df.loc[idx, "student_id"]
        match = df_final[df_final["student_id"] == sid]
        if not match.empty:
            return match.index[0]
    return idx


def print_match_report(student_idx, matches_list, clustered_df, label):
    """Prints full human-readable match report for one student."""
    pos_a    = get_final_pos_safe(student_idx, clustered_df)
    student  = df_final.iloc[pos_a]
    c_id     = clustered_df.loc[student_idx, "cluster"] if student_idx in clustered_df.index else "?"
    c_names  = CLUSTER_NAMES_FEMALE if label == "Female" else CLUSTER_NAMES_MALE
    c_name   = c_names.get(c_id, f"Cluster {c_id}")

    print(f"\n{'━' * 65}")
    print(f"  STUDENT {student_idx}  [{label}]  |  {c_name}")
    print(f"  Food : {student['food_pref_raw']}  "
          f"| Smoke: {str(student['smoke_drink_raw'])[:35]}")
    print(f"{'━' * 65}")

    if not matches_list:
        print("  ⚠  No compatible matches found (all candidates failed hard filters)")
        return

    for match in matches_list:
        rank       = match["rank"]
        m_idx      = match["match_idx"]
        cos_val    = match["cosine"]
        score      = match["score"]
        pos_b      = get_final_pos_safe(m_idx, clustered_df)
        match_s    = df_final.iloc[pos_b]
        expl       = explain_match(pos_a, pos_b)

        if score >= 0.80:   label_s = "Excellent ⭐⭐⭐"
        elif score >= 0.65: label_s = "Good ⭐⭐"
        elif score >= 0.50: label_s = "Moderate ⭐"
        else:               label_s = "Low"

        print(f"\n  ── Match #{rank}  (Student {m_idx})"
              f"  Score: {score*100:.1f}%  [{label_s}]"
              f"  Cosine: {cos_val:.3f}")
        print(f"     Food: {match_s['food_pref_raw']}"
              f"  | Smoke: {str(match_s['smoke_drink_raw'])[:35]}")
        print(f"     Food matrix: {expl['food_score']:.2f}"
              f"  | Smoke matrix: {expl['smoke_score']:.2f}")

        if expl["matches"]:
            print(f"\n     ✅ MATCHING FEATURES  ({len(expl['matches'])})")
            for feat, va, vb, sim in expl["matches"]:
                print(f"        {feat:<28}  {va:<32}  sim={sim:.2f}")

        if expl["partials"]:
            print(f"\n     〜 PARTIAL OVERLAP  ({len(expl['partials'])})")
            for feat, va, vb, sim in expl["partials"]:
                print(f"        {feat:<28}  A={va[:20]:<22}  B={vb[:20]:<22}  sim={sim:.2f}")

        if expl["conflicts"]:
            print(f"\n     ⚠  DIFFERING FEATURES  ({len(expl['conflicts'])})")
            for feat, va, vb, sim in expl["conflicts"]:
                print(f"        {feat:<28}  A={va[:20]:<22}  B={vb[:20]:<22}  sim={sim:.2f}")


# Print reports
print("\n" + "=" * 65)
print("MATCH REPORTS — FEMALE STUDENTS")
print("=" * 65)
for idx, matches in top3_female.items():
    print_match_report(idx, matches, df_female_clustered, "Female")

print("\n" + "=" * 65)
print("MATCH REPORTS — MALE STUDENTS")
print("=" * 65)
for idx, matches in top3_male.items():
    print_match_report(idx, matches, df_male_clustered, "Male")

print("\n✅ Stage 11 complete")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# STAGE 12 — Model Accuracy via Silhouette Analysis
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#
# WHY SILHOUETTE:
#   No ground-truth pairings exist yet. Silhouette is the correct
#   unsupervised proxy for cluster quality and by extension how well
#   the matching pipeline groups compatible students.
#
# THREE LEVELS:
#   Level 1 — Global score  (one number, overall cluster quality)
#   Level 2 — Per-cluster   (are some clusters poorly formed?)
#   Level 3 — Per-student   (flag students likely in wrong cluster)
#
# MATCHING QUALITY BRIDGE:
#   Mean top-1 compatibility score gives a direct measure of how well
#   the pipeline pairs students — distinct from cluster quality.
#
# SCORE RANGES:
#   Silhouette >= 0.50  → Strong clusters
#   Silhouette  0.25–0.50 → Moderate
#   Silhouette < 0.25   → Weak / overlapping clusters
#   Compatibility >= 0.80 → Excellent pairing quality


def silhouette_analysis(pca_data, cluster_labels, clustered_df,
                        top3_results, label, k, cluster_names):
    """
    Full three-level silhouette analysis + matching quality metrics.
    """
    print(f"\n{'=' * 60}")
    print(f"SILHOUETTE ANALYSIS — {label.upper()}")
    print(f"{'=' * 60}")

    n = len(pca_data)
    if n < 3:
        print(f"  Too few students ({n}) for silhouette analysis.")
        return {}

    # ── Level 1: Global ───────────────────────────────────────────────
    global_score = silhouette_score(pca_data, cluster_labels)
    quality = (
        "Strong — clusters well-separated ✅"    if global_score >= 0.50 else
        "Moderate — reasonable structure ⚠"      if global_score >= 0.25 else
        "Weak — clusters overlap ❌"
    )
    print(f"\n  Global silhouette score : {global_score:.4f}")
    print(f"  Interpretation          : {quality}")

    # ── Level 2: Per-cluster ──────────────────────────────────────────
    sample_scores  = silhouette_samples(pca_data, cluster_labels)
    cluster_scores = {}

    print(f"\n  Per-cluster breakdown:")
    print(f"  {'Cluster':<30} {'n':>5} {'Mean':>8} {'Min':>8} {'Max':>8}")
    print(f"  {'-' * 62}")

    for c in range(k):
        mask   = cluster_labels == c
        cs     = sample_scores[mask]
        mean_s = cs.mean()
        cluster_scores[c] = mean_s
        name   = cluster_names.get(c, f"Cluster {c}")
        flag   = "✅" if mean_s >= 0.40 else ("⚠" if mean_s >= 0.20 else "❌")
        print(f"  {name:<30} {mask.sum():>5} {mean_s:>8.3f} {cs.min():>8.3f} {cs.max():>8.3f}  {flag}")

    # ── Level 3: Per-student outliers ─────────────────────────────────
    OUTLIER_THRESH    = 0.10
    per_s             = pd.Series(sample_scores, index=clustered_df.index)
    outliers          = per_s[per_s < OUTLIER_THRESH]

    print(f"\n  Per-student outliers (s < {OUTLIER_THRESH}):")
    if outliers.empty:
        print(f"    None ✅")
    else:
        print(f"    {len(outliers)} students may be misassigned:")
        for idx, s in outliers.sort_values().items():
            c = clustered_df.loc[idx, "cluster"]
            print(f"      Student {idx:>4}  cluster={c}  s={s:.3f}")

    # ── Matching quality ──────────────────────────────────────────────
    top1_scores  = [v[0]["score"]  for v in top3_results.values() if v]
    top1_cosines = [v[0]["cosine"] for v in top3_results.values() if v]

    pct_excellent = pct_good = pct_moderate = pct_poor = None
    mean_top1     = None

    print(f"\n  Matching quality metrics:")
    if top1_scores:
        mean_top1     = np.mean(top1_scores)
        pct_excellent = sum(s >= 0.80             for s in top1_scores) / len(top1_scores) * 100
        pct_good      = sum(0.65 <= s < 0.80      for s in top1_scores) / len(top1_scores) * 100
        pct_moderate  = sum(0.50 <= s < 0.65      for s in top1_scores) / len(top1_scores) * 100
        pct_poor      = sum(s < 0.50              for s in top1_scores) / len(top1_scores) * 100

        print(f"    Mean top-1 compatibility  : {mean_top1:.3f}")
        print(f"    Mean top-1 cosine         : {np.mean(top1_cosines):.3f}")
        print(f"    Excellent  (≥ 0.80)       : {pct_excellent:.0f}%")
        print(f"    Good       (0.65 – 0.79)  : {pct_good:.0f}%")
        print(f"    Moderate   (0.50 – 0.64)  : {pct_moderate:.0f}%")
        print(f"    Poor       (< 0.50)        : {pct_poor:.0f}%")
    else:
        print("    No matched pairs to evaluate.")

    # ── Plot 1: Per-cluster mean silhouette + per-student distribution ─
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"Silhouette Analysis — {label}", fontsize=13, fontweight="bold")

    c_means  = [cluster_scores[c] for c in range(k)]
    c_labels = [cluster_names.get(c, f"C{c}")[:18] for c in range(k)]
    colors   = ["#1D9E75" if s >= 0.40 else ("#EF9F27" if s >= 0.20 else "#D85A30")
                for s in c_means]

    axes[0].bar(c_labels, c_means, color=colors, edgecolor="white")
    axes[0].axhline(0.40,        color="#378ADD", linestyle="--", linewidth=1.2, label="Strong (0.40)")
    axes[0].axhline(0.20,        color="#D85A30", linestyle="--", linewidth=1.2, label="Weak (0.20)")
    axes[0].axhline(global_score, color="black",  linestyle="-",  linewidth=1.5,
                    label=f"Global ({global_score:.3f})")
    axes[0].set_title("Mean silhouette per cluster")
    axes[0].set_ylabel("Silhouette score")
    axes[0].set_ylim(-0.1, 1.0)
    axes[0].legend(fontsize=8)
    for i, val in enumerate(c_means):
        axes[0].text(i, val + 0.02, f"{val:.3f}", ha="center", fontsize=9)

    sorted_s   = np.sort(sample_scores)[::-1]
    bar_colors = ["#1D9E75" if s >= 0.40 else ("#EF9F27" if s >= 0.20 else "#D85A30")
                  for s in sorted_s]
    axes[1].barh(range(len(sorted_s)), sorted_s, color=bar_colors, edgecolor="none", height=0.8)
    axes[1].axvline(0,            color="black",   linewidth=0.8)
    axes[1].axvline(global_score, color="#378ADD", linestyle="--", linewidth=1.2,
                    label=f"Global ({global_score:.3f})")
    axes[1].set_title("Per-student silhouette scores (sorted)")
    axes[1].set_xlabel("Silhouette score")
    axes[1].set_ylabel("Students")
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.show()

    # ── Plot 2: Compatibility score distribution ───────────────────────
    if top1_scores:
        fig2, ax2 = plt.subplots(figsize=(9, 4))
        ax2.hist(top1_scores, bins=20, color="#378ADD", edgecolor="white", alpha=0.85)
        ax2.axvline(mean_top1, color="#D85A30", linestyle="--", linewidth=2,
                    label=f"Mean ({mean_top1:.3f})")
        ax2.axvline(0.80, color="#1D9E75", linestyle="--", linewidth=1.5, label="Excellent (0.80)")
        ax2.axvline(0.65, color="#EF9F27", linestyle="--", linewidth=1.5, label="Good (0.65)")
        ax2.set_title(f"{label} — Top-1 Compatibility Score Distribution",
                      fontsize=12, fontweight="bold")
        ax2.set_xlabel("Compatibility score")
        ax2.set_ylabel("Number of students")
        ax2.legend(fontsize=9)
        plt.tight_layout()
        plt.show()

    return {
        "global_silhouette"   : global_score,
        "cluster_silhouettes" : cluster_scores,
        "n_outliers"          : len(outliers),
        "mean_top1_score"     : mean_top1,
        "pct_excellent"       : pct_excellent,
    }


accuracy_female = silhouette_analysis(
    pca_data       = pca_female_data,
    cluster_labels = df_female_clustered["cluster"].values,
    clustered_df   = df_female_clustered,
    top3_results   = top3_female,
    label          = "Female",
    k              = CHOSEN_K_FEMALE,
    cluster_names  = CLUSTER_NAMES_FEMALE,
)

accuracy_male = silhouette_analysis(
    pca_data       = pca_male_data,
    cluster_labels = df_male_clustered["cluster"].values,
    clustered_df   = df_male_clustered,
    top3_results   = top3_male,
    label          = "Male",
    k              = CHOSEN_K_MALE,
    cluster_names  = CLUSTER_NAMES_MALE,
)

print("\n✅ Stage 12 complete")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# FINAL SUMMARY
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

print("\n")
print("╔" + "═" * 58 + "╗")
print("║       MATCHING PIPELINE — FINAL SUMMARY                  ║")
print("╚" + "═" * 58 + "╝")

for lbl, acc, top3, df_clust, chosen_k in [
    ("Female", accuracy_female, top3_female, df_female_clustered, CHOSEN_K_FEMALE),
    ("Male",   accuracy_male,   top3_male,   df_male_clustered,   CHOSEN_K_MALE),
]:
    total     = len(df_clust)
    matched   = sum(1 for v in top3.values() if v)
    unmatched = total - matched
    g_sil     = acc.get("global_silhouette", 0)
    sil_tag   = ("Strong ✅" if g_sil >= 0.50 else "Moderate ⚠" if g_sil >= 0.25 else "Weak ❌")
    m_score   = acc.get("mean_top1_score")
    pct_exc   = acc.get("pct_excellent")
    n_out     = acc.get("n_outliers", 0)

    print(f"""
  {lbl.upper()}
    Students              : {total}
    Clusters              : {chosen_k}
    Matched               : {matched}
    Unmatched             : {unmatched}  (hard filter eliminated all candidates)
    Global silhouette     : {g_sil:.4f}  ({sil_tag})
    Mean top-1 compat.    : {f"{m_score:.3f}" if m_score else "N/A"}
    Excellent pairs ≥80%  : {f"{pct_exc:.0f}%" if pct_exc is not None else "N/A"}
    Cluster outliers      : {n_out} students flagged for manual review""")

print(f"""
  NEXT STEPS
    1. Validate after semester 1 using room-change and complaint records
    2. Retrain weights using logistic regression on outcome labels
    3. Outlier students → manual allocation or single-room consideration
    4. Re-run with updated CHOSEN_K after inspecting elbow plots
""")
print("✅ Matching pipeline complete")


# ════════════════════════════════════════════════════════════════
# STAGES 13–14 — New User Lookup & Two-User Compatibility Check
# ════════════════════════════════════════════════════════════════

# ╔══════════════════════════════════════════════════════════════════╗
# ║   STAGE 13 — New User Compatibility Lookup                      ║
# ║   STAGE 14 — Two-User Compatibility Check                       ║
# ║                                                                  ║
# ║   Append this file after full_pipeline.py                       ║
# ║   (preprocessing + matching stages 9-12 must already be run)   ║
# ╚══════════════════════════════════════════════════════════════════╝

print("\n" + "=" * 60)
print("STAGE 13 & 14 — USER-FACING COMPATIBILITY TOOLS")
print("=" * 60)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# STAGE 13 — New User: Find Your Top Matches
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#
# HOW IT WORKS:
#   1. A new user fills in their preferences (same columns as the survey)
#   2. Their data is encoded + scaled using the SAME fitted encoders/scaler
#   3. PCA-reduced using the SAME fitted PCA (per gender)
#   4. Assigned to the nearest cluster using the SAME fitted KMeans
#   5. Cosine similarity run within that cluster
#   6. total_compatibility() scores the top-10 cosine candidates
#   7. Top-3 matches returned with feature-level explanations
#
# NOTE: The new user is NOT added to df_final permanently.
#       They are scored against the existing pool only.


def encode_new_user(raw_answers: dict) -> pd.Series:
    """
    Encode a new user's raw survey answers into a scaled feature vector.

    raw_answers must contain the same keys as the survey columns:
      gender, sleep_time, wake_time, late_return, cleanliness,
      evening_pref, guest_leaves, convo_level, study_env, music_bother,
      food_pref, nonveg_sensitivity, smoke_drink, conflict_style,
      sharing, temp_pref, light_pref,
      dealbreaker1, dealbreaker2, dealbreaker3   (optional, default "None")

    Returns a pd.Series with the same columns as df_final.
    """
    r = raw_answers.copy()
    r.setdefault("dealbreaker1", "None")
    r.setdefault("dealbreaker2", "None")
    r.setdefault("dealbreaker3", "None")

    # ── Ordinal encoding ──────────────────────────────────────────────
    ordinal_values = []
    for col, order in ORDINAL_COLS_ORDERS:
        val = r.get(col, order[0])
        ordinal_values.append(order.index(val) if val in order else 0)
    df_ord = pd.DataFrame([ordinal_values], columns=[c for c, _ in ORDINAL_COLS_ORDERS])

    # ── One-hot encoding ──────────────────────────────────────────────
    ohe_input = pd.DataFrame([[r.get("food_pref", "No preference"),
                                r.get("study_env", "Quiet — I need silence"),
                                r.get("gender",    "Male")]],
                              columns=["food_pref", "study_env", "gender"])
    df_ohe_new = pd.DataFrame(
        ohe.transform(ohe_input), columns=ohe_col_names
    )

    # ── Dealbreaker flags ─────────────────────────────────────────────
    db_row = {}
    for db in VALID_DEALBREAKERS:
        safe = "db_" + db.lower().replace(" ", "_").replace("/", "_")
        db_row[safe] = int(
            r["dealbreaker1"] == db or
            r["dealbreaker2"] == db or
            r["dealbreaker3"] == db
        )
    df_db_new = pd.DataFrame([db_row])

    # ── Numeric ───────────────────────────────────────────────────────
    df_num_new = pd.DataFrame([[float(r.get("convo_level", 3)),
                                 float(r.get("music_bother", 3))]],
                               columns=["convo_level", "music_bother"])

    # ── Combine + scale ───────────────────────────────────────────────
    combined = pd.concat([df_ord, df_ohe_new, df_db_new, df_num_new], axis=1)
    scaled_part = pd.DataFrame(
        scaler.transform(combined[SCALE_COLS]),
        columns=SCALE_COLS
    )
    df_new_encoded = pd.concat([scaled_part, combined[NOSCALE_COLS]], axis=1)

    # ── Attach raw fields needed for scoring ─────────────────────────
    row = df_new_encoded.iloc[0].copy()
    row["food_pref_raw"]   = r.get("food_pref",   "No preference")
    row["smoke_drink_raw"] = r.get("smoke_drink",  "I don't smoke/drink at all")
    row["gender"]          = r.get("gender",       "Male")
    row["gender_imputed"]  = False
    row["student_id"]      = -1   # sentinel — not in pool
    return row


def find_top_matches_for_new_user(raw_answers: dict, top_n: int = 3):
    """
    Main entry point: given a new user's survey answers,
    return their top_n compatible students from the existing pool.

    Returns list of dicts with keys:
        rank, student_id, score, cosine, cluster_name, explanation
    """
    new_row = encode_new_user(raw_answers)
    gender  = new_row["gender"]

    # Pick gender pool
    if gender == "Female":
        clustered_df = df_female_clustered
        pca_obj      = pca_female
        km_obj       = km_female
        cluster_names = CLUSTER_NAMES_FEMALE
    else:
        clustered_df = df_male_clustered
        pca_obj      = pca_male
        km_obj       = km_male
        cluster_names = CLUSTER_NAMES_MALE

    # PCA-reduce the new user
    feature_vec = new_row[PCA_FEATURE_COLS].values.astype(float).reshape(1, -1)
    new_pca     = pca_obj.transform(feature_vec)

    # Assign to cluster
    new_cluster = int(km_obj.predict(new_pca)[0])
    cluster_name = cluster_names.get(new_cluster, f"Cluster {new_cluster}")
    print(f"\n  New user assigned to cluster: {new_cluster} — '{cluster_name}'")

    # Cosine similarity within that cluster
    cluster_rows   = clustered_df[clustered_df["cluster"] == new_cluster]
    feature_matrix = cluster_rows[COSINE_FEATURE_COLS].values.astype(float)
    new_features   = new_row[COSINE_FEATURE_COLS].values.astype(float).reshape(1, -1)
    cos_scores     = cosine_similarity(new_features, feature_matrix)[0]

    # Sort by cosine, take top 10 candidates
    sorted_indices = np.argsort(cos_scores)[::-1][:10]
    candidates     = [(cluster_rows.index[i], float(cos_scores[i]))
                      for i in sorted_indices]

    # Temporarily append new user to df_final for total_compatibility()
    temp_pos = len(df_final)
    df_final.loc[temp_pos] = new_row

    scored = []
    for cand_idx, cos_val in candidates:
        # Map clustered_df index → df_final position
        if "student_id" in df_final.columns:
            sid  = clustered_df.loc[cand_idx, "student_id"]
            rows = df_final[df_final["student_id"] == sid]
            pos_b = rows.index[0] if not rows.empty else cand_idx
        else:
            pos_b = cand_idx

        compat = total_compatibility(temp_pos, pos_b)
        if compat > 0.0:
            scored.append({
                "student_id"   : int(clustered_df.loc[cand_idx, "student_id"])
                                  if "student_id" in clustered_df.columns else cand_idx,
                "df_final_pos" : pos_b,
                "cosine"       : round(cos_val, 4),
                "score"        : compat,
            })

    # Remove temp row
    df_final.drop(index=temp_pos, inplace=True)

    scored.sort(key=lambda x: (x["score"], x["cosine"]), reverse=True)
    results = []
    for rank, entry in enumerate(scored[:top_n], start=1):
        pos_b = entry["df_final_pos"]
        expl  = _explain_new_user_vs_existing(new_row, df_final.iloc[pos_b])
        label_s = (
            "Excellent ⭐⭐⭐" if entry["score"] >= 0.80 else
            "Good ⭐⭐"        if entry["score"] >= 0.65 else
            "Moderate ⭐"      if entry["score"] >= 0.50 else
            "Low"
        )
        c_id   = clustered_df.loc[
            clustered_df[clustered_df["student_id"] == entry["student_id"]].index[0],
            "cluster"
        ] if entry["student_id"] in clustered_df["student_id"].values else new_cluster
        results.append({
            "rank"        : rank,
            "student_id"  : entry["student_id"],
            "score"       : entry["score"],
            "score_label" : label_s,
            "cosine"      : entry["cosine"],
            "cluster_name": cluster_names.get(c_id, f"Cluster {c_id}"),
            "explanation" : expl,
        })

    return results, cluster_name


def _explain_new_user_vs_existing(new_row: pd.Series, existing_row: pd.Series) -> dict:
    """Feature-level explanation between a new_row Series and an existing df_final row."""
    matches, partials, conflicts = [], [], []

    def classify(label, va, vb, sim):
        entry = (label, str(va)[:40], str(vb)[:40], round(sim, 3))
        if sim >= AGREE_THRESHOLD:    matches.append(entry)
        elif sim <= CONFLICT_THRESHOLD: conflicts.append(entry)
        else:                           partials.append(entry)

    for col, order in ORDINAL_COLS_ORDERS:
        max_val = len(order) - 1
        va, vb  = new_row[col], existing_row[col]
        sim     = (1.0 - abs(va - vb) / max_val) if max_val > 0 else 0.5
        try:
            ra = order[int(va)] if not pd.isna(va) else "?"
            rb = order[int(vb)] if not pd.isna(vb) else "?"
        except (IndexError, ValueError):
            ra, rb = str(va), str(vb)
        classify(FEATURE_LABELS.get(col, col), ra, rb, sim)

    for col in ["convo_level", "music_bother"]:
        va, vb = new_row[col], existing_row[col]
        sim    = 1.0 - abs(va - vb) if not (pd.isna(va) or pd.isna(vb)) else 0.5
        classify(FEATURE_LABELS.get(col, col), f"{va:.1f}/5", f"{vb:.1f}/5", sim)

    food_score  = get_food_score(new_row["food_pref_raw"],   existing_row["food_pref_raw"])
    smoke_score = get_smoke_score(new_row["smoke_drink_raw"], existing_row["smoke_drink_raw"])
    classify("Food preference",     new_row["food_pref_raw"],   existing_row["food_pref_raw"],   food_score)
    classify("Smoking / drinking",  new_row["smoke_drink_raw"], existing_row["smoke_drink_raw"], smoke_score)

    for lst in [matches, partials]: lst.sort(key=lambda x: x[3], reverse=True)
    conflicts.sort(key=lambda x: x[3])
    return {"matches": matches, "partials": partials, "conflicts": conflicts,
            "food_score": food_score, "smoke_score": smoke_score}


def print_new_user_report(raw_answers: dict):
    """CLI-friendly: find and print top matches for a new user."""
    print("\n" + "━" * 65)
    print("  NEW USER MATCH REPORT")
    print("━" * 65)
    print(f"  Gender     : {raw_answers.get('gender')}")
    print(f"  Food       : {raw_answers.get('food_pref')}")
    print(f"  Smoke/drink: {raw_answers.get('smoke_drink')}")
    print(f"  Sleep      : {raw_answers.get('sleep_time')}")

    results, cluster_name = find_top_matches_for_new_user(raw_answers)

    if not results:
        print("\n  ⚠  No compatible matches found (hard filters eliminated all candidates)")
        return

    print(f"\n  Your lifestyle cluster : {cluster_name}")
    print(f"  Top {len(results)} match(es) found:\n")

    for r in results:
        expl = r["explanation"]
        print(f"  {'─' * 60}")
        print(f"  Match #{r['rank']}  —  Student {r['student_id']}")
        print(f"  Score    : {r['score']*100:.1f}%  {r['score_label']}")
        print(f"  Cosine   : {r['cosine']:.3f}   |   Cluster: {r['cluster_name']}")

        if expl["matches"]:
            print(f"\n  ✅ STRONG MATCHES ({len(expl['matches'])})")
            for feat, va, vb, sim in expl["matches"]:
                print(f"     {feat:<28} {va[:35]}")

        if expl["partials"]:
            print(f"\n  〜 PARTIAL OVERLAPS ({len(expl['partials'])})")
            for feat, va, vb, sim in expl["partials"]:
                print(f"     {feat:<28} You: {va[:20]:<22}  Them: {vb[:20]}")

        if expl["conflicts"]:
            print(f"\n  ⚠  DIFFERENCES ({len(expl['conflicts'])})")
            for feat, va, vb, sim in expl["conflicts"]:
                print(f"     {feat:<28} You: {va[:20]:<22}  Them: {vb[:20]}")
    print()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# STAGE 14 — Two Existing Users: Check Compatibility
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#
# Given two student_ids (from the existing survey pool),
# compute and display their compatibility score + explanation.


def check_two_students(student_id_a: int, student_id_b: int):
    """
    Check compatibility between two students already in df_final.

    Parameters:
        student_id_a, student_id_b : values of the 'student_id' column
    """
    rows_a = df_final[df_final["student_id"] == student_id_a]
    rows_b = df_final[df_final["student_id"] == student_id_b]

    if rows_a.empty:
        print(f"  ⚠  Student ID {student_id_a} not found.")
        return
    if rows_b.empty:
        print(f"  ⚠  Student ID {student_id_b} not found.")
        return

    pos_a = rows_a.index[0]
    pos_b = rows_b.index[0]

    score = total_compatibility(pos_a, pos_b)
    expl  = explain_match(pos_a, pos_b)

    label_s = (
        "Excellent ⭐⭐⭐" if score >= 0.80 else
        "Good ⭐⭐"        if score >= 0.65 else
        "Moderate ⭐"      if score >= 0.50 else
        "Low — not recommended ⚠"
    )

    print("\n" + "━" * 65)
    print(f"  COMPATIBILITY CHECK: Student {student_id_a}  ↔  Student {student_id_b}")
    print("━" * 65)
    print(f"  Overall score : {score * 100:.1f}%  —  {label_s}")
    print(f"  Food matrix   : {expl['food_score']:.2f}   |   Smoke matrix: {expl['smoke_score']:.2f}")

    a, b = df_final.iloc[pos_a], df_final.iloc[pos_b]
    print(f"\n  Student {student_id_a}:  Food={a['food_pref_raw']}  | Smoke={str(a['smoke_drink_raw'])[:40]}")
    print(f"  Student {student_id_b}:  Food={b['food_pref_raw']}  | Smoke={str(b['smoke_drink_raw'])[:40]}")

    if expl["matches"]:
        print(f"\n  ✅ STRONG MATCHES ({len(expl['matches'])})")
        for feat, va, vb, sim in expl["matches"]:
            print(f"     {feat:<28}  {va[:35]}")

    if expl["partials"]:
        print(f"\n  〜 PARTIAL OVERLAPS ({len(expl['partials'])})")
        for feat, va, vb, sim in expl["partials"]:
            print(f"     {feat:<28}  A={va[:20]:<22}  B={vb[:20]}")

    if expl["conflicts"]:
        print(f"\n  ⚠  DIFFERENCES ({len(expl['conflicts'])})")
        for feat, va, vb, sim in expl["conflicts"]:
            print(f"     {feat:<28}  A={va[:20]:<22}  B={vb[:20]}")
    print()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# DEMO — runs when this file is executed directly
# Remove or comment out before deploying to web backend
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

print("\n--- DEMO: New User Match ---")
demo_new_user = {
    "gender"       : "Female",
    "sleep_time"   : "11:30 PM – 1 AM",
    "wake_time"    : "8 – 10 AM",
    "late_return"  : "Use phone torch, try to stay quiet",
    "cleanliness"  : "Every 2–3 days",
    "evening_pref" : "Low-key — one person, quiet chat or a show",
    "guest_leaves" : "10 PM",
    "convo_level"  : 3,
    "study_env"    : "Quiet — I need silence",
    "music_bother" : 2,
    "food_pref"    : "Strictly vegetarian",
    "nonveg_sensitivity": "I'd prefer it not happen",
    "smoke_drink"  : "I don't smoke/drink at all",
    "conflict_style": "Had one direct conversation about it",
    "sharing"      : "Most daily-use items are fine",
    "temp_pref"    : "Comfortable (Cooler/Fan at 22–24°C)",
    "light_pref"   : "Dim lamp is fine, main light off",
    "dealbreaker1" : "Smoking Habits",
    "dealbreaker2" : "Sleep Schedule",
    "dealbreaker3" : "None",
}
print_new_user_report(demo_new_user)

print("\n--- DEMO: Two Existing Students ---")
# Uses student IDs 0 and 1 from the pool — change to any valid IDs
if len(df_final) >= 2:
    check_two_students(
        int(df_final["student_id"].iloc[0]),
        int(df_final["student_id"].iloc[1])
    )

print("\n✅ Stage 13 & 14 complete")
