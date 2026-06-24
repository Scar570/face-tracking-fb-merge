import pandas as pd

# =====================================
# LOAD FILE
# =====================================

df = pd.read_csv(
    "candidate_tracklet_merges.csv"
)

# =====================================
# MANUAL GROUND TRUTH
# =====================================

correct_pairs = {

    (10,11),

    # Person A
    (1,13),
    (13,14),

    # Person B
    (6,12),
    (12,2),
    (2,3),
    (3,4),

    # Person C
    (7,8),
    (8,15),
    (15,16),

    # Optional longer links
    (1,14),
    (2,4),
    (12,3),
    (7,15),
    (8,16),
    (1,3)
}

# =====================================
# TEST THRESHOLDS
# =====================================

thresholds = [

    0.95,
    0.90,
    0.85,
    0.80,
    0.75,
    0.70,
    0.65,
    0.60,
    0.55,
    0.50
]

print()

print("=" * 70)

print(
    f"{'THRESH':<10}"
    f"{'TOTAL':<10}"
    f"{'CORRECT':<10}"
    f"{'WRONG':<10}"
    f"{'PRECISION':<12}"
)

print("=" * 70)

for thr in thresholds:

    selected = df[
        df["merge_score"] >= thr
    ]

    total = len(selected)

    correct = 0

    for _, row in selected.iterrows():

        pair = (

            int(row["tracklet_A"]),

            int(row["tracklet_B"])
        )

        if pair in correct_pairs:

            correct += 1

    wrong = total - correct

    if total > 0:

        precision = (
            correct / total
        )

    else:

        precision = 0

    print(

        f"{thr:<10.2f}"

        f"{total:<10}"

        f"{correct:<10}"

        f"{wrong:<10}"

        f"{precision:<12.3f}"
    )

print()

print("=" * 70)
