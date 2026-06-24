import json
import pandas as pd

# =====================================
# LOAD FILES
# =====================================

with open("graph.json", "r") as f:
    graph = json.load(f)

matches = pd.read_csv("fwd_bwd_matches.csv")

ambiguity = pd.read_csv("ambiguity_events.csv")

# =====================================
# MATCH LOOKUP
# =====================================

match_lookup = {}

for _, row in matches.iterrows():

    key = (
        int(row["frame"]),
        int(row["forward_id"])
    )

    match_lookup[key] = {

        "backward_id":
            int(row["backward_id"]),

        "ioa":
            float(row["ioa"])
    }

# =====================================
# AMBIGUITY LOOKUPS
# =====================================

theta_many_to_one = set()

theta_one_to_many = set()

phi_many_to_one = set()

phi_one_to_many = set()

for _, row in ambiguity.iterrows():

    key = (
        int(row["frame"]),
        int(row["forward_id"])
    )

    event_type = row["type"]

    if event_type == "theta_many_to_one":

        theta_many_to_one.add(key)

    elif event_type == "theta_one_to_many":

        theta_one_to_many.add(key)

    elif event_type == "phi_many_to_one":

        phi_many_to_one.add(key)

    elif event_type == "phi_one_to_many":

        phi_one_to_many.add(key)

# =====================================
# ADD INFO TO NODES
# =====================================

for node in graph["nodes"]:

    frame = int(node["frame"])

    fwd_id = int(node["track_id"])

    key = (frame, fwd_id)

    node["forward_id"] = fwd_id

    # ---------------------------------
    # Match information
    # ---------------------------------

    if key in match_lookup:

        node["backward_id"] = \
            match_lookup[key]["backward_id"]

        node["ioa"] = \
            match_lookup[key]["ioa"]

    else:

        node["backward_id"] = -1

        node["ioa"] = 0.0

    # ---------------------------------
    # Ambiguity flags
    # ---------------------------------

    node["theta_many_to_one"] = (
        key in theta_many_to_one
    )

    node["theta_one_to_many"] = (
        key in theta_one_to_many
    )

    node["phi_many_to_one"] = (
        key in phi_many_to_one
    )

    node["phi_one_to_many"] = (
        key in phi_one_to_many
    )

    node["switch_event"] = False

# =====================================
# DETECT ID SWITCHES
# =====================================

track_groups = {}

for node in graph["nodes"]:

    tid = int(node["track_id"])

    if tid not in track_groups:

        track_groups[tid] = []

    track_groups[tid].append(node)

for tid, nodes in track_groups.items():

    nodes = sorted(
        nodes,
        key=lambda x: int(x["frame"])
    )

    prev_bwd = None

    for node in nodes:

        curr_bwd = int(
            node["backward_id"]
        )

        if prev_bwd is None:

            prev_bwd = curr_bwd
            continue

        # Backward ID changed

        if curr_bwd != prev_bwd:

            node["switch_event"] = True

        # Lost association

        if curr_bwd == -1:

            node["switch_event"] = True

        prev_bwd = curr_bwd

# =====================================
# SAVE GRAPH
# =====================================

with open(
    "graph_bidirectional.json",
    "w"
) as f:

    json.dump(graph, f)

print(
    "[DONE] Saved graph_bidirectional.json"
)
