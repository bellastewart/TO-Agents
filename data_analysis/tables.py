import json
import pandas as pd


# ---------------------------------------------------------
# Flatten JSON helper
# ---------------------------------------------------------
def flatten_json(d, parent_key=""):
    out = {}
    for k, v in d.items():
        new = f"{parent_key}.{k}" if parent_key else k

        if isinstance(v, dict):
            out.update(flatten_json(v, new))

        elif isinstance(v, list):
            for i, item in enumerate(v):
                key_i = f"{new}[{i}]"
                if isinstance(item, dict):
                    out.update(flatten_json(item, key_i))
                else:
                    out[key_i] = item

        else:
            out[new] = v

    return out


# ---------------------------------------------------------
# Change description logic
# ---------------------------------------------------------
def describe_change(b, a):
    if b == a:
        return "no change"

    # numeric
    if isinstance(b, (int, float)) and isinstance(a, (int, float)):
        return f"{a - b:+g} (numeric)"

    # boolean
    if isinstance(b, bool) and isinstance(a, bool):
        return f"{b} → {a} (boolean)"

    # string
    if isinstance(b, str) and isinstance(a, str):
        return f"{b} → {a} (categorical)"

    # any other transition
    return f"{b} → {a} (changed)"


# ---------------------------------------------------------
# FULL TABLE (all parameters)
# ---------------------------------------------------------
def generate_full_table(before_json_path, after_json_path):

    before = json.load(open(before_json_path))
    after  = json.load(open(after_json_path))

    flat_before = flatten_json(before)
    flat_after  = flatten_json(after)

    all_keys = sorted(set(flat_before.keys()) | set(flat_after.keys()))

    rows = []
    for k in all_keys:
        b = flat_before.get(k)
        a = flat_after.get(k)
        change_desc = describe_change(b, a)
        rows.append([k, b, a, change_desc])

    df = pd.DataFrame(rows,
                      columns=["Parameter", "Before Value", "After Value", "Change Description"])

    return df


# ---------------------------------------------------------
# DELTA TABLE (only changed parameters)
# ---------------------------------------------------------
def generate_delta_table(before_json_path, after_json_path):

    before = json.load(open(before_json_path))
    after  = json.load(open(after_json_path))

    flat_before = flatten_json(before)
    flat_after  = flatten_json(after)

    all_keys = sorted(set(flat_before.keys()) | set(flat_after.keys()))

    changed_rows = []

    for k in all_keys:
        if k.endswith(".name"):
            continue
    
        b = flat_before.get(k)
        a = flat_after.get(k)
        desc = describe_change(b, a)

        if desc != "no change":
            changed_rows.append([k, b, a, desc])

    df = pd.DataFrame(
        changed_rows,
        columns=["Parameter", "Before Value", "After Value", "Change Description"]
    )

    return df

# def generate_multi_delta_tables(before_json_path, after_json_paths, exp_names=None):

#     before = json.load(open(before_json_path))
#     flat_before = flatten_json(before)

#     if exp_names is None:
#         exp_names = [f"exp_{i+1}" for i in range(len(after_json_paths))]
#     assert len(exp_names) == len(after_json_paths)

#     exp_to_df = {}

#     for name, after_path in zip(exp_names, after_json_paths):

#         after = json.load(open(after_path))
#         flat_after = flatten_json(after)

#         all_keys = sorted(set(flat_before.keys()) | set(flat_after.keys()))

#         changed_rows = []
#         for k in all_keys:
#             # ---- NEW FILTER ----
#             if k.endswith(".name"):
#                 continue

#             b = flat_before.get(k)
#             a = flat_after.get(k)
#             desc = describe_change(b, a)

#             if desc != "no change":
#                 changed_rows.append([k, b, a, desc])

#         df = pd.DataFrame(
#             changed_rows,
#             columns=["Parameter", "Before Value", "After Value", "Change Description"]
#         )

#         exp_to_df[name] = df

#     return exp_to_df

def generate_multi_delta_tables(before_json_path, after_json_paths, exp_names=None):
    before = json.load(open(before_json_path))
    flat_before = flatten_json(before)

    if exp_names is None:
        exp_names = [f"exp_{i+1}" for i in range(len(after_json_paths))]
    assert len(exp_names) == len(after_json_paths)

    exp_to_df = {}

    for name, after_path in zip(exp_names, after_json_paths):

        after = json.load(open(after_path))
        flat_after = flatten_json(after)

        all_keys = sorted(set(flat_before.keys()) | set(flat_after.keys()))

        changed_rows = []
        for k in all_keys:
            # skip name fields
            if k.endswith(".name"):
                continue

            if k not in flat_before:
                # ---- NEW KEY ADDED ----
                changed_rows.append([k, None, flat_after[k], "ADDED (did not exist in original)"])
                continue

            if k not in flat_after:
                # ---- KEY REMOVED ----
                changed_rows.append([k, flat_before[k], None, "REMOVED (missing in new JSON)"])
                continue

            b = flat_before[k]
            a = flat_after[k]
            desc = describe_change(b, a)

            if desc != "no change":
                changed_rows.append([k, b, a, desc])

        df = pd.DataFrame(
            changed_rows,
            columns=["Parameter", "Before Value", "After Value", "Change Description"]
        )

        exp_to_df[name] = df

    return exp_to_df



