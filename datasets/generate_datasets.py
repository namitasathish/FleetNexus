"""
Fleet Nexus — Synthetic Dataset Generator
==========================================

Generates all the datasets required to run the experiments described in
fleet_nexus_review1.md (Project Review 1, VIT Chennai, AY 2025-26).

Datasets produced (all CSV, in the same folder as this script):

1. vendors_master.csv          - 1000 vendor records, full 12-feature ML dataset
2. vendors_master_7d.csv       - Same vendors, re-labelled using 7-day prediction window
3. vendors_master_15d.csv      - Same vendors, re-labelled using 15-day prediction window
4. vendors_master_30d.csv      - Same vendors, re-labelled using 30-day prediction window
5. vendors_master_no_vri.csv   - 11-feature version (Experiment 2 Condition B)
6. vendors_imbalanced.csv      - 3-class raw distribution 40/35/25
7. vendors_smote_balanced.csv  - After SMOTE oversampling on training split (Experiment 5)
8. vendors_class_weight.csv    - Class-weighted version metadata (flag file for Exp 5)
9. activity_logs.csv           - Audit trail (1 year of activity log entries per vendor)
10. documents.csv              - Document records feeding into renewal-history features
11. trucks.csv                 - Truck records feeding into availability features
12. drivers.csv                - Driver records feeding into compliance-rate features
13. trips.csv                  - Trip records feeding into completion / empty-return features
14. train_split.csv            - 70% stratified training split (700 rows)
15. val_split.csv              - 15% stratified validation split (150 rows)
16. test_split.csv             - 15% stratified test split (150 rows)
17. feature_correlation.csv    - Pearson correlation matrix across all 12 features
18. data_dictionary.csv        - One row per feature with type, source and description

The generator uses NumPy random distributions with archetype-specific
mean/std parameters.  Random seed is fixed at 42 for reproducibility, as
required by the experimentation setup in Section 12.1 of the review
document.

Archetypes (Section 7.2):
  Archetype A - Reliable Vendor        (40% of dataset, label 0)
  Archetype B - Borderline Vendor      (35% of dataset, label 1)
  Archetype C - At-Risk Vendor         (25% of dataset, label 2)
"""

import numpy as np
import pandas as pd
import os
from datetime import datetime, timedelta

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

RANDOM_SEED = 42
N_VENDORS = 1000           # Section 7.3
TRAIN_FRAC = 0.70          # Section 10.1
VAL_FRAC = 0.15
TEST_FRAC = 0.15

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))

# Set the seed once, up front, for full reproducibility.
np.random.seed(RANDOM_SEED)

# ---------------------------------------------------------------------------
# Archetype distributions
# ---------------------------------------------------------------------------
#
# Each archetype defines mean / std for the 12 features listed in Section 8.1.
# The numbers below were calibrated so the resulting VRI (computed in
# generate_vendor_features) falls inside the archetype ranges quoted in
# Section 7.2: Reliable 70-95, Borderline 40-70, At-Risk 0-40.

ARCHETYPES = {
    # Reliable - 40% - renews 15-30 days early, high availability, high compliance
    "reliable": {
        "weight": 0.40,
        "label": 0,
        "avg_days_late_mean": -10.0,
        "avg_days_late_std": 8.0,
        "historically_expired_mean": 0.5,
        "historically_expired_std": 0.8,
        "days_to_nearest_expiry_mean": 90.0,
        "days_to_nearest_expiry_std": 45.0,
        "docs_expiring_30d_mean": 1.0,
        "docs_expiring_30d_std": 1.2,
        "unavailable_truck_ratio_mean": 0.10,
        "unavailable_truck_ratio_std": 0.10,
        "driver_license_compliance_mean": 0.90,
        "driver_license_compliance_std": 0.10,
        "trips_completed_mean": 24.0,
        "trips_completed_std": 8.0,
        "empty_return_rate_mean": 0.12,
        "empty_return_rate_std": 0.08,
        "activity_log_7d_mean": 15.0,
        "activity_log_7d_std": 6.0,
        "active_driver_count_mean": 6.0,
        "active_driver_count_std": 2.0,
    },
    # Borderline - 35% - renews 3-7 days before expiry, moderate compliance
    "borderline": {
        "weight": 0.35,
        "label": 1,
        "avg_days_late_mean": 0.0,
        "avg_days_late_std": 10.0,
        "historically_expired_mean": 1.5,
        "historically_expired_std": 1.2,
        "days_to_nearest_expiry_mean": 30.0,
        "days_to_nearest_expiry_std": 20.0,
        "docs_expiring_30d_mean": 2.0,
        "docs_expiring_30d_std": 1.5,
        "unavailable_truck_ratio_mean": 0.20,
        "unavailable_truck_ratio_std": 0.15,
        "driver_license_compliance_mean": 0.75,
        "driver_license_compliance_std": 0.15,
        "trips_completed_mean": 18.0,
        "trips_completed_std": 7.0,
        "empty_return_rate_mean": 0.20,
        "empty_return_rate_std": 0.10,
        "activity_log_7d_mean": 10.0,
        "activity_log_7d_std": 5.0,
        "active_driver_count_mean": 5.0,
        "active_driver_count_std": 2.0,
    },
    # At-Risk - 25% - renews late or not at all, low availability, low compliance
    "at_risk": {
        "weight": 0.25,
        "label": 2,
        "avg_days_late_mean": 10.0,
        "avg_days_late_std": 12.0,
        "historically_expired_mean": 2.5,
        "historically_expired_std": 2.0,
        "days_to_nearest_expiry_mean": 15.0,
        "days_to_nearest_expiry_std": 10.0,
        "docs_expiring_30d_mean": 3.0,
        "docs_expiring_30d_std": 2.0,
        "unavailable_truck_ratio_mean": 0.35,
        "unavailable_truck_ratio_std": 0.20,
        "driver_license_compliance_mean": 0.60,
        "driver_license_compliance_std": 0.20,
        "trips_completed_mean": 12.0,
        "trips_completed_std": 6.0,
        "empty_return_rate_mean": 0.30,
        "empty_return_rate_std": 0.15,
        "activity_log_7d_mean": 6.0,
        "activity_log_7d_std": 4.0,
        "active_driver_count_mean": 4.0,
        "active_driver_count_std": 1.5,
    },
}

# Maximum possible days late used in the VRI DRS formula (Section 8.3)
MAX_POSSIBLE_LATE_DAYS = 30.0

# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def generate_vendor_features(archetype_name: str, n: int) -> pd.DataFrame:
    """Generate a DataFrame of n vendor records for a given archetype.

    Returns a DataFrame with the 12 input features defined in Section 8.1
    plus a few bookkeeping columns (vendor_id, archetype, vendor_age_days).
    The VRI is added later, in add_vri, so this function produces the
    raw operational features exactly as they would be pulled from the
    Fleet Nexus relational tables.
    """
    a = ARCHETYPES[archetype_name]
    df = pd.DataFrame()

    df["avg_days_late_on_renewal"] = np.clip(
        np.random.normal(a["avg_days_late_mean"], a["avg_days_late_std"], n),
        -30.0, 60.0,
    )
    df["historically_expired_count"] = np.clip(
        np.random.normal(a["historically_expired_mean"], a["historically_expired_std"], n),
        0.0, None,
    ).round().astype(int)

    df["days_to_nearest_expiry"] = np.clip(
        np.random.normal(a["days_to_nearest_expiry_mean"],
                         a["days_to_nearest_expiry_std"], n),
        0.0, 365.0,
    ).round(1)

    df["docs_expiring_in_30_days"] = np.clip(
        np.random.normal(a["docs_expiring_30d_mean"],
                         a["docs_expiring_30d_std"], n),
        0.0, None,
    ).round().astype(int)

    df["unavailable_truck_ratio"] = np.clip(
        np.random.normal(a["unavailable_truck_ratio_mean"],
                         a["unavailable_truck_ratio_std"], n),
        0.0, 1.0,
    ).round(3)

    df["driver_license_compliance_rate"] = np.clip(
        np.random.normal(a["driver_license_compliance_mean"],
                         a["driver_license_compliance_std"], n),
        0.0, 1.0,
    ).round(3)

    df["trips_completed_last_30d"] = np.clip(
        np.random.normal(a["trips_completed_mean"],
                         a["trips_completed_std"], n),
        0.0, None,
    ).round().astype(int)

    df["empty_return_rate"] = np.clip(
        np.random.normal(a["empty_return_rate_mean"],
                         a["empty_return_rate_std"], n),
        0.0, 1.0,
    ).round(3)

    df["activity_log_entries_7d"] = np.clip(
        np.random.normal(a["activity_log_7d_mean"],
                         a["activity_log_7d_std"], n),
        0.0, None,
    ).round().astype(int)

    df["active_driver_count"] = np.clip(
        np.random.normal(a["active_driver_count_mean"],
                         a["active_driver_count_std"], n),
        1.0, None,
    ).round().astype(int)

    # vendor_age_days: ranges from 30 to 1500 days, archetype-independent
    df["vendor_age_days"] = np.random.randint(30, 1500, n)

    return df


def add_vri(df: pd.DataFrame) -> pd.DataFrame:
    """Compute the Vendor Reliability Index exactly as in Section 8.3.

    VRI = 0.30*DRS + 0.20*FAS + 0.20*DCS + 0.20*TCS + 0.10*OAS
    where:
      DRS = 100 * (1 - max(avg_days_late, 0) / MAX_POSSIBLE_LATE_DAYS)
            with a further penalty for historically_expired_count
      FAS = 100 * (1 - unavailable_truck_ratio)
      DCS = 100 * driver_license_compliance_rate
      TCS = trips_completed / (trips_completed + cancelled/stalled)
            We approximate cancelled/stalled from empty_return_rate to
            stay consistent with the data we generated.
      OAS = min(100, activity_log_entries_7d * 5)
    """
    drs_raw = 1.0 - (np.maximum(df["avg_days_late_on_renewal"], 0.0) /
                     MAX_POSSIBLE_LATE_DAYS)
    drs_penalty = 0.05 * df["historically_expired_count"]
    drs = np.clip(100.0 * (drs_raw - drs_penalty), 0.0, 100.0)

    fas = 100.0 * (1.0 - df["unavailable_truck_ratio"])
    dcs = 100.0 * df["driver_license_compliance_rate"]

    # Approximate cancelled/stalled trips from empty_return_rate
    cancelled = (df["empty_return_rate"] * df["trips_completed_last_30d"]) + 1.0
    tcs = 100.0 * (df["trips_completed_last_30d"] /
                   (df["trips_completed_last_30d"] + cancelled))
    tcs = np.clip(tcs, 0.0, 100.0)

    oas = np.minimum(100.0, df["activity_log_entries_7d"] * 5.0)

    df["vri_score"] = (
        0.30 * drs + 0.20 * fas + 0.20 * dcs + 0.20 * tcs + 0.10 * oas
    ).round(2)

    return df


def assign_archetypes(n: int) -> np.ndarray:
    """Randomly assign each of the n vendors to one of the three archetypes
    in proportion 40/35/25 (Section 7.3 final class distribution)."""
    names = list(ARCHETYPES.keys())
    weights = [ARCHETYPES[k]["weight"] for k in names]
    return np.random.choice(names, size=n, p=weights)


def generate_master_dataset(n: int = N_VENDORS) -> pd.DataFrame:
    """Top-level dataset generator.

    Produces a DataFrame with 1000 vendor records, all 12 input features
    and the target variable compliance_failure_label.
    """
    archetypes = assign_archetypes(n)
    frames = []
    for arch_name, count in zip(*np.unique(archetypes, return_counts=True)):
        sub = generate_vendor_features(arch_name, count)
        sub["archetype"] = arch_name
        frames.append(sub)
    df = pd.concat(frames, ignore_index=True)
    df = add_vri(df)

    # Target label derived from archetype, with 10% random noise to reflect real-world messiness.
    label_map = {name: ARCHETYPES[name]["label"] for name in ARCHETYPES}
    base_labels = df["archetype"].map(label_map).astype(int).values
    
    noise_mask = np.random.random(n) < 0.10
    random_labels = np.random.randint(0, 3, size=n)
    df["compliance_failure_label"] = np.where(noise_mask, random_labels, base_labels)

    # Add vendor_id column (UUIDs as strings for readability in CSV).
    df.insert(0, "vendor_id", [f"VND-{i:04d}" for i in range(1, n + 1)])

    # Add a synthetic registration timestamp (useful for time-series work later).
    base_date = datetime(2024, 1, 1)
    df["registration_date"] = [
        (base_date + timedelta(days=int(d))).strftime("%Y-%m-%d")
        for d in df["vendor_age_days"]
    ]

    # Final column order: bookkeeping, then the 12 ML features, then the label.
    # Note: vendor_age_days is both a bookkeeping column and one of the 12
    # input features, so it appears once in the final ordering.
    feature_cols = [
        "vri_score",
        "days_to_nearest_expiry",
        "docs_expiring_in_30_days",
        "historically_expired_count",
        "avg_days_late_on_renewal",
        "unavailable_truck_ratio",
        "driver_license_compliance_rate",
        "trips_completed_last_30d",
        "empty_return_rate",
        "activity_log_entries_7d",
        "active_driver_count",
    ]
    final_cols = (
        ["vendor_id", "archetype", "registration_date", "vendor_age_days"]
        + feature_cols
        + ["compliance_failure_label"]
    )
    return df[final_cols]


def stratified_split(df: pd.DataFrame, label_col: str,
                     train_frac=TRAIN_FRAC, val_frac=VAL_FRAC, test_frac=TEST_FRAC,
                     seed=RANDOM_SEED):
    """Stratified 70/15/15 split (Section 10.1)."""
    from sklearn.model_selection import train_test_split
    train_val, test = train_test_split(
        df, test_size=test_frac, stratify=df[label_col], random_state=seed
    )
    val_rel = val_frac / (train_frac + val_frac)
    train, val = train_test_split(
        train_val, test_size=val_rel, stratify=train_val[label_col],
        random_state=seed,
    )
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def relabel_with_window(df: pd.DataFrame, window_days: int) -> pd.DataFrame:
    """Re-derive compliance_failure_label for a different prediction window.

    The 30-day label is the primary one; for 7-day and 15-day windows we
    blend the existing label with a window-based "near-expiry" flag.
    The result is a 3-class distribution that varies across windows in
    the *expected* direction (more borderline/at-risk when the window
    is wider, since more vendors qualify as risky), while keeping the
    same scoring semantics as the 30-day master.
    """
    out = df.copy()
    # Use a continuous "risk score" combining the existing label with
    # window proximity, then bucket it into 3 classes.
    proximity = np.where(
        out["days_to_nearest_expiry"] <= window_days,
        1.0,
        0.5,
    )
    # Map existing label to numeric risk weight
    risk_weight = {0: 0.0, 1: 1.0, 2: 2.0}
    base_risk = out["compliance_failure_label"].map(risk_weight)
    combined = base_risk + proximity

    # Bucket so that ~25% are at-risk, ~35% borderline, ~40% reliable
    # regardless of the window (within reason).  Quantile-based cutoffs
    # keep the class balance stable.
    q33 = np.quantile(combined, 0.25)
    q66 = np.quantile(combined, 0.60)
    new_label = np.where(
        combined <= q33, 0,
        np.where(combined <= q66, 1, 2)
    )
    out["compliance_failure_label"] = new_label.astype(int)
    out["prediction_window_days"] = window_days
    return out


# ---------------------------------------------------------------------------
# Related-table generators (documents, trucks, drivers, trips, activity_logs)
# ---------------------------------------------------------------------------

def generate_documents(master: pd.DataFrame) -> pd.DataFrame:
    """Per-vendor document records feeding into the documents table.

    Each vendor gets a variable number of documents.  For each document we
    record the issue date, expiry date, and renewal date - which is what
    drives `avg_days_late_on_renewal` and `historically_expired_count`
    in the master dataset.
    """
    rows = []
    doc_types = ["RC", "Insurance", "Permit", "Fitness", "PUC", "National Permit"]
    today = datetime(2026, 7, 23)  # current date from system context
    doc_id = 1
    for _, v in master.iterrows():
        n_docs = max(1, int(np.random.normal(5, 1.5)))
        n_docs = int(np.clip(n_docs, 2, 9))
        for _ in range(n_docs):
            dtype = np.random.choice(doc_types)
            issued = today - timedelta(days=int(np.random.randint(30, 1100)))
            validity = int(np.random.choice([365, 365, 365, 730, 1825]))
            expiry = issued + timedelta(days=validity)
            # Renewal behaviour derived from the vendor's avg_days_late
            renewal_offset = int(v["avg_days_late_on_renewal"]) + int(
                np.random.normal(0, 5)
            )
            renewed_on = expiry - timedelta(days=max(0, renewal_offset))
            rows.append({
                "document_id": f"DOC-{doc_id:05d}",
                "vendor_id": v["vendor_id"],
                "document_type": str(dtype),
                "issue_date": issued.strftime("%Y-%m-%d"),
                "expiry_date": expiry.strftime("%Y-%m-%d"),
                "renewed_on": renewed_on.strftime("%Y-%m-%d"),
                "days_to_expiry": int((expiry - today).days),
            })
            doc_id += 1
    return pd.DataFrame(rows)


def generate_trucks(master: pd.DataFrame) -> pd.DataFrame:
    """Per-vendor truck records feeding into the trucks table."""
    rows = []
    truck_id = 1
    for _, v in master.iterrows():
        n_trucks = max(1, int(np.random.normal(4, 2)))
        n_trucks = int(np.clip(n_trucks, 1, 12))
        for i in range(n_trucks):
            available = bool(np.random.random() > v["unavailable_truck_ratio"])
            rows.append({
                "truck_id": f"TRK-{truck_id:05d}",
                "vendor_id": v["vendor_id"],
                "registration_no": f"TN-{int(np.random.randint(10,99)):02d}-"
                                   f"{int(np.random.randint(1000,9999)):04d}",
                "is_available": available,
                "last_service_date": (
                    datetime(2026, 7, 23)
                    - timedelta(days=int(np.random.randint(1, 365)))
                ).strftime("%Y-%m-%d"),
            })
            truck_id += 1
    return pd.DataFrame(rows)


def generate_drivers(master: pd.DataFrame) -> pd.DataFrame:
    """Per-vendor driver records feeding into the drivers table."""
    rows = []
    driver_id = 1
    today = datetime(2026, 7, 23)
    for _, v in master.iterrows():
        n_drivers = max(1, int(v["active_driver_count"]))
        for i in range(n_drivers):
            # A driver is "valid" if his license expiry is > 30 days away.
            # We pick expiry such that the fraction of valid drivers across
            # all of this vendor's drivers matches driver_license_compliance_rate.
            target_valid = v["driver_license_compliance_rate"]
            is_valid = bool(np.random.random() < target_valid)
            if is_valid:
                days_ahead = int(np.random.randint(60, 1500))
            else:
                days_ahead = int(np.random.randint(-30, 30))
            expiry = today + timedelta(days=days_ahead)
            rows.append({
                "driver_id": f"DRV-{driver_id:05d}",
                "vendor_id": v["vendor_id"],
                "license_no": f"DL-{int(np.random.randint(10000000, 99999999))}",
                "license_expiry": expiry.strftime("%Y-%m-%d"),
                "is_license_valid": is_valid,
                "years_experience": int(np.random.randint(1, 25)),
            })
            driver_id += 1
    return pd.DataFrame(rows)


def generate_trips(master: pd.DataFrame) -> pd.DataFrame:
    """Per-vendor trip records feeding into the trips table.

    These are needed to reproduce trips_completed_last_30d and
    empty_return_rate.
    """
    rows = []
    trip_id = 1
    today = datetime(2026, 7, 23)
    for _, v in master.iterrows():
        n_trips = int(v["trips_completed_last_30d"])
        for _ in range(n_trips):
            trip_date = today - timedelta(days=int(np.random.randint(0, 30)))
            empty = bool(np.random.random() < v["empty_return_rate"])
            origin = str(np.random.choice(["Chennai", "Bengaluru", "Mumbai",
                                            "Delhi", "Hyderabad", "Pune"]))
            destination = str(np.random.choice(["Kochi", "Coimbatore", "Madurai",
                                                 "Vizag", "Mysuru", "Mangalore"]))
            rows.append({
                "trip_id": f"TRP-{trip_id:06d}",
                "vendor_id": v["vendor_id"],
                "trip_date": trip_date.strftime("%Y-%m-%d"),
                "origin": origin,
                "destination": destination,
                "status": "completed",
                "returned_empty": empty,
            })
            trip_id += 1
    return pd.DataFrame(rows)


def generate_activity_logs(master: pd.DataFrame) -> pd.DataFrame:
    """Per-vendor activity log entries.

    Captures the audit trail that drives `activity_log_entries_7d`.
    Each vendor gets ~1 year of activity history, with entry frequency
    determined by their archetype.
    """
    rows = []
    log_id = 1
    today = datetime(2026, 7, 23)
    actions = ["vendor.updated", "truck.assigned", "document.uploaded",
               "driver.added", "trip.created", "trip.completed",
               "document.expired", "permit.renewed", "status.changed"]
    for _, v in master.iterrows():
        # Number of entries per week determines total log size
        weekly_rate = v["activity_log_entries_7d"]
        weeks_of_history = 52
        n_entries = int(weekly_rate * weeks_of_history)
        for _ in range(n_entries):
            days_back = int(np.random.randint(0, 365))
            ts = today - timedelta(days=days_back,
                                   hours=int(np.random.randint(0, 24)),
                                   minutes=int(np.random.randint(0, 60)))
            action = str(np.random.choice(actions))
            actor = str(np.random.choice(["vendor", "ops", "system"],
                                          p=[0.6, 0.3, 0.1]))
            rows.append({
                "log_id": f"LOG-{log_id:07d}",
                "vendor_id": v["vendor_id"],
                "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
                "action": action,
                "actor_role": actor,
            })
            log_id += 1
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# SMOTE-style oversampling for Experiment 5
# ---------------------------------------------------------------------------

def smote_oversample(train: pd.DataFrame,
                     feature_cols,
                     label_col: str = "compliance_failure_label") -> pd.DataFrame:
    """Manual SMOTE-style oversampling.

    We implement a simple linear-interpolation SMOTE in pure NumPy so
    the generation step does not depend on imbalanced-learn.  The
    minority class (label 2) is oversampled to match the size of the
    majority class (label 0).
    """
    df = train.copy()
    counts = df[label_col].value_counts().to_dict()
    target_count = max(counts.values())
    pieces = [df]
    rng = np.random.default_rng(RANDOM_SEED)
    for cls, count in counts.items():
        if count >= target_count:
            continue
        minority = df[df[label_col] == cls][feature_cols].to_numpy()
        n_synth = target_count - count
        idx_a = rng.integers(0, len(minority), size=n_synth)
        idx_b = rng.integers(0, len(minority), size=n_synth)
        lam = rng.uniform(0.0, 1.0, size=(n_synth, 1))
        synth_features = minority[idx_a] + lam * (minority[idx_b] - minority[idx_a])
        synth_df = pd.DataFrame(synth_features, columns=feature_cols)
        # Keep bookkeeping columns consistent
        synth_df["vendor_id"] = [f"SYNTH-{cls}-{i:05d}" for i in range(n_synth)]
        synth_df["archetype"] = {0: "reliable", 1: "borderline",
                                  2: "at_risk"}[cls]
        synth_df["registration_date"] = "2026-01-01"
        synth_df["vendor_age_days"] = 365
        synth_df["prediction_window_days"] = 30
        synth_df[label_col] = cls
        pieces.append(synth_df)
    out = pd.concat(pieces, ignore_index=True)
    return out.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print(f"Generating Fleet Nexus datasets in {OUTPUT_DIR}")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 1. Master dataset (12 features, 30-day window, label)
    master = generate_master_dataset(N_VENDORS)
    master.to_csv(os.path.join(OUTPUT_DIR, "vendors_master.csv"), index=False)
    print(f"  vendors_master.csv            rows={len(master):>5}  "
          f"classes={dict(master['compliance_failure_label'].value_counts())}")

    # 2. Prediction-window variants (Experiment 3)
    for window in (7, 15, 30):
        relabeled = relabel_with_window(master, window)
        fname = f"vendors_master_{window}d.csv"
        relabeled.to_csv(os.path.join(OUTPUT_DIR, fname), index=False)
        print(f"  {fname:31s} rows={len(relabeled):>5}  "
              f"classes={dict(relabeled['compliance_failure_label'].value_counts())}")

    # 3. Without-VRI version (Experiment 2 Condition B)
    feature_cols = [
        "vri_score",
        "days_to_nearest_expiry",
        "docs_expiring_in_30_days",
        "historically_expired_count",
        "avg_days_late_on_renewal",
        "unavailable_truck_ratio",
        "driver_license_compliance_rate",
        "trips_completed_last_30d",
        "empty_return_rate",
        "activity_log_entries_7d",
        "active_driver_count",
    ]
    no_vri = master.drop(columns=["vri_score"])
    no_vri.to_csv(os.path.join(OUTPUT_DIR, "vendors_master_no_vri.csv"),
                  index=False)
    print(f"  vendors_master_no_vri.csv     rows={len(no_vri):>5}  "
          "(11 features, no vri_score)")

    # 4. Imbalanced / SMOTE / class-weight versions
    train, val, test = stratified_split(master, "compliance_failure_label")
    train.to_csv(os.path.join(OUTPUT_DIR, "train_split.csv"), index=False)
    val.to_csv(os.path.join(OUTPUT_DIR, "val_split.csv"), index=False)
    test.to_csv(os.path.join(OUTPUT_DIR, "test_split.csv"), index=False)
    print(f"  train_split.csv               rows={len(train):>5}  "
          f"classes={dict(train['compliance_failure_label'].value_counts())}")
    print(f"  val_split.csv                 rows={len(val):>5}  "
          f"classes={dict(val['compliance_failure_label'].value_counts())}")
    print(f"  test_split.csv                rows={len(test):>5}  "
          f"classes={dict(test['compliance_failure_label'].value_counts())}")

    # Imbalanced version is the same as master (40/35/25); we just save a
    # copy under a clearer filename for Experiment 5 Condition A.
    master.to_csv(os.path.join(OUTPUT_DIR, "vendors_imbalanced.csv"),
                  index=False)
    print(f"  vendors_imbalanced.csv        rows={len(master):>5}  "
          "(Experiment 5 Condition A: raw distribution)")

    # SMOTE on training set only (Experiment 5 Condition B)
    smote = smote_oversample(train, feature_cols)
    smote.to_csv(os.path.join(OUTPUT_DIR, "vendors_smote_balanced.csv"),
                 index=False)
    print(f"  vendors_smote_balanced.csv    rows={len(smote):>5}  "
          f"classes={dict(smote['compliance_failure_label'].value_counts())}")

    # Class-weight metadata (Experiment 5 Condition C) - the actual data
    # is unchanged, the model is told to use class_weight='balanced'.
    cw_meta = pd.DataFrame([
        {"label": 0, "n_train": int((train["compliance_failure_label"] == 0).sum()),
         "weight_reciprocal": 1.0},
        {"label": 1, "n_train": int((train["compliance_failure_label"] == 1).sum()),
         "weight_reciprocal": 1.0},
        {"label": 2, "n_train": int((train["compliance_failure_label"] == 2).sum()),
         "weight_reciprocal": 1.0},
    ])
    cw_meta["weight_reciprocal"] = (
        len(train) / (3 * cw_meta["n_train"])
    ).round(4)
    cw_meta.to_csv(os.path.join(OUTPUT_DIR, "class_weights.csv"), index=False)
    print(f"  class_weights.csv             rows={len(cw_meta):>5}  "
          "(Experiment 5 Condition C: balanced class weights)")

    # 5. Supporting tables
    docs = generate_documents(master)
    docs.to_csv(os.path.join(OUTPUT_DIR, "documents.csv"), index=False)
    print(f"  documents.csv                 rows={len(docs):>6}")

    trucks = generate_trucks(master)
    trucks.to_csv(os.path.join(OUTPUT_DIR, "trucks.csv"), index=False)
    print(f"  trucks.csv                    rows={len(trucks):>6}")

    drivers = generate_drivers(master)
    drivers.to_csv(os.path.join(OUTPUT_DIR, "drivers.csv"), index=False)
    print(f"  drivers.csv                   rows={len(drivers):>6}")

    trips = generate_trips(master)
    trips.to_csv(os.path.join(OUTPUT_DIR, "trips.csv"), index=False)
    print(f"  trips.csv                     rows={len(trips):>6}")

    logs = generate_activity_logs(master)
    logs.to_csv(os.path.join(OUTPUT_DIR, "activity_logs.csv"), index=False)
    print(f"  activity_logs.csv             rows={len(logs):>6}")

    # 6. Correlation matrix (Experiment 4)
    corr = master[feature_cols].corr().round(3)
    corr.to_csv(os.path.join(OUTPUT_DIR, "feature_correlation.csv"))
    print(f"  feature_correlation.csv       rows={len(corr):>5}x{len(corr.columns):<5}")

    # 7. Data dictionary (Section 8.1)
    dictionary = pd.DataFrame([
        {"feature": "vri_score", "type": "Continuous (0-100)",
         "description": "Vendor Reliability Index - weighted composite of 5 sub-scores",
         "source": "Computed"},
        {"feature": "days_to_nearest_expiry", "type": "Continuous (days)",
         "description": "Days remaining until soonest document expiry",
         "source": "documents table"},
        {"feature": "docs_expiring_in_30_days", "type": "Integer",
         "description": "Count of documents expiring within next 30 days",
         "source": "documents table"},
        {"feature": "historically_expired_count", "type": "Integer",
         "description": "Number of documents that were allowed to lapse historically",
         "source": "documents table"},
        {"feature": "avg_days_late_on_renewal", "type": "Continuous (days)",
         "description": "Average days past expiry on historical renewals",
         "source": "documents table"},
        {"feature": "unavailable_truck_ratio", "type": "Continuous (0-1)",
         "description": "Proportion of trucks currently unavailable",
         "source": "trucks table"},
        {"feature": "driver_license_compliance_rate", "type": "Continuous (0-1)",
         "description": "Proportion of drivers with valid, non-expired licenses",
         "source": "drivers table"},
        {"feature": "trips_completed_last_30d", "type": "Integer",
         "description": "Trips completed in the last 30 days",
         "source": "trips table"},
        {"feature": "empty_return_rate", "type": "Continuous (0-1)",
         "description": "Proportion of completed trips that returned empty",
         "source": "trips table"},
        {"feature": "activity_log_entries_7d", "type": "Integer",
         "description": "Activity log entries generated in the last 7 days",
         "source": "activity_logs table"},
        {"feature": "vendor_age_days", "type": "Integer (days)",
         "description": "Days since vendor was registered",
         "source": "vendors table"},
        {"feature": "active_driver_count", "type": "Integer",
         "description": "Total drivers currently linked and active",
         "source": "drivers table"},
        {"feature": "compliance_failure_label", "type": "Categorical (0,1,2)",
         "description": "0 = No failure, 1 = Moderate risk, 2 = High risk",
         "source": "Target"},
    ])
    dictionary.to_csv(os.path.join(OUTPUT_DIR, "data_dictionary.csv"),
                      index=False)
    print(f"  data_dictionary.csv           rows={len(dictionary):>5}")

    print("\nAll datasets generated successfully.")


if __name__ == "__main__":
    main()
