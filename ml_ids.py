#!/usr/bin/env python3
"""ML-Based Intrusion Detection System (IDS) prototype for CSIT 2033.

WHAT IT DOES
    Reads recorded network-traffic datasets (CIC-IDS2017, NSL-KDD, KDD Cup
    1999, UNSW-NB15 and unknown layouts), maps every file onto one canonical
    schema, trains and compares Random Forest, a linear SVM and a neural
    network (plus an Isolation Forest, a rule-based detector and a dummy
    baseline), evaluates them on held-out data, and writes an HTML report,
    JSON/CSV metrics and PNG charts. Prediction is offline and prevention is
    simulated: the tool recommends "alert" or "block" but never touches a
    firewall or network setting.

COMMANDS
    selftest   Offline checks on synthetic data (no Kaggle files needed).
    inspect    Ingestion only: format, encoding, header, rows, column mapping,
               label column and label distribution for every file.
    train      Ingest, train, evaluate, save models and write the report.
    evaluate   Score a saved model on a new labeled file.
    predict    Score unlabeled records and write an alerts CSV.

QUICK START (Google Colab)
    Open ML_IDS_Project.ipynb and choose Runtime > Run all. The notebook
    mounts Google Drive, writes this file, runs the self-test and then the
    commands below. Put each Kaggle download in its own subfolder of
    MyDrive/ML_IDS/data (for example data/NSL-KDD, data/KDD99,
    data/CIC-IDS2017). Zip and .gz files can stay compressed.

QUICK START (Windows, Python 3.11 or newer; use "py" instead of "python")
    py -m pip install skops==0.16.0
    py ml_ids.py selftest
    py ml_ids.py inspect --data ML_IDS\\data
    py ml_ids.py train --data ML_IDS\\data
    py ml_ids.py evaluate --file new_labeled.csv
    py ml_ids.py predict --file new_traffic.csv

COMMON OPTIONS
    --project-dir DIR   Project folder (default: MyDrive/ML_IDS in Colab,
                        ./ML_IDS elsewhere). Results, models and layout
                        proposals are written only inside this folder.
    --debug             Show full error details and stack traces.

CONFIRMING A LABEL COLUMN
    For a layout the tool has never seen, it profiles the columns and saves a
    proposal to <project>/proposals/layout_<fingerprint>.json. If the label
    column is uncertain, train stops and names the candidates. Confirm one
    with --label-column NAME (the proposal is then marked confirmed and
    reused automatically), or edit the JSON file and set "confirmed": true.
    For a 0/1 label whose meaning is unclear, add --benign-value 0 (or 1).

ALERT THRESHOLDS
    Random Forest flags a record when its total attack probability reaches
    an alert threshold chosen separately for each dataset, on training and
    validation data only. It starts at 0.5, is raised when the false-positive
    rate there already passes the cap, and otherwise is lowered only as far
    as the detection target needs. A new file's dataset is unknown, so
    evaluate and predict use each schema group's default threshold; add
    --dataset NAME to use one training dataset's own threshold instead.

SPLITS AND FINAL MODELS
    Official train/test files are used as published. Any other dataset is
    split 80/20 into training and test records, stratified by class. In both
    cases about 18% of the training records become validation data. Every
    choice (features, model settings, alert thresholds, the neural network's
    stopping epoch, the selected model) is made on training and validation
    data; then Random Forest, the Isolation Forest and the neural network are
    retrained on training plus validation data, keeping those choices, and
    the test records are scored once. The linear SVM keeps its fit from
    selection, because a second fit would push a full run past the time
    budget.

DATA CLEANING
    Exact duplicates are removed from training data (official test files stay
    whole), identical records with conflicting labels take the label they
    carry most often, and training records that repeat another dataset's test
    records are dropped. Random Forest trains on all of its capped rows unless
    the time budget would run out; the report's data-cleaning table gives the
    counts for every dataset.

OUTPUTS (one timestamped folder per run under <project>/results)
    report.html (self-contained, prints cleanly to PDF; its headline section
    includes an accuracy trend across the earlier official-split runs in the
    results folder), metrics.json, metrics.csv, model_comparison.csv,
    charts/*.png, run_config.json and run.log. Models are saved under
    <project>/models/<schema group>/.

SECURITY NOTES
    Every input file, archive, proposal, saved model and earlier run's
    metrics file is treated as untrusted. Archives are read with size,
    member-count, central-directory and compression-ratio limits; members are
    never written under their own names. Text files are read with line-length
    and chunk-size limits, Parquet files with metadata and decoded-size limits
    (and only with pyarrow 14.0.1 or newer). Models are saved with skops and
    loaded only from the tool's models folder, after archive-size, SHA-256 and
    trusted-type checks, and only with skops 0.13.0 or newer. Pickle files are
    never loaded. The text-pattern features run in linear time, so no input
    can make them stall. Outputs are written to new files that replace the
    old ones, so a planted symbolic link is never followed. Every CSV the tool
    writes is protected against spreadsheet formula injection, the HTML
    report escapes all input-derived text and forbids scripts, control
    characters from input files are escaped in the console and the run log,
    and proposals and summaries never copy IP addresses, URLs, payloads or
    other free text from the data.

Only the standard library plus pandas, NumPy, scikit-learn, SciPy,
matplotlib, joblib, pyarrow (all preinstalled in Colab) and skops are used.
"""

from __future__ import annotations

import argparse
import base64
import bisect
import codecs
import contextlib
import copy
import csv
import datetime as _dt
import gzip
import hashlib
import heapq
import html
import io
import json
import logging
import math
import numbers
import os
import platform
import re
import secrets
import shutil
import sys
import tempfile
import time
import traceback
import warnings
import zipfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Optional, Sequence

import numpy as np
import pandas as pd

# The non-interactive "Agg" backend must be selected before pyplot is imported.
# It renders straight to PNG files, so the script never needs a display and
# behaves the same in Colab, on a server, and in a Windows console.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (import after backend choice)
from matplotlib import patheffects  # noqa: E402

from sklearn.base import clone  # noqa: E402
from sklearn.calibration import CalibratedClassifierCV  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.dummy import DummyClassifier  # noqa: E402
from sklearn.ensemble import IsolationForest, RandomForestClassifier  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import ParameterSampler, train_test_split  # noqa: E402
from sklearn.neural_network import MLPClassifier  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import (  # noqa: E402
    FunctionTransformer,
    OneHotEncoder,
    StandardScaler,
)
from sklearn.svm import LinearSVC  # noqa: E402

__version__ = "1.4.0"
TOOL_NAME = "ml_ids"


# =============================================================================
# SECTION 1. SETTINGS
# Everything you are likely to change lives here. Command-line options
# override the values marked "CLI" for a single run.
# =============================================================================

RANDOM_SEED = 42  # CLI --seed. Fixed so every run is reproducible.

# Default project folder. In Colab the notebook passes MyDrive/ML_IDS so that
# data, results and models survive a runtime reset.
COLAB_PROJECT_DIR = "/content/drive/MyDrive/ML_IDS"
LOCAL_PROJECT_DIR = "ML_IDS"
PROJECT_SUBDIRS = ("data", "results", "models", "proposals")

SETTINGS: dict[str, Any] = {
    # --- Sampling caps. Sized so a full run on CIC-IDS2017 + NSL-KDD +
    # KDD Cup 1999 + one more dataset finishes in about 30 minutes on Colab's
    # standard CPU runtime (about 12 GB RAM, 2 cores).
    "max_rows_per_file": 500_000,     # CLI. Stratified sample kept per file.
    "max_test_rows_per_file": 1_000_000,  # Official test files are kept whole
                                      # (duplicates included) up to this size,
                                      # so results stay comparable with
                                      # published benchmark numbers.
    "max_rows_per_class": 30_000,     # CLI. Training rows per class for the
                                      # linear SVM (the neural network has its own
                                      # cap in MODEL_SETTINGS). Both are slow on
                                      # large data.
    "rf_max_rows_per_class": 200_000,  # CLI. Training rows per class for Random
                                      # Forest, which is fast enough to use far
                                      # more data. Also the per-label cap per file
                                      # while reading.
    "time_budget_minutes": 30.0,      # CLI. Overall budget for one train run.
    "chunk_rows": 100_000,            # Rows read at a time (bounds memory).
    "min_class_rows": 30,             # CLI. Smaller classes are merged/excluded.
    "rare_class_action": "merge",     # "merge" into unknown_attack, or "exclude".
    # --- Splitting. A dataset without official train/test files is split
    # 80/20 into training and test records, stratified by class. Validation
    # rows are then taken out of the training records, the same share an
    # official training file gives up. Every choice is made on training and
    # validation data; then the final models are retrained on training plus
    # validation data and the test records are scored once.
    "split_test": 0.20,               # Test share of a dataset the tool splits.
    "split_validation_share": 0.15 / 0.85,  # Share of the training records (about
                                      # 17.6%) used as validation data.
    "max_val_rows": 60_000,           # Validation sample used for tuning.
    # Models retrained on training plus validation data once every choice is
    # made. The linear SVM keeps its fit from selection (training split only):
    # on UNSW-NB15 alone it takes 8 to 9.5 minutes in Colab, and fitting it a
    # second time would push a full six-dataset run past the 50-minute budget.
    "final_retrain_models": ("random_forest", "isolation_forest", "mlp", "dummy"),
    # --- Training controls and stopping rules.
    "learning_curve_fractions": (0.10, 0.25, 0.50, 1.00),
    "learning_curve_min_gain": 0.005,  # A gain below +0.5 points = plateau
                                      # (reported only: Random Forest trains on
                                      # all of its capped rows unless the time
                                      # budget would run out).
    "selection_metric": "macro_f1",   # CLI. macro_f1, weighted_f1, accuracy.
    "tuning_iterations": 5,           # Randomized-search candidates per model.
    "tuning_max_rows": 25_000,        # Rows used to compare tuning candidates.
    "n_jobs": -1,                     # CLI. CPU cores for Random Forest.
    # --- Explanations and reporting.
    "permutation_max_rows": 3_000,
    "permutation_repeats": 3,
    "max_cross_dataset_pairs": 4,
    "trend_max_runs": 20,             # Latest official-split runs in the trend chart.
    "top_features_in_chart": 20,
    # --- Ingestion decisions.
    "group_similarity": 0.80,         # Jaccard similarity to share a group.
    "duplicate_containment": 0.98,    # File is a copy if >= 98% of its records
                                      # also appear in another file.
    "on_uncertain_label": "stop",     # CLI --skip-uncertain sets "skip".
    "max_label_cardinality": 100,     # More distinct values cannot be a label.
    "label_proxy_threshold": 0.98,    # A feature that alone predicts the label
                                      # with this macro-F1 (on held-out training
                                      # rows) is treated as a label proxy and
                                      # dropped. Set to 1.01 to disable.
    "sniff_bytes": 2_000_000,         # Bytes read to detect format/encoding.
    "profile_rows": 20_000,           # Rows profiled for unknown layouts.
    "label_scan_windows": 200,        # A label-named column with one value in
                                      # the profiled rows (a file sorted by
                                      # label) is checked across the whole file:
                                      # Parquet reads the column in full, plain
                                      # text samples this many spots.
    # --- Random Forest alert threshold. A record is flagged when its total
    # attack probability (1 - benign probability) reaches the threshold. Each
    # dataset's threshold starts at 0.5. If the false-positive rate on
    # threshold-selection data is already above the cap there, the threshold
    # is raised until it meets the cap; otherwise it is lowered only as far as
    # needed to reach the detection target, never so far that it passes the cap.
    "detection_target": 0.90,         # CLI. Detection rate to aim for.
    "fpr_cap": 0.10,                  # CLI. Highest false-positive rate allowed.
    "threshold_folds": 5,             # Folds when attack types are held out.
    "threshold_trees": 60,            # Trees per fold model (speed over polish).
    "threshold_max_rows_per_class": 60_000,  # Rows per class in those folds.
    "report_thresholds": (0.5, 0.3, 0.2, 0.1),  # Rows of the trade-off table.
    "novel_min_rows": 30,             # Fewer never-seen attack records than this
                                      # are too few to describe in the report.
    "fp_source_max_rows": 20_000,     # Benign rows per file in the report's check
                                      # of where false positives come from.
    # --- Same-distribution evaluation (off by default): ignore official
    # train/test files and split every dataset 80/20 at random. Test attacks
    # are then the same types seen in training. Results are labeled as such
    # and kept apart from official-split results.
    "same_distribution": False,       # CLI --same-distribution.
    # --- Derived feature families are kept only if they improve the
    # cross-validated ROC AUC on the training split by at least this much.
    "family_cv_rows": 20_000,
    "family_min_gain": 0.002,
    # --- Prediction.
    "block_threshold": 0.90,          # CLI. Attack probability to say "block".
    "eval_min_feature_coverage": 0.90,  # New files must have 90% of features.
    # --- One-hot encoding of categorical features.
    "onehot_min_frequency": 10,       # Rarer categories share one column.
    "onehot_max_categories": 40,      # Width cap per categorical feature.
}

# File-name patterns (matched against the file's own name, not its folder)
# that mark a dataset's official test files. When a dataset folder holds both
# test-pattern files and other labeled files, the official split is honored
# instead of the 80/20 split. Only a file named exactly "corrected" is KDD
# Cup 1999's test set; kddcup.data.corrected and kddcup.data_10_percent_corrected
# are training data with corrected labels.
TEST_FILE_PATTERNS = (r"test", r"^corrected(\.[a-z0-9]+)*$")
TRAIN_FILE_PATTERNS = (r"train",)

# Security limits. Every input is untrusted. The limits are high enough for
# the real datasets: the full KDD Cup 1999 file expands about 40x from 18 MB
# to 743 MB (4.9 million rows), the largest CIC-IDS2017 CSV is about 270 MB,
# the longest line in any of the six datasets is under 2,000 characters, and
# the largest Parquet file (about 585,000 rows) decodes to well under 1 GB.
SECURITY_LIMITS: dict[str, int] = {
    "max_input_file_bytes": 4 * 1024 ** 3,      # On-disk size of one input.
    "max_uncompressed_bytes": 4 * 1024 ** 3,    # One decompressed stream or
                                                 # one decoded Parquet file.
    "max_archive_total_bytes": 8 * 1024 ** 3,   # All members of one zip.
    "max_archive_members": 2_000,
    "max_zip_directory_bytes": 16 * 1024 ** 2,  # A zip's central directory,
                                                 # checked before it is parsed.
    "max_compression_ratio": 200,                # KDD Cup 1999 is about 41x.
    "ratio_check_after_bytes": 8 * 1024 ** 2,   # Ignore ratio on tiny files.
    "max_archive_depth": 2,                      # zip > zip or zip > gz only.
    "max_rows_per_file": 20_000_000,             # Hard ceiling while reading.
    "max_columns": 1_000,
    "max_files": 5_000,
    "max_line_chars": 1024 ** 2,                 # One line of a text file.
    "max_chunk_chars": 1024 ** 3,                # Text read for one chunk of rows.
    "max_parquet_footer_bytes": 64 * 1024 ** 2,  # A Parquet file's metadata.
    "max_proposal_bytes": 1_000_000,
    "max_model_bytes": 2 * 1024 ** 3,
    "max_model_members": 100_000,                # Arrays inside one .skops file.
    "max_manifest_bytes": 5_000_000,
    "max_trend_metrics_bytes": 50_000_000,       # One earlier run's metrics.json.
}

# Oldest library versions the tool accepts where an older version has a
# known flaw this tool could reach. pyarrow before 14.0.1 can run code hidden
# in a Parquet file (CVE-2023-47248). skops before 0.12.0 lets a crafted model
# file get past its trusted-type check (CVE-2025-54412, CVE-2025-54413), and
# before 0.13.0 has another code-execution path (CVE-2025-54886).
MIN_SAFE_VERSIONS: dict[str, str] = {"pyarrow": "14.0.1", "skops": "0.13.0"}

# Types that skops may rebuild when loading a saved model, beyond the types
# skops already trusts (public scikit-learn estimators and NumPy ufuncs).
# Loading refuses any file that needs a type outside this explicit list.
TRUSTED_MODEL_TYPES = (
    "numpy.dtype",
    "numpy.nan_to_num",
    "sklearn.tree._tree.Tree",
    "sklearn.calibration._CalibratedClassifier",
    "sklearn.calibration._SigmoidCalibration",
    "sklearn.compose._column_transformer._RemainderColsList",
    "sklearn.neural_network._stochastic_optimizers.AdamOptimizer",
    "sklearn.neural_network._stochastic_optimizers.SGDOptimizer",
)

# Data-file extensions the tool reads. Files with no extension are sniffed
# (KDD Cup 1999 ships "corrected" and "kddcup.data" without one).
DATA_EXTENSIONS = {".csv", ".tsv", ".txt", ".data", ".dat", ".arff", ".parquet", ".pq"}
ARCHIVE_EXTENSIONS = {".zip", ".gz"}
# Never loaded: pickle-style files can run code when opened.
UNSAFE_EXTENSIONS = {".pkl", ".pickle", ".joblib", ".npy", ".npz", ".h5", ".hdf5", ".skops", ".pt", ".pth"}
IGNORED_EXTENSIONS = {
    ".names", ".md", ".html", ".htm", ".pdf", ".doc", ".docx", ".py", ".ipynb", ".json",
    ".xml", ".png", ".jpg", ".jpeg", ".gif", ".log", ".xlsx", ".xls", ".pcap", ".pcapng", ".tar", ".tgz",
}
IGNORED_FILE_NAMES = {"readme", "license", "licence", "training_attack_types", "typo-correction", "index"}

# -----------------------------------------------------------------------------
# Column alias table. Keys are canonical names, values are normalized variants
# (normalized = trimmed, lowercased, punctuation turned into underscores). Add
# a variant here to teach the tool a new spelling. CIC-IDS2018 abbreviations
# map onto the CIC-IDS2017 names so both versions share one schema group.
# -----------------------------------------------------------------------------
COLUMN_ALIASES: dict[str, list[str]] = {
    # Identifiers and context (dropped from features, kept for alerts).
    "flow_id": ["flow_id", "flowid"],
    "src_ip": ["source_ip", "src_ip", "srcip", "saddr", "src_addr", "source_address",
               "source_ip_address", "ip_src", "sourceip"],
    "dst_ip": ["destination_ip", "dst_ip", "dstip", "daddr", "dst_addr",
               "destination_address", "destination_ip_address", "ip_dst", "destinationip"],
    "src_port": ["source_port", "src_port", "sport", "srcport", "sourceport", "src_pt"],
    "dst_port": ["destination_port", "dst_port", "dport", "dsport", "dstport",
                 "destinationport", "dst_pt"],
    "timestamp": ["timestamp", "time_stamp", "stime", "datetime", "date_time", "frame_time",
                  "start_time", "starttime", "flow_start", "time", "ts", "date", "event_time"],
    "end_time": ["ltime", "end_time", "endtime", "flow_end"],
    "protocol": ["protocol", "proto", "protocol_type", "ip_proto", "protocol_name"],
    # CICFlowMeter (CIC-IDS2017 names, CIC-IDS2018 abbreviations).
    "flow_duration": ["flow_duration"],
    "total_fwd_packets": ["total_fwd_packets", "tot_fwd_pkts", "total_fwd_packet"],
    "total_backward_packets": ["total_backward_packets", "tot_bwd_pkts", "total_bwd_packets"],
    "total_length_of_fwd_packets": ["total_length_of_fwd_packets", "totlen_fwd_pkts",
                                    "total_length_of_fwd_packet", "fwd_packets_length_total"],
    "total_length_of_bwd_packets": ["total_length_of_bwd_packets", "totlen_bwd_pkts",
                                    "total_length_of_bwd_packet", "bwd_packets_length_total"],
    "fwd_packet_length_max": ["fwd_packet_length_max", "fwd_pkt_len_max"],
    "fwd_packet_length_min": ["fwd_packet_length_min", "fwd_pkt_len_min"],
    "fwd_packet_length_mean": ["fwd_packet_length_mean", "fwd_pkt_len_mean"],
    "fwd_packet_length_std": ["fwd_packet_length_std", "fwd_pkt_len_std"],
    "bwd_packet_length_max": ["bwd_packet_length_max", "bwd_pkt_len_max"],
    "bwd_packet_length_min": ["bwd_packet_length_min", "bwd_pkt_len_min"],
    "bwd_packet_length_mean": ["bwd_packet_length_mean", "bwd_pkt_len_mean"],
    "bwd_packet_length_std": ["bwd_packet_length_std", "bwd_pkt_len_std"],
    "flow_bytes_s": ["flow_bytes_s", "flow_byts_s"],
    "flow_packets_s": ["flow_packets_s", "flow_pkts_s"],
    "fwd_iat_total": ["fwd_iat_total", "fwd_iat_tot"],
    "bwd_iat_total": ["bwd_iat_total", "bwd_iat_tot"],
    "fwd_header_length": ["fwd_header_length", "fwd_header_len"],
    "bwd_header_length": ["bwd_header_length", "bwd_header_len"],
    "fwd_packets_s": ["fwd_packets_s", "fwd_pkts_s"],
    "bwd_packets_s": ["bwd_packets_s", "bwd_pkts_s"],
    "min_packet_length": ["min_packet_length", "pkt_len_min", "packet_length_min"],
    "max_packet_length": ["max_packet_length", "pkt_len_max", "packet_length_max"],
    "packet_length_mean": ["packet_length_mean", "pkt_len_mean"],
    "packet_length_std": ["packet_length_std", "pkt_len_std"],
    "packet_length_variance": ["packet_length_variance", "pkt_len_var"],
    "fin_flag_count": ["fin_flag_count", "fin_flag_cnt"],
    "syn_flag_count": ["syn_flag_count", "syn_flag_cnt"],
    "rst_flag_count": ["rst_flag_count", "rst_flag_cnt"],
    "psh_flag_count": ["psh_flag_count", "psh_flag_cnt"],
    "ack_flag_count": ["ack_flag_count", "ack_flag_cnt"],
    "urg_flag_count": ["urg_flag_count", "urg_flag_cnt"],
    "cwe_flag_count": ["cwe_flag_count", "cwe_flag_cnt"],
    "ece_flag_count": ["ece_flag_count", "ece_flag_cnt"],
    "average_packet_size": ["average_packet_size", "pkt_size_avg", "avg_packet_size"],
    "avg_fwd_segment_size": ["avg_fwd_segment_size", "fwd_seg_size_avg"],
    "avg_bwd_segment_size": ["avg_bwd_segment_size", "bwd_seg_size_avg"],
    "fwd_avg_bytes_bulk": ["fwd_avg_bytes_bulk", "fwd_byts_b_avg"],
    "fwd_avg_packets_bulk": ["fwd_avg_packets_bulk", "fwd_pkts_b_avg"],
    "fwd_avg_bulk_rate": ["fwd_avg_bulk_rate", "fwd_blk_rate_avg"],
    "bwd_avg_bytes_bulk": ["bwd_avg_bytes_bulk", "bwd_byts_b_avg"],
    "bwd_avg_packets_bulk": ["bwd_avg_packets_bulk", "bwd_pkts_b_avg"],
    "bwd_avg_bulk_rate": ["bwd_avg_bulk_rate", "bwd_blk_rate_avg"],
    "subflow_fwd_packets": ["subflow_fwd_packets", "subflow_fwd_pkts"],
    "subflow_fwd_bytes": ["subflow_fwd_bytes", "subflow_fwd_byts"],
    "subflow_bwd_packets": ["subflow_bwd_packets", "subflow_bwd_pkts"],
    "subflow_bwd_bytes": ["subflow_bwd_bytes", "subflow_bwd_byts"],
    "init_win_bytes_forward": ["init_win_bytes_forward", "init_fwd_win_byts", "init_fwd_win_bytes"],
    "init_win_bytes_backward": ["init_win_bytes_backward", "init_bwd_win_byts", "init_bwd_win_bytes"],
    "act_data_pkt_fwd": ["act_data_pkt_fwd", "fwd_act_data_pkts", "fwd_act_data_packets"],
    "min_seg_size_forward": ["min_seg_size_forward", "fwd_seg_size_min"],
    # UNSW-NB15 raw files versus its training/testing CSVs.
    "smean": ["smean", "smeansz"],
    "dmean": ["dmean", "dmeansz"],
    "response_body_len": ["response_body_len", "res_bdy_len"],
    "sinpkt": ["sinpkt", "sintpkt"],
    "dinpkt": ["dinpkt", "dintpkt"],
}

# Canonical columns that identify one capture rather than describe behavior.
# They are never features (a model would memorize the capture), but they are
# copied into alerts for context.
IDENTIFIER_COLUMNS = {
    "flow_id", "src_ip", "dst_ip", "src_port", "timestamp", "end_time", "id", "index",
    "unnamed_0", "row_id", "record_id", "session_id", "src_mac", "dst_mac", "simillarhttp",
    "no", "frame_number", "uid",
}
CONTEXT_COLUMNS = ("timestamp", "flow_id", "src_ip", "src_port", "dst_ip", "dst_port", "protocol")
# Dataset metadata that is not a traffic feature (NSL-KDD's difficulty score
# says how many reference classifiers got the record right: pure leakage).
METADATA_COLUMNS = {"difficulty", "difficulty_level", "difficulty_score", "split", "fold", "set"}
# Names of numeric class codes and difficulty scores. Such a column restates
# the label (or how hard the record was to classify), so it is a label proxy:
# never a feature. Some Kaggle NSL-KDD copies add one called "classnum".
LABEL_PROXY_NAME_PATTERNS = (
    r"^(class|label|labels|attack|attack_type|attack_cat|category|target|threat|outcome|result)_?"
    r"(num|number|no|id|code|idx|index|level|value|int|encoded|enc)$",
    r"^(num|id|code|encoded)_?(class|label|attack|category|target)$",
    r"difficulty",
)
# Names that suggest free text or payload (URLs, user agents, request bodies).
PAYLOAD_NAME_HINTS = ("payload", "user_agent", "useragent", "uri", "url", "request", "message",
                      "body", "content", "description", "details", "http_query", "query", "path")
# Free-text and payload columns are not used as raw strings (a model would
# memorize exact values), but attacks such as SQL injection, cross-site
# scripting and command injection are mostly visible in them. So each such
# column is replaced by numeric features derived from its text, named
# "<column>__<feature>". Patterns are matched case-insensitively.
TEXT_FEATURES: dict[str, str] = {
    "len": "",                                                # length in characters
    "digits": r"[0-9]",
    "special": r"[^A-Za-z0-9\s]",                           # punctuation and symbols
    "pct_encoded": r"%[0-9A-Fa-f]{2}",
    "sql": r"union\s+select|select\s.+\sfrom|insert\s+into|drop\s+table|\bor\s+1\s*=\s*1|'\s*or\s*'|--|;\s*shutdown|sleep\s*\(",
    "xss": r"<\s*script|javascript:|onerror\s*=|onload\s*=|alert\s*\(|<\s*img|<\s*svg|document\.cookie",
    "traversal": r"\.\./|\.\.\\|/etc/passwd|%2e%2e",
    "command": r";\s*(ls|cat|id|whoami|wget|curl|nc|bash|sh)\b|\|\s*(ls|cat|id|whoami|nc|bash|sh)\b|`|\$\(|&&",
    "scanner": r"sqlmap|nikto|nmap|masscan|zgrab|gobuster|dirbuster|hydra|python-requests|curl/|wget/",
}

# Ports of common network services. A connection to a port outside this list
# is unusual, which is a behavioral signal (port scans, backdoors, odd C2
# channels); the port number itself is a poor numeric feature for that.
COMMON_SERVICE_PORTS = frozenset({
    20, 21, 22, 23, 25, 53, 67, 68, 69, 80, 88, 110, 111, 119, 123, 135, 137, 138, 139, 143, 161,
    162, 179, 389, 443, 445, 465, 514, 515, 587, 631, 636, 873, 989, 990, 993, 995, 1080, 1194,
    1433, 1434, 1521, 1723, 2049, 3306, 3389, 5060, 5432, 5900, 5985, 5986, 6379, 8000, 8008,
    8080, 8443, 8888, 9200, 11211, 27017,
})
# Extra features derived from URL, user-agent and port columns, named
# "<column>__<feature>". Each family is kept only when it improves
# cross-validated results on the training split (see family_min_gain).
URL_FEATURES: dict[str, str] = {
    "path_depth": r"(?<!/)/(?!/)",
    "query_params": r"[?&][^=&#]+=",
    "sensitive_path": r"admin|manager|phpmyadmin|shell|wp-login|config|backup|\.env|\.git|\.sql|passwd",
    "has_extension": r"\.[a-z0-9]{2,5}(?:$|[?#])",
}
USER_AGENT_FEATURES: dict[str, str] = {
    "ua_tool": r"curl/|wget/|python-requests|python-urllib|go-http-client|libwww|okhttp|java/|httpclient|powershell",
    "ua_scanner": r"sqlmap|nikto|nmap|masscan|zgrab|gobuster|dirbuster|hydra|wpscan|acunetix|nessus|openvas",
    "ua_bot": r"bot|crawler|spider",
    "ua_browser": r"mozilla/\d.*(chrome|firefox|safari|edg)",
}
PORT_FEATURES = ("common_service", "well_known")
# The raw source port identifies one connection and is never a feature, but
# its range describes how the connection behaves (attack tools often send
# from well-known ports, ordinary clients from ephemeral ones). It becomes one
# ordinal feature, "<column>__range": 0 = 0-1023, 1 = 1024-32767,
# 2 = 32768-49151, 3 = 49152-65535. Like the other derived families, it is
# kept only if it improves cross-validated results on the training split.
SOURCE_PORT_FEATURES = ("range",)
SOURCE_PORT_RANGES = ((0, 1023), (1024, 32767), (32768, 49151), (49152, 65535))
URL_NAME_HINTS = ("url", "uri", "path", "request", "http_query", "query")
USER_AGENT_NAME_HINTS = ("user_agent", "useragent")

# Names that suggest a label column (used to score label candidates).
LABEL_NAME_ALIASES = {
    "label", "labels", "class", "attack", "attack_type", "attack_cat", "attack_category",
    "category", "outcome", "target", "threat", "threat_type", "threat_label", "malicious",
    "is_attack", "is_malicious", "attack_detected", "anomaly", "is_anomaly", "intrusion",
    "result", "y", "attack_name", "attack_class", "traffic_label", "class_label",
}
LABEL_NAME_KEYWORDS = ("label", "class", "attack", "threat", "category", "target", "outcome",
                       "malicious", "intrusion", "anomal")
# For 0/1 labels: names where 1 means "attack" and names where 1 means "benign".
POSITIVE_MEANS_ATTACK = ("attack", "malicious", "anomal", "intrusion", "threat", "bad", "is_attack")
POSITIVE_MEANS_BENIGN = ("benign", "normal", "legit", "clean")

# -----------------------------------------------------------------------------
# Built-in headerless layouts, matched by column count and value patterns.
# -----------------------------------------------------------------------------
KDD_FEATURES = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes", "land",
    "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in", "num_compromised",
    "root_shell", "su_attempted", "num_root", "num_file_creations", "num_shells",
    "num_access_files", "num_outbound_cmds", "is_host_login", "is_guest_login", "count",
    "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate", "srv_rerror_rate",
    "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
]
KDD_FLAGS = {"SF", "S0", "REJ", "RSTR", "RSTO", "SH", "S1", "S2", "S3", "OTH", "RSTOS0"}
UNSW_RAW_COLUMNS = [
    "srcip", "sport", "dstip", "dsport", "proto", "state", "dur", "sbytes", "dbytes", "sttl",
    "dttl", "sloss", "dloss", "service", "sload", "dload", "spkts", "dpkts", "swin", "dwin",
    "stcpb", "dtcpb", "smeansz", "dmeansz", "trans_depth", "res_bdy_len", "sjit", "djit",
    "stime", "ltime", "sintpkt", "dintpkt", "tcprtt", "synack", "ackdat", "is_sm_ips_ports",
    "ct_state_ttl", "ct_flw_http_mthd", "is_ftp_login", "ct_ftp_cmd", "ct_srv_src",
    "ct_srv_dst", "ct_dst_ltm", "ct_src_ltm", "ct_src_dport_ltm", "ct_dst_sport_ltm",
    "ct_dst_src_ltm", "attack_cat", "label",
]
_KDD_CHECKS = [(0, "numeric", None), (1, "in_set", {"tcp", "udp", "icmp"}), (3, "in_set", KDD_FLAGS)]
BUILTIN_LAYOUTS: dict[str, dict[str, Any]] = {
    "nsl_kdd": {
        "columns": KDD_FEATURES + ["label", "difficulty"],
        "checks": _KDD_CHECKS + [(41, "text", None), (42, "int_range", (0, 21))],
        "label": "label", "family": "kdd",
        "about": "NSL-KDD: 41 KDD features, attack name, difficulty score",
    },
    "kdd_labeled": {
        "columns": KDD_FEATURES + ["label"],
        "checks": _KDD_CHECKS + [(41, "text", None)],
        "label": "label", "family": "kdd",
        "about": "KDD Cup 1999 style: 41 features and a label (often ending in a period)",
    },
    "kdd_unlabeled": {
        "columns": list(KDD_FEATURES),
        "checks": list(_KDD_CHECKS),
        "label": None, "family": "kdd",
        "about": "KDD-style records with no label column (for example the KDD Cup 1999 unlabeled test files)",
    },
    "unsw_nb15_raw": {
        "columns": list(UNSW_RAW_COLUMNS),
        "checks": [(0, "ipv4", None), (2, "ipv4", None)],
        "label": "attack_cat", "family": "unsw",
        "about": "UNSW-NB15 raw CSV: 49 columns with addresses, attack category and binary label",
    },
}
# Canonical feature names that identify a dataset family (used to name groups).
FAMILY_MARKERS = {
    "kdd": {"serror_rate", "dst_host_srv_count", "num_failed_logins", "same_srv_rate"},
    "cic_flow": {"flow_bytes_s", "flow_iat_mean", "fwd_packet_length_max", "init_win_bytes_forward"},
    "unsw": {"sttl", "ct_srv_src", "ct_state_ttl", "sbytes"},
}

# -----------------------------------------------------------------------------
# Label taxonomy. Raw labels are normalized (lowercase, punctuation to "_",
# trailing period removed) before lookup, so "normal.", "BENIGN",
# "Web Attack - Brute Force" and its mis-encoded variants all match.
# -----------------------------------------------------------------------------
CATEGORIES = ("benign", "dos", "probe", "malware", "brute_force", "web_attack",
              "unauthorized_access", "unknown_attack")
BINARY_MALICIOUS = "malicious"   # Used when a dataset only says benign/attack.

BENIGN_LABELS = {"benign", "normal", "legitimate", "legit", "clean", "normal_traffic",
                 "no_attack", "non_attack", "nonattack", "not_attack", "safe", "bening"}
GENERIC_MALICIOUS_LABELS = {"anomaly", "attack", "malicious", "abnormal", "suspicious",
                            "anomalous", "bad", "threat", "yes_attack"}

LABEL_MAP: dict[str, str] = {
    # NSL-KDD / KDD Cup 1999 (training and test attack names).
    "back": "dos", "land": "dos", "neptune": "dos", "pod": "dos", "smurf": "dos",
    "teardrop": "dos", "apache2": "dos", "mailbomb": "dos", "processtable": "dos",
    "udpstorm": "dos",
    "ipsweep": "probe", "nmap": "probe", "portsweep": "probe", "satan": "probe",
    "mscan": "probe", "saint": "probe",
    "snmpguess": "brute_force",
    # phf, worm and httptunnel are remote-to-local or user-to-root attacks in
    # the standard NSL-KDD categories, so they belong with the other R2L/U2R
    # attacks rather than in web_attack or malware.
    "phf": "unauthorized_access", "worm": "unauthorized_access", "httptunnel": "unauthorized_access",
    "ftp_write": "unauthorized_access", "imap": "unauthorized_access",
    "multihop": "unauthorized_access", "spy": "unauthorized_access",
    "warezclient": "unauthorized_access", "warezmaster": "unauthorized_access",
    "named": "unauthorized_access", "sendmail": "unauthorized_access",
    "snmpgetattack": "unauthorized_access", "xlock": "unauthorized_access",
    "xsnoop": "unauthorized_access", "buffer_overflow": "unauthorized_access",
    "loadmodule": "unauthorized_access", "perl": "unauthorized_access",
    "rootkit": "unauthorized_access", "ps": "unauthorized_access",
    "sqlattack": "unauthorized_access", "xterm": "unauthorized_access",
    # CIC-IDS2017.
    "dos_hulk": "dos", "dos_goldeneye": "dos", "dos_slowloris": "dos",
    "dos_slowhttptest": "dos", "ddos": "dos", "portscan": "probe",
    "ftp_patator": "brute_force", "ssh_patator": "brute_force", "bot": "malware",
    "infiltration": "malware", "web_attack_brute_force": "web_attack",
    "web_attack_xss": "web_attack", "web_attack_sql_injection": "web_attack",
    "heartbleed": "unauthorized_access",
    # CSE-CIC-IDS2018.
    "dos_attacks_hulk": "dos", "dos_attacks_goldeneye": "dos", "dos_attacks_slowloris": "dos",
    "dos_attacks_slowhttptest": "dos", "ddos_attacks_loic_http": "dos",
    "ddos_attack_loic_udp": "dos", "ddos_attack_hoic": "dos", "ftp_bruteforce": "brute_force",
    "ssh_bruteforce": "brute_force", "brute_force_web": "web_attack",
    "brute_force_xss": "web_attack", "sql_injection": "web_attack", "infilteration": "malware",
    # UNSW-NB15 attack categories.
    "exploits": "unauthorized_access", "fuzzers": "probe", "reconnaissance": "probe",
    "analysis": "probe", "backdoor": "malware", "backdoors": "malware",
    "shellcode": "unauthorized_access", "worms": "malware", "dos_unsw": "dos",
    "generic": "unknown_attack",
    # CIC-DDoS2019: every attack is a (reflection or exploitation) DDoS. The
    # training files use plain names (LDAP, UDPLag) and the testing files
    # DrDoS_ names (DrDoS_LDAP, UDP-lag) for the same attacks. Explicit
    # entries always win over the keyword rules below, so MSSQL is not taken
    # for a web attack because it contains "sql".
    "drdos_dns": "dos", "drdos_ldap": "dos", "drdos_mssql": "dos", "drdos_netbios": "dos",
    "drdos_ntp": "dos", "drdos_snmp": "dos", "drdos_ssdp": "dos", "drdos_udp": "dos",
    "ldap": "dos", "mssql": "dos", "netbios": "dos", "portmap": "dos", "syn": "dos", "tftp": "dos",
    "udp": "dos", "udp_lag": "dos", "udplag": "dos", "webddos": "dos",
    # Common names in other Kaggle threat datasets.
    "malware": "malware", "ransomware": "malware", "botnet": "malware", "trojan": "malware",
    "c2": "malware", "cnc": "malware", "c_and_c": "malware", "command_and_control": "malware",
    "intrusion": "unauthorized_access", "phishing": "web_attack", "xss": "web_attack",
    "brute_force": "brute_force", "bruteforce": "brute_force", "port_scan": "probe",
    "scan": "probe", "probe": "probe", "probing": "probe", "dos": "dos",
    "r2l": "unauthorized_access", "u2r": "unauthorized_access",
}
# KDD's password-guessing attack, set on its own line: Bandit's B105 check
# reads "passwd" in this label as a hardcoded password (a false positive),
# and a nosec comment works cleanly only on a one-line statement.
LABEL_MAP["guess_passwd"] = "brute_force"  # nosec

# Fallback keyword rules, tried in order when a label is not in LABEL_MAP.
# Labels matched this way are listed in the run summary as "keyword-mapped".
LABEL_KEYWORD_RULES: list[tuple[str, str]] = [
    (r"ddos|drdos|(^|_)dos(_|$)|flood|slowloris|hulk|goldeneye|slowhttp|loic|hoic", "dos"),
    (r"scan|sweep|probe|recon|nmap|fingerprint", "probe"),
    (r"web|xss|sql|injection|csrf|traversal", "web_attack"),
    (r"brute|patator|guess|passw|credential|dictionary", "brute_force"),
    (r"bot|backdoor|malware|worm|trojan|virus|ransom|infilt|spyware|tunnel|(^|_)c2(_|$)|command_and_control|(^|_)cnc(_|$)|beacon", "malware"),
    (r"exploit|overflow|privilege|rootkit|shell|unauthori|intrusion|r2l|u2r", "unauthorized_access"),
]

# Plain-language knowledge base used by the report and by alerts.
KNOWLEDGE_BASE: dict[str, dict[str, str]] = {
    "benign": {
        "description": "Normal traffic with no sign of an attack.",
        "severity": "none",
        "response": "No action needed.",
    },
    "dos": {
        "description": "Denial of service, including distributed (DDoS) floods and slow "
                       "resource-exhaustion attacks that try to make a service unavailable.",
        "severity": "high",
        "response": "Rate-limit or block the source, enable SYN cookies or upstream DDoS "
                    "filtering, and confirm the targeted service is still healthy.",
    },
    "probe": {
        "description": "Scanning and reconnaissance: port scans, host sweeps and service "
                       "fingerprinting that map the network before an attack.",
        "severity": "medium",
        "response": "Block or slow down the scanning source, review which services are exposed, "
                    "and watch for follow-up attacks from the same address.",
    },
    "malware": {
        "description": "Malware activity: botnet command and control, backdoors and "
                       "infiltration from a compromised host.",
        "severity": "critical",
        "response": "Isolate the affected host, preserve evidence for forensics, and block the "
                    "command-and-control destinations.",
    },
    "brute_force": {
        "description": "Password guessing against login services such as FTP, SSH or web logins.",
        "severity": "high",
        "response": "Throttle or lock the targeted accounts, block the source, and require "
                    "multi-factor authentication and strong passwords.",
    },
    "web_attack": {
        "description": "Attacks on web applications such as SQL injection, cross-site scripting "
                       "and web login brute force.",
        "severity": "high",
        "response": "Block the source, review web application firewall rules and application "
                    "logs, and fix the vulnerable input handling.",
    },
    "unauthorized_access": {
        "description": "Attempts to gain access or privileges the attacker should not have "
                       "(most KDD remote-to-local and user-to-root attacks).",
        "severity": "critical",
        "response": "Disable the affected account or service, check for persistence, and patch "
                    "the exploited software.",
    },
    "unknown_attack": {
        "description": "Malicious traffic whose specific type is not in the taxonomy, or rare "
                       "attack types merged together.",
        "severity": "medium",
        "response": "Escalate to an analyst for triage, then add a label mapping once the attack "
                    "type is known.",
    },
    "malicious": {
        "description": "Malicious traffic from a dataset that only says benign or attack.",
        "severity": "high",
        "response": "Investigate the source and destination, then block the source if the "
                    "activity is confirmed.",
    },
}

# Rule-based detector: a stand-in for signature-based IDS. Each rule fires when
# all of its conditions hold. Rules apply only to groups that have every feature
# a rule uses; the first matching rule decides the category.
DETECTION_RULES: list[dict[str, Any]] = [
    {"name": "kdd_syn_flood", "category": "dos",
     "conditions": [["serror_rate", ">=", 0.9], ["srv_serror_rate", ">=", 0.9], ["count", ">=", 50]],
     "why": "Most recent connections to the host failed with SYN errors (KDD neptune pattern)."},
    {"name": "kdd_icmp_flood", "category": "dos",
     "conditions": [["protocol", "==", "icmp"], ["count", ">=", 300], ["srv_count", ">=", 300]],
     "why": "Hundreds of ICMP connections within two seconds (smurf pattern)."},
    {"name": "kdd_scan_rejections", "category": "probe",
     "conditions": [["rerror_rate", ">=", 0.8], ["dst_host_diff_srv_rate", ">=", 0.5]],
     "why": "Most connections were rejected and spread over many services, as in a port scan."},
    {"name": "kdd_failed_logins", "category": "brute_force",
     "conditions": [["num_failed_logins", ">=", 1]],
     "why": "The session contains failed login attempts."},
    {"name": "kdd_root_shell", "category": "unauthorized_access",
     "conditions": [["root_shell", ">=", 1]],
     "why": "A root shell was obtained during the session."},
    {"name": "cic_syn_flood", "category": "dos",
     "conditions": [["syn_flag_count", ">=", 1], ["flow_packets_s", ">=", 10000],
                    ["total_backward_packets", "<=", 1]],
     "why": "SYN packets at a very high rate with almost no replies."},
    {"name": "cic_packet_flood", "category": "dos",
     "conditions": [["flow_packets_s", ">=", 100000], ["total_fwd_packets", ">=", 10]],
     "why": "More than 100,000 packets per second within one flow."},
    {"name": "cic_single_packet_probe", "category": "probe",
     "conditions": [["total_fwd_packets", "<=", 1], ["total_backward_packets", "<=", 1],
                    ["flow_duration", "<=", 100]],
     "why": "One packet each way in under 100 microseconds, typical of port scans."},
    {"name": "unsw_connection_burst", "category": "dos",
     "conditions": [["ct_srv_src", ">=", 40], ["ct_dst_src_ltm", ">=", 40]],
     "why": "Dozens of recent connections between the same hosts and service."},
    # UNSW-NB15 rules that need only the columns the cleaned Kaggle version
    # keeps (it lacks the TTL and most connection-count columns). Thresholds
    # are round numbers from general attack knowledge, never fitted to data.
    {"name": "unsw_unanswered_burst", "category": "dos",
     "conditions": [["spkts", ">=", 100], ["dpkts", "==", 0]],
     "why": "A hundred or more packets in one connection and not one reply: a flood."},
    {"name": "unsw_fixed_source_port", "category": "unknown_attack",
     "conditions": [["ct_dst_sport_ltm", ">=", 10]],
     "why": "Ten or more of the last 100 connections to this host came from the same source port; normal "
            "clients pick a new port each time, packet-crafting tools often do not."},
    {"name": "unsw_service_hammering", "category": "brute_force",
     "conditions": [["ct_src_dport_ltm", ">=", 20]],
     "why": "Twenty or more of the last 100 connections went from one source to the same destination port."},
    {"name": "unsw_http_method_burst", "category": "web_attack",
     "conditions": [["ct_flw_http_mthd", ">=", 10]],
     "why": "Ten or more HTTP requests in one flow, typical of web scanners."},
    # Web request rules (any dataset with url and user_agent columns, such as
    # the Cybersecurity Threat Detection Dataset): classic signature patterns
    # counted by the derived url__ and user_agent__ features.
    {"name": "url_sql_injection", "category": "web_attack",
     "conditions": [["url__sql", ">=", 1]],
     "why": "The URL contains an SQL-injection pattern (UNION SELECT, OR 1=1, quote tricks)."},
    {"name": "url_xss", "category": "web_attack",
     "conditions": [["url__xss", ">=", 1]],
     "why": "The URL contains a cross-site scripting pattern (<script>, javascript:, onerror=)."},
    {"name": "url_command_injection", "category": "web_attack",
     "conditions": [["url__command", ">=", 1]],
     "why": "The URL contains shell command syntax (; cat, | whoami, $( ), backticks)."},
    {"name": "url_path_traversal", "category": "web_attack",
     "conditions": [["url__traversal", ">=", 1]],
     "why": "The URL climbs directories (../) or asks for /etc/passwd."},
    {"name": "attack_tool_user_agent", "category": "probe",
     "conditions": [["user_agent__ua_scanner", ">=", 1]],
     "why": "The user agent names an attack or scanning tool (sqlmap, nikto, nmap, zgrab and others)."},
]
RULE_OPERATORS = (">=", "<=", ">", "<", "==", "!=")

# Model settings. Tuning is a small, time-bounded randomized search.
MODEL_SETTINGS: dict[str, dict[str, Any]] = {
    "random_forest": {
        "n_estimators": 100,
        "search": {"max_depth": [None, 30], "min_samples_leaf": [1, 2, 4, 8],
                   "max_features": ["sqrt", 0.2]},
        "tuning_estimators": 40,
        # Each tree trains on a bootstrap sample of at most this many rows.
        # This bounds training time and model size even on noisy data, where
        # unrestricted trees grow very deep, while the forest as a whole still
        # sees all of its (much larger) training set.
        "max_rows_per_tree": 100_000,
    },
    "svm": {
        # Linear SVM (see the models section for why not an RBF kernel).
        "search": {"C": [0.01, 0.1, 1.0, 10.0]},
        "max_iter": 20000,  # liblinear needs many iterations at large C
        "calibration_folds": 3,
    },
    "mlp": {
        "search": {"hidden_layer_sizes": [(64,), (128,), (128, 64)],
                   "alpha": [1e-5, 1e-4, 1e-3], "learning_rate_init": [1e-3, 3e-3]},
        "batch_size": 256,
        "max_epochs": 60,
        "patience": 6,
        "tuning_epochs": 8,
        "class_cap": 15_000,   # Per-class sampling cap (MLP has no class weights).
    },
    "isolation_forest": {"n_estimators": 200, "max_samples": 256, "target_fpr": 0.03},
}
SUPERVISED_MODELS = ("random_forest", "svm", "mlp")
REFERENCE_MODELS = ("isolation_forest", "rf_plus_iforest", "rules", "dummy")
MODEL_TITLES = {
    "random_forest": "Random Forest", "svm": "Linear SVM", "mlp": "Neural network (MLP)",
    "isolation_forest": "Isolation Forest", "rf_plus_iforest": "Random Forest + Isolation Forest",
    "rules": "Rule-based detector", "dummy": "Majority-class baseline",
}


# =============================================================================
# SECTION 2. UTILITIES
# Errors, logging, safe file writing, output sanitizing and the time budget.
# =============================================================================

LOG = logging.getLogger(TOOL_NAME)


class IDSError(Exception):
    """An expected problem with a clear message for the user.

    Expected problems (a bad file, an uncertain label, a security limit) are
    reported as one readable message. Only --debug shows a stack trace, so
    normal runs never leak internals or raw data to the screen.
    """

    def __init__(self, message: str, hint: str = "") -> None:
        super().__init__(message)
        self.message = message
        self.hint = hint


class SecurityLimitError(IDSError):
    """An input broke a security limit (size, ratio, path, type)."""


class LabelUncertainError(IDSError):
    """The label column (or the meaning of a 0/1 label) could not be confirmed."""


class _EscapeLogValues(logging.Filter):
    """Escape control characters in the values logged with each message.

    File, folder, column and label names come from input files and may hold
    newlines (a forged "WARNING:" line in run.log) or terminal escape
    sequences (which can rewrite or hide console output). Every message's
    values pass through escape_controls; numbers are left alone so %d and
    %.1f still work. Text built into a message beforehand goes through
    shown(), which escapes the same characters.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.args, tuple) and record.args:
            record.args = tuple(a if isinstance(a, numbers.Number) else escape_controls(str(a))
                                for a in record.args)
        return True


def setup_logging(debug: bool = False, log_file: Optional[Path] = None) -> None:
    """Console logging for people, plus an optional detailed log file per run."""
    if not any(isinstance(f, _EscapeLogValues) for f in LOG.filters):
        LOG.addFilter(_EscapeLogValues())
    LOG.setLevel(logging.DEBUG)
    for handler in list(LOG.handlers):
        LOG.removeHandler(handler)
        with contextlib.suppress(Exception):
            handler.close()
    console = logging.StreamHandler(sys.stdout)
    override = globals().get("_CONSOLE_LEVEL_OVERRIDE")
    console.setLevel(override if override is not None else (logging.DEBUG if debug else logging.INFO))
    console.setFormatter(_ConsoleFormatter())
    LOG.addHandler(console)
    if log_file is not None:
        file_handler = logging.FileHandler(str(log_file), encoding="utf-8")
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(message)s"))
        LOG.addHandler(file_handler)
    LOG.propagate = False


class _ConsoleFormatter(logging.Formatter):
    """Plain messages for INFO; a short prefix for warnings and errors."""

    def format(self, record: logging.LogRecord) -> str:
        message = record.getMessage()
        if record.levelno >= logging.ERROR:
            return "ERROR: " + message
        if record.levelno >= logging.WARNING:
            return "WARNING: " + message
        if record.levelno <= logging.DEBUG:
            return "  (debug) " + message
        return message


def make_console_safe() -> None:
    """Never crash on characters a Windows cp1252 console cannot show.

    The script's own text is pure ASCII, but labels and column names come from
    data files (CIC-IDS2017 contains mis-encoded dashes). Replacing
    unencodable characters keeps a PowerShell console from raising
    UnicodeEncodeError halfway through a run.
    """
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(Exception):
            stream.reconfigure(errors="replace")  # type: ignore[union-attr]


_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f-\x9f]")


def escape_controls(text: str) -> str:
    """Show control characters (newline, carriage return, escape) as \\xNN."""
    return _CONTROL_CHARS.sub(lambda m: "\\x%02x" % ord(m.group()), text)


def shown(text: Any, limit: int = 80) -> str:
    """Input-derived text made safe and short for console messages and logs:
    control characters are escaped (so text cannot start a fake log line or
    send terminal escape codes) and other non-ASCII characters are written
    as escapes too."""
    value = str(text)
    if len(value) > limit:
        value = value[: limit - 3] + "..."
    return escape_controls(value).encode("ascii", "backslashreplace").decode("ascii")


def display_path(value: Any) -> str:
    """A path for logs and shared result files, with the home folder shown as ~.

    On a personal computer the home folder's name is usually the account's
    user name, which does not belong in a results zip sent to others.
    """
    text = str(value)
    home = str(Path.home())
    if len(home) > 1 and (text == home or text.startswith(home.rstrip("\\/") + os.sep)):
        return "~" + text[len(home.rstrip("\\/")):]
    return text


# ----------------------------------------------------------------------------
# Safe output paths. The tool may write only inside the project folder or a
# temporary folder it created itself. Every write goes through these helpers.
# ----------------------------------------------------------------------------
_WRITE_ROOTS: list[Path] = []


def allow_writes_under(*roots: Path) -> None:
    """Register folders the tool may write into (project dir, own temp dir)."""
    for root in roots:
        resolved = Path(root).resolve()
        if resolved not in _WRITE_ROOTS:
            _WRITE_ROOTS.append(resolved)


def reset_write_roots() -> None:
    _WRITE_ROOTS.clear()


def checked_output_path(path: Path) -> Path:
    """Resolve a path and refuse it unless it is inside an allowed root."""
    resolved = Path(path).resolve()
    for root in _WRITE_ROOTS:
        if resolved == root or root in resolved.parents:
            return resolved
    raise SecurityLimitError(
        f"Refusing to write outside the project folder: {shown(path)}",
        "Choose an output location inside --project-dir.",
    )


def safe_mkdir(path: Path) -> Path:
    target = checked_output_path(path)
    target.mkdir(parents=True, exist_ok=True)
    return target


def _default_file_mode() -> int:
    """Permissions a normally created file gets (temporary files start private)."""
    if os.name != "posix":
        return 0o644
    mask = os.umask(0)
    os.umask(mask)
    return 0o666 & ~mask


_FILE_MODE = _default_file_mode()  # read once at import, before any threads start


def write_file_atomically(path: Path, write: Callable[[Any], None], binary: bool = False) -> Path:
    """Write a file through a new temporary file that then replaces the target.

    The temporary file gets a random name and is created exclusively, so a
    symbolic link planted at the target, or at any name the tool would
    predictably use, is replaced and never followed. (Version 1.2.2 wrote
    models through a fixed "<name>.partial" path, so a link planted there
    could point a model write anywhere.) A crash never leaves a half-written
    file behind either.
    """
    path = Path(path)
    folder = checked_output_path(path.parent)  # the real folder must be inside the project
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / path.name  # not resolved: a link here is replaced, not followed
    try:
        fd, name = tempfile.mkstemp(prefix=".tmp_", suffix=".partial", dir=str(folder))
        raw = os.fdopen(fd, "wb")
    except (FileExistsError, PermissionError):
        raise
    except OSError:
        # A network or FUSE file system that rejects one of mkstemp's flags:
        # an exclusive create ("x") also never opens an existing file or link.
        name = str(folder / f".tmp_{secrets.token_hex(8)}.partial")
        raw = open(name, "xb")
    try:
        handle = raw if binary else io.TextIOWrapper(raw, encoding="utf-8", newline="")
        with handle:
            write(handle)
        with contextlib.suppress(OSError):
            os.chmod(name, _FILE_MODE)
        os.replace(name, target)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(name)
        raise
    return target


def safe_write_text(path: Path, text: str) -> Path:
    return write_file_atomically(path, lambda handle: handle.write(text))


def safe_write_bytes(path: Path, data: bytes) -> Path:
    return write_file_atomically(path, lambda handle: handle.write(data), binary=True)


# ----------------------------------------------------------------------------
# Output sanitizing.
# ----------------------------------------------------------------------------
_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r", "\n")


def csv_safe_value(value: Any) -> Any:
    """Neutralize spreadsheet formula injection in one cell.

    Text taken from input files (labels, column names, IP fields) can start
    with = + - or @, which Excel and Google Sheets would run as a formula.
    Prefixing a single quote makes the spreadsheet show it as plain text.
    Real numbers are left alone, so negative values stay numeric.
    """
    if isinstance(value, str) and value.startswith(_FORMULA_PREFIXES):
        return "'" + value
    return value


def csv_safe_frame(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out.columns = [csv_safe_value(str(c)) for c in out.columns]
    for column in out.columns:
        series = out[column]
        if not pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            out[column] = series.astype(object).map(csv_safe_value)
    return out


def write_csv(frame: pd.DataFrame, path: Path, append: bool = False) -> Path:
    """The only way this tool writes CSV: path-checked, UTF-8, formula-safe."""
    safe = csv_safe_frame(frame)
    if append:
        target = checked_output_path(path)
        if target.exists():
            safe.to_csv(target, index=False, header=False, mode="a", encoding="utf-8")
            return target
    return write_file_atomically(path, lambda handle: safe.to_csv(handle, index=False))


def esc(value: Any) -> str:
    """HTML-escape input-derived text before it goes into the report."""
    return html.escape(str(value), quote=True)


def to_jsonable(obj: Any) -> Any:
    """Convert NumPy/pandas values to strict JSON (NaN and inf become null)."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        value = float(obj)
        return value if math.isfinite(value) else None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, Path):
        return str(obj)
    if obj is None or isinstance(obj, (str, int, bool)):
        return obj
    return str(obj)


def write_json(path: Path, obj: Any) -> Path:
    text = json.dumps(to_jsonable(obj), indent=2, ensure_ascii=True, allow_nan=False)
    return safe_write_text(path, text + "\n")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sanitize_id(text: str, limit: int = 48) -> str:
    """A short, filesystem-safe identifier (safe on Windows too)."""
    value = re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_")
    return (value or "item")[:limit]


def now_stamp() -> str:
    """Timestamp for folder names; no colons, so it is valid on Windows."""
    return _dt.datetime.now().strftime("%Y%m%d_%H%M%S")


def fmt_pct(value: Optional[float], digits: int = 1) -> str:
    if value is None or not isinstance(value, (int, float, np.floating)) or not math.isfinite(float(value)):
        return "n/a"
    return f"{100.0 * float(value):.{digits}f}%"


def fmt_num(value: Optional[float], digits: int = 3) -> str:
    if value is None or not isinstance(value, (int, float, np.floating, np.integer)):
        return "n/a"
    value = float(value)
    if not math.isfinite(value):
        return "n/a"
    return f"{value:.{digits}f}"


def fmt_bytes(value: int) -> str:
    for unit, size in (("GB", 1024 ** 3), ("MB", 1024 ** 2), ("KB", 1024)):
        if value >= size:
            return f"{value / size:.0f} {unit}"
    return f"{value} bytes"


def fmt_int(value: Any) -> str:
    try:
        return f"{int(value):,}"
    except (TypeError, ValueError):
        return "n/a"


def library_versions() -> dict[str, str]:
    """Versions recorded in every report so a run can be reproduced."""
    import scipy
    import sklearn
    import joblib

    versions = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "ml_ids": __version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "scikit-learn": sklearn.__version__,
        "scipy": scipy.__version__,
        "matplotlib": matplotlib.__version__,
        "joblib": joblib.__version__,
    }
    for optional in ("pyarrow", "skops"):
        try:
            module = __import__(optional)
            versions[optional] = getattr(module, "__version__", "unknown")
        except Exception:
            versions[optional] = "not installed"
    return versions


def is_colab() -> bool:
    return "google.colab" in sys.modules or Path("/content").is_dir() and "COLAB_RELEASE_TAG" in os.environ


class Deadline:
    """A point in time that a training step should not run past."""

    def __init__(self, seconds_from_now: float) -> None:
        self.at = time.monotonic() + max(0.0, seconds_from_now)

    def remaining(self) -> float:
        return self.at - time.monotonic()

    def passed(self) -> bool:
        return self.remaining() <= 0


class Budget:
    """Overall time budget for one run, shared out between groups and steps.

    Training cannot be interrupted in the middle of a single fit, so every
    step checks the clock before starting more work (another tuning candidate,
    a larger learning-curve fraction, another neural-network epoch). The
    budget is a stopping rule, and the report records when it ended training.
    """

    def __init__(self, minutes: float) -> None:
        self.start = time.monotonic()
        self.total = max(1.0, float(minutes) * 60.0)
        self.deadline = self.start + self.total
        self.events: list[str] = []

    def remaining(self) -> float:
        return self.deadline - time.monotonic()

    def elapsed(self) -> float:
        return time.monotonic() - self.start

    def expired(self) -> bool:
        return self.remaining() <= 0

    def share(self, fraction: float, minimum: float = 5.0) -> Deadline:
        """A deadline covering a fraction of the remaining budget."""
        return Deadline(max(minimum, self.remaining() * fraction))

    def note(self, message: str) -> None:
        self.events.append(message)
        LOG.warning(message)


@contextlib.contextmanager
def quiet_warnings(sink: Optional[list[str]] = None, who: str = "") -> Iterator[None]:
    """Catch library warnings during fitting.

    Most are noise and go to the run log at debug level. Convergence warnings
    matter (a model that stopped early may be under-trained), so when a sink
    list is given they are collected for the report and shown on the console.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        yield
    seen: set[str] = set()
    for item in caught:
        text = f"{item.category.__name__}: {item.message}"
        if text in seen:
            continue
        seen.add(text)
        if sink is not None and item.category.__name__ == "ConvergenceWarning":
            message = f"{who}: {item.message}" if who else str(item.message)
            if message not in sink:
                sink.append(message)
                LOG.warning("%s", shown(message, 240))
        else:
            LOG.debug("library warning: %s", shown(text, 200))


# =============================================================================
# SECTION 3. INGESTION: FINDING FILES AND OPENING ARCHIVES SAFELY
# Ingestion is kept separate from the machine-learning code. This part only
# finds candidate files and opens them as byte streams under strict limits.
# =============================================================================

ROOT_DATASET = "data_root"


@dataclass
class Source:
    """One candidate data file, possibly extracted from an archive."""

    display: str                 # Name shown to the user ("a.zip!dir/x.csv").
    dataset: str                 # Dataset id: top-level folder or archive name.
    path: Path                   # Real file on disk (original or safe copy).
    compression: str = "none"    # "none" or "gzip".
    size_bytes: int = 0
    inner_name: str = ""         # Name without .gz, used for type and role hints.
    root_level: bool = False     # Directly inside the data folder (no subfolder).


@dataclass
class DiscoveryResult:
    sources: list[Source] = field(default_factory=list)
    skipped: list[dict[str, str]] = field(default_factory=list)


def _suffix_of(name: str) -> str:
    return Path(name).suffix.lower()


def _classify_name(name: str) -> str:
    """Return "unsafe", "ignored", "zip", "gzip" or "candidate" for a file name."""
    lower = name.lower()
    suffix = _suffix_of(lower)
    stem = Path(lower).stem
    if suffix in UNSAFE_EXTENSIONS:
        return "unsafe"
    if suffix == ".zip":
        return "zip"
    if suffix == ".gz":
        inner = lower[:-3]
        inner_suffix = _suffix_of(inner)
        if inner_suffix in UNSAFE_EXTENSIONS:
            return "unsafe"
        if inner_suffix in (".tar",) or lower.endswith(".tgz"):
            return "ignored"
        return "gzip"
    if suffix in IGNORED_EXTENSIONS:
        return "ignored"
    base = Path(lower).name
    if stem in IGNORED_FILE_NAMES or base in IGNORED_FILE_NAMES:
        return "ignored"
    # Known data extensions, files with no extension, and odd suffixes such as
    # "kddcup.data_10_percent" are all sniffed; content decides what they are.
    return "candidate"


def unsafe_member_reason(name: str) -> str:
    """Why an archive member name is unsafe, or "" if it is acceptable.

    The tool never writes members under their own names (extracted copies get
    generated names), so path traversal cannot happen by construction. These
    checks are defense in depth and make suspicious archives visible.
    """
    if not name or "\x00" in name:
        return "empty or NUL in name"
    normalized = name.replace("\\", "/")
    if normalized.startswith("/") or re.match(r"^[A-Za-z]:", normalized):
        return "absolute path"
    if any(part == ".." for part in normalized.split("/")):
        return "path traversal ('..')"
    if len(normalized) > 400:
        return "name too long"
    return ""


def _dataset_for(rel_parts: Sequence[str], default: str) -> str:
    return rel_parts[0] if len(rel_parts) > 1 else default


def discover_sources(data_path: Path, temp_dir: Path) -> DiscoveryResult:
    """Find every candidate data file under a file or folder path."""
    data_path = Path(data_path).expanduser()
    if not data_path.exists():
        raise IDSError(f"Data path not found: {shown(data_path)}",
                       "Check the path, or put the Kaggle files in <project>/data.")
    result = DiscoveryResult()
    files: list[tuple[Path, tuple[str, ...]]] = []
    if data_path.is_file():
        files.append((data_path, (data_path.name,)))
        single_dataset = sanitize_id(Path(data_path.name).stem.split(".")[0]) or ROOT_DATASET
        root_name = single_dataset
    else:
        single_dataset = ""
        base = data_path.resolve()
        # Files sitting directly in the data folder take the folder's name, so
        # pointing --data at one dataset folder still names it sensibly.
        root_name = base.name or ROOT_DATASET
        for folder, dirnames, filenames in os.walk(base, followlinks=False):
            dirnames[:] = sorted(d for d in dirnames
                                 if not d.startswith(".") and d not in ("__MACOSX", "__pycache__"))
            for filename in sorted(filenames):
                if filename.startswith("."):
                    continue
                path = Path(folder) / filename
                rel = path.relative_to(base).parts
                if path.is_symlink():
                    result.skipped.append({"file": "/".join(rel), "reason": "symbolic link (not followed)"})
                    continue
                files.append((path, rel))
                if len(files) > SECURITY_LIMITS["max_files"]:
                    raise SecurityLimitError(
                        f"More than {SECURITY_LIMITS['max_files']} files under {shown(data_path)}.",
                        "Point --data at a smaller folder.")
    counter = {"n": 0, "total": 0}
    # --data pointing at one dataset's folder (no subfolders with files): that
    # folder is the dataset, named as written ("UNSW-NB15", as in a full run),
    # including any archive directly inside it.
    one_folder = not single_dataset and all(len(rel) == 1 for _, rel in files)
    for path, rel in files:
        display = "/".join(rel)
        dataset = single_dataset or _dataset_for(rel, root_name)
        root_level = len(rel) == 1
        kind = _classify_name(path.name)
        try:
            size = path.stat().st_size
        except OSError as exc:
            result.skipped.append({"file": display, "reason": f"cannot read ({type(exc).__name__})"})
            continue
        if kind == "unsafe":
            result.skipped.append({"file": display, "reason": "pickle-style file; never loaded because opening it can run code"})
            continue
        if kind == "ignored":
            result.skipped.append({"file": display, "reason": "not a data file"})
            continue
        if size > SECURITY_LIMITS["max_input_file_bytes"]:
            result.skipped.append({"file": display, "reason": f"larger than the {fmt_bytes(SECURITY_LIMITS['max_input_file_bytes'])} input limit"})
            continue
        if size == 0:
            result.skipped.append({"file": display, "reason": "empty file"})
            continue
        if kind == "zip":
            # An archive dropped into a folder that also has dataset subfolders
            # is its own dataset, named after the archive as written.
            zip_dataset = (root_name if one_folder else Path(path.name).stem) if root_level else dataset
            _expand_zip(path, display, zip_dataset, temp_dir, 1, result, counter)
        elif kind == "gzip":
            result.sources.append(Source(display, dataset, path, "gzip", size, path.name[:-3], root_level))
        else:
            result.sources.append(Source(display, dataset, path, "none", size, path.name, root_level))
    return result


def check_zip_directory(source: Any, display: str, max_members: int) -> None:
    """Check a zip's member count and central-directory size before opening it.

    zipfile.ZipFile reads the whole central directory and builds one object
    per member as soon as it opens a file, so a zip listing millions of tiny
    members would use gigabytes of memory before the member-count limit was
    ever checked. The end-of-central-directory record (and its ZIP64 form)
    states both numbers in a few bytes at the end of the file; zipfile's own
    reader of that record is used, so the numbers are the ones zipfile will
    act on. source is a path or a binary file object.
    """
    read_end_record = getattr(zipfile, "_EndRecData", None)
    if read_end_record is None:  # not expected; the post-open checks still apply
        return
    try:
        if isinstance(source, (str, Path)):
            with open(source, "rb") as handle:
                record = read_end_record(handle)
        else:
            record = read_end_record(source)
            source.seek(0)
    except OSError as exc:  # shorter than an end record, for example
        raise zipfile.BadZipFile("unreadable end-of-central-directory record") from exc
    if not record:
        raise zipfile.BadZipFile("no end-of-central-directory record")
    members = int(record[getattr(zipfile, "_ECD_ENTRIES_TOTAL", 4)])
    directory_bytes = int(record[getattr(zipfile, "_ECD_SIZE", 5)])
    if members > max_members:
        raise SecurityLimitError(f"Zip {shown(display)} has {members} members (limit {max_members}).")
    if directory_bytes > SECURITY_LIMITS["max_zip_directory_bytes"]:
        raise SecurityLimitError(
            f"Zip {shown(display)} has a {directory_bytes / 1024 ** 2:.0f} MB member list (limit "
            f"{SECURITY_LIMITS['max_zip_directory_bytes'] // 1024 ** 2} MB).")


def _expand_zip(zip_path: Path, display: str, dataset: str, temp_dir: Path, depth: int,
                result: DiscoveryResult, counter: dict[str, int]) -> None:
    """Copy the data members of a zip into the tool's temp folder, safely.

    Members are written under generated names (m00001.csv), never their own,
    so a member called ../../evil cannot escape the temp folder. Sizes are
    checked twice: against the zip's declared sizes before reading, and
    against the bytes actually produced while copying.
    """
    limits = SECURITY_LIMITS
    try:
        check_zip_directory(zip_path, display, limits["max_archive_members"])
        archive = zipfile.ZipFile(zip_path)
    except (zipfile.BadZipFile, OSError) as exc:
        result.skipped.append({"file": display, "reason": f"unreadable zip ({type(exc).__name__})"})
        return
    with archive:
        infos = archive.infolist()
        if len(infos) > limits["max_archive_members"]:
            raise SecurityLimitError(
                f"Zip {shown(display)} has {len(infos)} members (limit {limits['max_archive_members']}).")
        declared = sum(max(0, info.file_size) for info in infos)
        if declared > limits["max_archive_total_bytes"]:
            raise SecurityLimitError(
                f"Zip {shown(display)} would expand to {declared / 1024 ** 3:.1f} GB "
                f"(limit {limits['max_archive_total_bytes'] / 1024 ** 3:.0f} GB).")
        for info in infos:
            if info.is_dir():
                continue
            name = info.filename
            member_display = f"{display}!{name}"
            reason = unsafe_member_reason(name)
            if reason:
                LOG.warning("Skipped unsafe zip member %s: %s", shown(member_display), reason)
                result.skipped.append({"file": member_display, "reason": f"unsafe member name: {reason}"})
                continue
            if info.flag_bits & 0x1:
                result.skipped.append({"file": member_display, "reason": "encrypted member"})
                continue
            if ((info.external_attr >> 16) & 0o170000) == 0o120000:
                result.skipped.append({"file": member_display, "reason": "symbolic link member"})
                continue
            if (info.file_size > limits["ratio_check_after_bytes"]
                    and info.file_size > limits["max_compression_ratio"] * max(1, info.compress_size)):
                raise SecurityLimitError(
                    f"Zip member {shown(member_display)} has a compression ratio above "
                    f"{limits['max_compression_ratio']}:1 (possible decompression bomb).")
            base_name = name.replace("\\", "/").split("/")[-1]
            kind = _classify_name(base_name)
            if kind in ("unsafe", "ignored"):
                why = ("pickle-style file; never loaded because opening it can run code"
                       if kind == "unsafe" else "not a data file")
                result.skipped.append({"file": member_display, "reason": why})
                continue
            if kind == "zip" and depth >= limits["max_archive_depth"]:
                result.skipped.append({"file": member_display, "reason": "nested archive deeper than allowed"})
                continue
            member_dataset = dataset
            suffixes = "".join(s for s in Path(base_name.lower()).suffixes if re.fullmatch(r"\.[a-z0-9_]{1,20}", s))[-30:]
            counter["n"] += 1
            target = temp_dir / f"m{counter['n']:05d}{suffixes}"
            written = _copy_member(archive, info, target, member_display, counter)
            if kind == "zip":
                _expand_zip(target, member_display, member_dataset, temp_dir, depth + 1, result, counter)
            elif kind == "gzip":
                result.sources.append(Source(member_display, member_dataset, target, "gzip", written, base_name[:-3]))
            else:
                result.sources.append(Source(member_display, member_dataset, target, "none", written, base_name))


def _copy_member(archive: zipfile.ZipFile, info: zipfile.ZipInfo, target: Path,
                 display: str, counter: dict[str, int]) -> int:
    limits = SECURITY_LIMITS
    target = checked_output_path(target)
    written = 0
    try:
        with archive.open(info) as src, open(target, "wb") as dst:
            while True:
                block = src.read(1024 * 1024)
                if not block:
                    break
                written += len(block)
                counter["total"] += len(block)
                if written > limits["max_uncompressed_bytes"] or written > info.file_size + 1024:
                    raise SecurityLimitError(f"Zip member {shown(display)} is larger than declared or allowed.")
                if counter["total"] > limits["max_archive_total_bytes"]:
                    raise SecurityLimitError("Archives expand beyond the total size limit.")
                if (written > limits["ratio_check_after_bytes"]
                        and written > limits["max_compression_ratio"] * max(1, info.compress_size)):
                    raise SecurityLimitError(
                        f"Zip member {shown(display)} exceeded the {limits['max_compression_ratio']}:1 "
                        "compression-ratio limit (possible decompression bomb).")
                dst.write(block)
    except SecurityLimitError:
        with contextlib.suppress(OSError):
            target.unlink()
        raise
    except (zipfile.BadZipFile, OSError, EOFError, zlib_error()) as exc:
        with contextlib.suppress(OSError):
            target.unlink()
        raise IDSError(f"Could not read zip member {shown(display)} ({type(exc).__name__}).")
    return written


def zlib_error() -> type:
    import zlib

    return zlib.error


class _CountingReader(io.RawIOBase):
    """Counts compressed bytes consumed, so the ratio can be checked."""

    def __init__(self, raw: Any) -> None:
        self.raw = raw
        self.count = 0

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: Any) -> int:
        data = self.raw.read(len(buffer))
        n = len(data)
        buffer[:n] = data
        self.count += n
        return n

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self.raw.close()
        super().close()


class _GuardedReader(io.RawIOBase):
    """Wraps a (possibly decompressing) stream and enforces size and ratio limits.

    Streams are checked while they are read, so a gzip bomb is stopped after a
    few megabytes instead of filling the disk or memory.
    """

    def __init__(self, inner: Any, counter: Optional[_CountingReader], name: str) -> None:
        self.inner = inner
        self.counter = counter
        self.name_for_errors = name
        self.produced = 0

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: Any) -> int:
        data = self.inner.read(len(buffer))
        n = len(data)
        buffer[:n] = data
        self.produced += n
        limits = SECURITY_LIMITS
        if self.produced > limits["max_uncompressed_bytes"]:
            raise SecurityLimitError(
                f"{shown(self.name_for_errors)} decompresses beyond the "
                f"{limits['max_uncompressed_bytes'] // 1024 ** 3} GB limit.")
        if (self.counter is not None and self.produced > limits["ratio_check_after_bytes"]
                and self.produced > limits["max_compression_ratio"] * max(1, self.counter.count)):
            raise SecurityLimitError(
                f"{shown(self.name_for_errors)} exceeded the {limits['max_compression_ratio']}:1 "
                "compression-ratio limit (possible decompression bomb).")
        return n

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self.inner.close()
        if self.counter is not None:
            with contextlib.suppress(Exception):
                self.counter.close()
        super().close()


def open_source_binary(source: Source) -> io.BufferedReader:
    """Open a source as a guarded, buffered binary stream."""
    raw = open(source.path, "rb")
    try:
        if source.compression == "gzip":
            counter = _CountingReader(raw)
            inner = gzip.GzipFile(fileobj=counter, mode="rb")
            guarded = _GuardedReader(inner, counter, source.display)
        else:
            guarded = _GuardedReader(raw, None, source.display)
        return io.BufferedReader(guarded, buffer_size=1024 * 1024)
    except Exception:
        raw.close()
        raise


class _LimitedText(io.TextIOBase):
    """A decoded text stream with a line-length limit and a per-chunk limit.

    pandas must hold a whole row before it can parse it, and readline()
    returns a whole line, so one line of several gigabytes (a malformed or
    hostile file with no line breaks) would fill memory even though the file
    is within the size limits. Reads are passed through in pieces no longer
    than max_line_chars and the characters since the last line break are
    counted across pieces; a longer line stops the file. The characters read
    for one chunk of rows are counted too (new_chunk() starts the count), so
    rows padded to tens of kilobytes cannot make one 100,000-row chunk
    gigabytes long. Both limits are far above any real dataset.
    """

    def __init__(self, inner: io.TextIOBase, display: str) -> None:
        self.inner = inner
        self.display = display
        self.line_run = 0
        self.chunk_chars = 0

    def readable(self) -> bool:
        return True

    def new_chunk(self) -> None:
        self.chunk_chars = 0

    def _checked(self, text: str) -> str:
        limits = SECURITY_LIMITS
        self.chunk_chars += len(text)
        if self.chunk_chars > limits["max_chunk_chars"]:
            raise SecurityLimitError(
                f"{shown(self.display)} has rows far longer than any network dataset (more than "
                f"{limits['max_chunk_chars'] // 1024 ** 2:,} MB of text in one chunk of "
                f"{fmt_int(SETTINGS['chunk_rows'])} rows).")
        breaks = [i for i in (text.find("\n"), text.find("\r")) if i >= 0]
        if not breaks:
            self.line_run += len(text)
        else:
            if self.line_run + min(breaks) > limits["max_line_chars"]:
                self.line_run += min(breaks)
            else:
                self.line_run = len(text) - 1 - max(text.rfind("\n"), text.rfind("\r"))
        if self.line_run > limits["max_line_chars"]:
            raise SecurityLimitError(
                f"{shown(self.display)} has a line longer than {limits['max_line_chars']:,} characters "
                "(a malformed file, or one built to exhaust memory).")
        return text

    def read(self, size: Optional[int] = -1) -> str:
        piece = SECURITY_LIMITS["max_line_chars"]
        if size is None or size < 0:
            parts = []
            while True:
                text = self.inner.read(piece)
                if not text:
                    return "".join(parts)
                parts.append(self._checked(text))
        return self._checked(self.inner.read(min(size, piece)))

    def readline(self, size: Optional[int] = -1) -> str:
        cap = SECURITY_LIMITS["max_line_chars"] + 1
        return self._checked(self.inner.readline(cap if size is None or size < 0 else min(size, cap)))

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self.inner.close()
        super().close()


def read_head(source: Source, n_bytes: int) -> bytes:
    """First n bytes of a source (decompressed), for sniffing."""
    with open_source_binary(source) as stream:
        try:
            return stream.read(n_bytes)
        except (OSError, EOFError, zlib_error()) as exc:
            raise IDSError(f"Could not read {shown(source.display)} ({type(exc).__name__}).")


# =============================================================================
# SECTION 4. INGESTION: DETECTING FORMAT, ENCODING, HEADER AND LAYOUT
# =============================================================================

_ALIAS_LOOKUP: dict[str, str] = {}
for _canon, _variants in COLUMN_ALIASES.items():
    _ALIAS_LOOKUP[_canon] = _canon
    for _variant in _variants:
        _ALIAS_LOOKUP.setdefault(_variant, _canon)
_KNOWN_NAMES = set(_ALIAS_LOOKUP) | set(KDD_FEATURES) | set(UNSW_RAW_COLUMNS) | LABEL_NAME_ALIASES

_IPV4_RE = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")
_IPV6_RE = re.compile(r"^[0-9A-Fa-f]{0,4}(:[0-9A-Fa-f]{0,4}){2,7}$")
_DATETIME_RES = [
    re.compile(r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}([ T]\d{1,2}:\d{2}(:\d{2}(\.\d+)?)?)?"),
    re.compile(r"^\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}[ T]\d{1,2}:\d{2}"),
    re.compile(r"^\d{1,2}:\d{2}(:\d{2}(\.\d+)?)?\s*([AaPp][Mm])?$"),
]
# "\d+\.?\d*" (1.2.2) took time proportional to the square of the length on
# a long run of digits that ends in a letter; "\d+(?:\.\d*)?" accepts exactly
# the same strings in linear time.
_NUMBER_RE = re.compile(r"^[+-]?(\d+(?:\.\d*)?|\.\d+)([eE][+-]?\d+)?$|^[+-]?(inf|infinity|nan)$", re.IGNORECASE)


def normalize_name(name: Any) -> str:
    """Trim, lowercase and turn punctuation into underscores.

    " Flow Bytes/s" becomes "flow_bytes_s" and "Destination Port" becomes
    "destination_port", so small spelling differences between files stop
    mattering before the alias table is applied.
    """
    import unicodedata

    ascii_name = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode("ascii")
    value = re.sub(r"[^a-z0-9]+", "_", ascii_name.strip().lower()).strip("_")
    return value or "col"


def unique_names(names: Sequence[str]) -> list[str]:
    """Make duplicate names unique: CIC-IDS2017 repeats "Fwd Header Length"."""
    seen: Counter = Counter()
    used: set[str] = set()
    out: list[str] = []
    for name in names:
        seen[name] += 1
        candidate = name if seen[name] == 1 else f"{name}_{seen[name]}"
        while candidate in used:
            seen[name] += 1
            candidate = f"{name}_{seen[name]}"
        used.add(candidate)
        out.append(candidate)
    return out


def canonical_names(norm_names: Sequence[str]) -> list[str]:
    """Apply the alias table; the first column wins if two map to one name."""
    out: list[str] = []
    used: set[str] = set()
    for name in norm_names:
        canon = _ALIAS_LOOKUP.get(name, name)
        if canon in used:
            canon = name if name not in used else f"{name}_dup"
        used.add(canon)
        out.append(canon)
    return out


def fingerprint_columns(norm_names: Sequence[str], has_header: bool, layout: str) -> str:
    text = ("H|" if has_header else f"N|{layout}|") + "|".join(norm_names)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def detect_encoding(head: bytes) -> tuple[str, str]:
    """Return (codec, note). UTF-8 first, then CP1252, then Latin-1.

    Only the head of the file is checked here; if a later part of the file
    fails to decode, the reader restarts with the next fallback encoding.
    """
    if head.startswith(codecs.BOM_UTF8):
        return "utf-8-sig", "UTF-8 (with BOM)"
    if head.startswith(codecs.BOM_UTF16_LE) or head.startswith(codecs.BOM_UTF16_BE):
        return "utf-16", "UTF-16 (with BOM)"
    decoder = codecs.getincrementaldecoder("utf-8")()
    try:
        decoder.decode(head, final=False)
        return "utf-8", "UTF-8"
    except UnicodeDecodeError:
        pass
    try:
        head.decode("cp1252")
        return "cp1252", "CP1252 (UTF-8 failed)"
    except UnicodeDecodeError:
        return "latin-1", "Latin-1 (UTF-8 and CP1252 failed)"


ENCODING_FALLBACKS = ("utf-8", "cp1252", "latin-1")


def next_encoding(current: str) -> Optional[str]:
    order = list(ENCODING_FALLBACKS)
    base = "utf-8" if current in ("utf-8-sig", "utf-8") else current
    if base not in order:
        return None
    index = order.index(base)
    return order[index + 1] if index + 1 < len(order) else None


def decode_head(head: bytes, encoding: str, truncated: bool) -> list[str]:
    text = head.decode(encoding, errors="replace")
    lines = text.splitlines()
    if truncated and lines:
        lines = lines[:-1]  # The last line may be cut in the middle.
    return lines


def _split_line(line: str, delimiter: str) -> list[str]:
    if delimiter == "whitespace":
        return line.split()
    try:
        return next(csv.reader([line], delimiter=delimiter, quotechar='"'))
    except (csv.Error, StopIteration):
        return line.split(delimiter)


def detect_delimiter(lines: Sequence[str]) -> tuple[str, float]:
    """Pick the delimiter that splits lines into a consistent number of fields.

    Among delimiters that split at least 90% of lines the same way, the one
    producing the most fields wins. Whitespace is a last resort: a timestamp
    such as "2026-07-04 10:00:00" splits every row of a comma file into
    exactly two whitespace fields, which looks consistent but is wrong.
    """
    sample = [line for line in lines if line.strip()][:200]
    if not sample:
        return ",", 0.0
    options: dict[str, tuple[float, int]] = {}
    for delimiter in [",", "\t", ";", "|", "whitespace"]:
        counts = [len(_split_line(line, delimiter)) for line in sample]
        mode, freq = Counter(counts).most_common(1)[0]
        if mode >= 2:
            options[delimiter] = (freq / len(counts), mode)
    if not options:
        return ",", 0.0
    good = {d: v for d, v in options.items() if v[0] >= 0.9 and d != "whitespace"}
    if good:
        best = max(good, key=lambda d: (good[d][1], good[d][0]))
        return best, good[best][0]
    if "whitespace" in options and options["whitespace"][0] >= 0.9:
        return "whitespace", options["whitespace"][0]
    best = max(options, key=lambda d: (options[d][0], options[d][1]))
    return best, options[best][0]


def looks_numeric(value: str) -> bool:
    return bool(_NUMBER_RE.match(value.strip())) if value is not None else False


def detect_header(rows: Sequence[Sequence[str]]) -> tuple[bool, str]:
    """Decide whether the first row is a header, with a short reason."""
    if not rows:
        return False, "empty file"
    first = [str(v) for v in rows[0]]
    rest = [r for r in rows[1:101] if len(r) == len(first)]
    norm_first = [normalize_name(v) for v in first]
    known = sum(1 for n in norm_first if n in _KNOWN_NAMES)
    if known >= max(2, int(0.3 * len(first))):
        return True, f"{known} of {len(first)} names match the alias table"
    if not rest:
        nonnumeric = sum(1 for v in first if not looks_numeric(v))
        return nonnumeric == len(first), "single data row"
    numeric_cols = []
    for j in range(len(first)):
        values = [r[j] for r in rest if str(r[j]).strip()]
        if values and sum(looks_numeric(v) for v in values) >= 0.9 * len(values):
            numeric_cols.append(j)
    if numeric_cols:
        text_in_numeric = sum(1 for j in numeric_cols if not looks_numeric(first[j]))
        share = text_in_numeric / len(numeric_cols)
        if share >= 0.5:
            return True, "first row is text where the data below is numeric"
        if share == 0:
            return False, "first row has the same value types as the data"
    # All-text tables: header values are distinct, name-like and never repeat below.
    name_like = all(re.match(r"^[A-Za-z_][A-Za-z0-9 _./()-]*$", v.strip() or "-") for v in first)
    repeats = sum(1 for j, v in enumerate(first) if any(str(r[j]) == v for r in rest))
    if name_like and len(set(first)) == len(first) and repeats == 0:
        return True, "first row holds distinct name-like values that never repeat"
    return False, "first row looks like data"


def _int_in_range(text: str, low: int, high: int) -> bool:
    """Whether text is a whole number from low to high.

    Python refuses to convert a string of more than 4,300 digits to int
    (ValueError); in 1.2.2 one such value in a headerless file stopped the
    whole run. A number that long is never a port or a code, so it is simply
    out of range.
    """
    if not re.fullmatch(r"\d+", text):
        return False
    try:
        number = int(text)
    except ValueError:
        return False
    return low <= number <= high


def _check_column(rows: Sequence[Sequence[str]], index: int, kind: str, arg: Any) -> bool:
    values = [str(r[index]).strip() for r in rows if len(r) > index and str(r[index]).strip()]
    if not values:
        return False
    if kind == "numeric":
        hits = sum(looks_numeric(v) for v in values)
    elif kind == "in_set":
        hits = sum(v in arg for v in values)
    elif kind == "text":
        hits = sum(not looks_numeric(v) for v in values)
    elif kind == "int_range":
        low, high = arg
        hits = sum(1 for v in values if _int_in_range(v, low, high))
    elif kind == "ipv4":
        hits = sum(bool(_IPV4_RE.match(v)) for v in values)
    else:
        return False
    return hits >= 0.95 * len(values)


def match_builtin_layout(rows: Sequence[Sequence[str]]) -> Optional[str]:
    """Match a headerless file to a built-in layout by column count and values."""
    if not rows:
        return None
    width = Counter(len(r) for r in rows).most_common(1)[0][0]
    sample = [r for r in rows[:500] if len(r) == width]
    for name, spec in BUILTIN_LAYOUTS.items():
        if len(spec["columns"]) != width:
            continue
        if all(_check_column(sample, idx, kind, arg) for idx, kind, arg in spec["checks"]):
            return name
    return None


def parse_arff_header(lines: Sequence[str]) -> tuple[list[tuple[str, str]], int]:
    """Parse ARFF @attribute lines; return [(name, type)] and the data start line."""
    attributes: list[tuple[str, str]] = []
    for index, line in enumerate(lines):
        stripped = line.strip()
        if not stripped or stripped.startswith("%"):
            continue
        lower = stripped.lower()
        if lower.startswith("@relation"):
            continue
        if lower.startswith("@attribute"):
            rest = stripped[len("@attribute"):].strip()
            if rest[:1] in ("'", '"'):
                quote = rest[0]
                end = rest.find(quote, 1)
                if end < 0:
                    raise IDSError("Malformed ARFF attribute line (unclosed quote).")
                name, kind = rest[1:end], rest[end + 1:].strip()
            else:
                pieces = rest.split(None, 1)
                name, kind = pieces[0], (pieces[1] if len(pieces) > 1 else "")
            low_kind = kind.lower()
            if low_kind.startswith("{"):
                arff_type = "nominal"
            elif low_kind.startswith(("numeric", "real", "integer")):
                arff_type = "numeric"
            elif low_kind.startswith("date"):
                arff_type = "date"
            else:
                arff_type = "string"
            attributes.append((name, arff_type))
            if len(attributes) > SECURITY_LIMITS["max_columns"]:
                raise SecurityLimitError("ARFF file declares more attributes than the column limit.")
            continue
        if lower.startswith("@data"):
            return attributes, index + 1
    raise IDSError("ARFF header has no @data section in the first part of the file.")


def _kind_of(series: pd.Series) -> dict[str, Any]:
    """Profile one column: type guess, distinct values, missing values, samples."""
    text = series.astype(object)
    present_mask = text.notna() & (text.map(lambda v: str(v).strip() != ""))
    present = text[present_mask].map(lambda v: str(v).strip())
    n_total = int(len(text))
    n_present = int(len(present))
    info: dict[str, Any] = {
        "rows": n_total,
        "missing": n_total - n_present,
        "missing_pct": round(100.0 * (n_total - n_present) / max(1, n_total), 2),
        "distinct": int(present.nunique()),
        "samples": [shown(v, 40) for v in pd.unique(present)[:5]],
    }
    if n_present == 0:
        info["kind"] = "empty"
        return info
    numeric = pd.to_numeric(present, errors="coerce")
    numeric_share = float(numeric.notna().mean())
    distinct_ratio = info["distinct"] / max(1, n_present)
    info["numeric_pct"] = round(100.0 * numeric_share, 1)
    if numeric_share >= 0.95:
        finite = numeric[np.isfinite(numeric)]
        integer_like = bool(len(finite)) and bool(np.all(np.mod(finite, 1) == 0))
        # A row counter goes up by exactly one; a sorted feature does not.
        counter = len(finite) > 1 and bool(np.all(np.diff(finite.to_numpy(dtype="float64")) == 1))
        if integer_like and n_present >= 100 and distinct_ratio >= 0.98 and counter:
            info["kind"] = "id"
        else:
            info["kind"] = "numeric"
        info["has_inf"] = bool(np.isinf(numeric).any())
        return info
    lengths = present.map(len)
    ip_share = float(present.map(lambda v: bool(_IPV4_RE.match(v) or _IPV6_RE.match(v))).mean())
    dt_share = float(present.map(lambda v: any(r.match(v) for r in _DATETIME_RES)).mean())
    if ip_share >= 0.9:
        info["kind"] = "ip"
    elif dt_share >= 0.9:
        info["kind"] = "datetime"
    elif float(lengths.mean()) > 40:
        info["kind"] = "text"
    elif n_present >= 100 and distinct_ratio >= 0.98:
        info["kind"] = "id"
    elif info["distinct"] > 1000 and distinct_ratio > 0.3:
        info["kind"] = "text"
    else:
        info["kind"] = "categorical"
    return info


def profile_frame(frame: pd.DataFrame) -> dict[str, dict[str, Any]]:
    return {str(column): _kind_of(frame[column]) for column in frame.columns}


# =============================================================================
# SECTION 5. SCHEMA MAPPING AND LABELS
# Decides, per file, which column is the label, which are features, which are
# dropped (and why), and saves editable proposals for unfamiliar layouts.
# =============================================================================

_POSITIVE_VALUES = {"1", "true", "yes", "t", "y"}
_NEGATIVE_VALUES = {"0", "false", "no", "f", "n"}


def normalize_label(value: Any) -> Optional[str]:
    """Normalize a raw label: "normal." -> "normal", "Web Attack \x96 XSS" -> "web_attack_xss".

    Any run of characters that is not a letter or digit becomes one
    underscore. That one rule absorbs KDD's trailing periods, CIC-IDS2017's
    spaces and mis-encoded dashes (a replacement character, a CP1252 dash or
    a Latin-1 control byte all look the same afterwards) and stray spaces.
    """
    if value is None:
        return None
    if isinstance(value, (float, np.floating)):
        if not math.isfinite(float(value)):
            return None
        if float(value).is_integer():
            return str(int(value))
    if isinstance(value, (bool, np.bool_)):
        return "1" if value else "0"
    text = str(value).strip()
    if not text or text.lower() in ("nan", "none", "null", "<na>"):
        return None
    if re.fullmatch(r"[+-]?\d+\.0+", text):
        text = text.split(".")[0]
    lowered = text.lower()
    norm = re.sub(r"[^a-z0-9]+", "_", lowered).strip("_")
    return norm or None


def _keyword_category(norm: str) -> Optional[str]:
    for pattern, category in LABEL_KEYWORD_RULES:
        if re.search(pattern, norm):
            return category
    return None


def dataset_key(name: Any) -> str:
    """How dataset names are matched across runs and on the command line:
    case and punctuation are ignored, so "UNSW-NB15" and "unsw_nb15" match."""
    return re.sub(r"[^0-9a-z]", "", str(name).lower())


def attack_type_key(label: Any) -> str:
    """The name used to compare attack types between training and test files.

    Case, separators and a DrDoS_ prefix are ignored, so CIC-DDoS2019's
    "DrDoS_LDAP" (testing files) and "LDAP" (training files) are one type, as
    are "UDP-lag" and "UDPLag".
    """
    key = re.sub(r"[^0-9a-z]", "", str(label).lower())
    if key.startswith("drdos") and len(key) > len("drdos"):
        key = key[len("drdos"):]
    return key


def classify_label(norm: str) -> tuple[str, str]:
    """Map one normalized label to (category, how). how: benign/map/keyword/generic/unmapped.

    The explicit LABEL_MAP always wins over the keyword rules."""
    if norm in BENIGN_LABELS:
        return "benign", "benign"
    if norm in GENERIC_MALICIOUS_LABELS:
        return BINARY_MALICIOUS, "generic"
    if norm in LABEL_MAP:
        return LABEL_MAP[norm], "map"
    keyword = _keyword_category(norm)
    if keyword:
        return keyword, "keyword"
    return "unknown_attack", "unmapped"


def is_binary_value_set(values: Iterable[str]) -> bool:
    vals = {v for v in values if v is not None}
    return 1 <= len(vals) <= 2 and vals <= (_POSITIVE_VALUES | _NEGATIVE_VALUES)


@dataclass
class FileSpec:
    """Everything decided about one input file before its rows are read."""

    source: Source
    dataset: str
    status: str = "pending"          # ok, unlabeled, uncertain, skipped, error
    reason: str = ""
    fmt: str = ""                    # delimited, arff, parquet
    encoding: str = ""
    encoding_note: str = ""
    delimiter: str = ""
    has_header: bool = False
    header_note: str = ""
    layout: str = ""                 # built-in layout name, "header" or "generic"
    family: str = ""
    raw_names: list[str] = field(default_factory=list)
    norm_names: list[str] = field(default_factory=list)
    canon_names: list[str] = field(default_factory=list)
    arff_data_line: int = 0
    fingerprint: str = ""
    profile: dict[str, dict[str, Any]] = field(default_factory=dict)
    label: Optional[str] = None
    label_confidence: str = ""
    label_how: str = ""
    candidates: list[dict[str, Any]] = field(default_factory=list)
    label_scan: dict[str, dict[str, int]] = field(default_factory=dict)  # values found across a sorted file
    binary_col: Optional[str] = None
    benign_values: list[str] = field(default_factory=list)
    benign_how: str = ""
    label_is_binary: bool = False
    features: list[str] = field(default_factory=list)
    feature_types: dict[str, str] = field(default_factory=dict)
    dropped: list[dict[str, str]] = field(default_factory=list)
    context: list[str] = field(default_factory=list)
    text_sources: dict[str, list[str]] = field(default_factory=dict)
    proposal_file: str = ""
    proposal_status: str = ""
    role: str = ""
    group: str = ""

    def column_map(self) -> list[dict[str, str]]:
        return [{"raw": shown(r, 60), "normalized": n, "canonical": c}
                for r, n, c in zip(self.raw_names, self.norm_names, self.canon_names)]


@dataclass
class Overrides:
    label_column: Optional[str] = None
    benign_value: Optional[str] = None
    proposals_dir: Optional[Path] = None


def _name_in(name: str, words: Sequence[str]) -> bool:
    return any(word in name for word in words)


def label_values_across_file(spec: FileSpec, column: str) -> Optional[Counter]:
    """Values of one column from across the whole file, not just its first rows.

    Files sorted by label start with thousands of rows of one class
    (CIC-DDoS2019's NTP-testing file opens with 134,000 DrDoS_NTP rows), so
    a label-named column can look constant in the profiled rows. Parquet: the
    column is read in full. Plain text on disk: rows are parsed at evenly
    spaced spots across the file. Compressed text: the file is streamed.
    Returns value counts (normalized labels), or None if the file cannot be read.
    """
    index = spec.canon_names.index(column)
    limit = int(SETTINGS["max_label_cardinality"]) + 1
    counts: Counter = Counter()

    def add(values: pd.Series) -> None:
        for value, n in values.dropna().map(normalize_label).value_counts().items():
            if value is not None:
                counts[value] += int(n)

    try:
        if spec.fmt == "parquet":
            parquet = open_parquet(spec.source.path, spec.source.display)
            names = list(parquet.schema_arrow.names)
            use = [names[index]] if names.count(names[index]) == 1 else None
            for batch in iter_parquet_batches(parquet, spec.source.display, int(SETTINGS["chunk_rows"]), use):
                frame = batch.to_pandas()
                add(frame.iloc[:, 0 if use else index].astype(object))
                if len(counts) > limit:
                    break
        elif spec.fmt == "delimited" and spec.source.compression == "none":
            size = spec.source.path.stat().st_size
            windows = max(1, int(SETTINGS["label_scan_windows"]))
            span = 64 * 1024
            sep = r"\s+" if spec.delimiter == "whitespace" else spec.delimiter
            with open(spec.source.path, "rb") as handle:
                for k in range(windows):
                    offset = int(size * k / windows)
                    handle.seek(offset)
                    lines = handle.read(span).decode(spec.encoding or "utf-8", errors="replace").splitlines()
                    lines = lines[1:-1] if offset else lines[int(spec.has_header):-1]
                    if not lines:
                        continue
                    part = pd.read_csv(io.StringIO("\n".join(lines)), sep=sep, header=None, names=spec.canon_names,
                                       dtype=str, index_col=False, skipinitialspace=True, on_bad_lines="skip",
                                       engine="c", quotechar='"')
                    add(part[column])
                    if len(counts) > limit:
                        break
        else:
            stats = _new_stats()
            for frame in iter_raw_chunks(spec, stats):
                add(frame[column].astype(object))
                if len(counts) > limit:
                    break
    except Exception as exc:  # a failed look leaves the decision to the profiled rows
        LOG.debug("label scan of %s failed: %s", shown(spec.source.display), exc)
        return None
    return counts


def score_label_candidates(sample: pd.DataFrame, spec: FileSpec,
                           across: Optional[dict[str, Counter]] = None) -> list[dict[str, Any]]:
    """Score every column as a possible label, with readable reasons.

    across: values read across the whole file for label-named columns that
    hold one value in the profiled rows (see label_values_across_file). A
    column with a real name that is neither label-like nor holds label-like
    values (such as fwd_psh_flags, a 0/1 TCP flag count) is never a label.
    """
    candidates: list[dict[str, Any]] = []
    last = spec.canon_names[-1] if spec.canon_names else ""
    max_card = int(SETTINGS["max_label_cardinality"])
    across = across or {}
    for column in spec.canon_names:
        prof = spec.profile.get(column, {})
        kind = prof.get("kind", "empty")
        if kind in ("ip", "datetime", "id", "text", "empty"):
            continue
        if (column in IDENTIFIER_COLUMNS or column in METADATA_COLUMNS or column in COLUMN_ALIASES
                or is_label_proxy_name(column)):
            continue
        whole_file = across.get(column)
        distinct = len(whole_file) if whole_file else int(prof.get("distinct", 0))
        if distinct > max_card or distinct < 1:
            continue
        if whole_file:
            values = set(whole_file)
        else:
            values = {normalize_label(v) for v in pd.unique(sample[column].dropna())}
        values.discard(None)
        score, reasons = 0.0, []
        if whole_file:
            reasons.append("values read across the whole file (its first rows hold one value)")
        name_match = column in LABEL_NAME_ALIASES
        if name_match:
            score += 3.0
            reasons.append("name looks like a label")
        elif _name_in(column, LABEL_NAME_KEYWORDS):
            score += 1.5
            reasons.append("name contains a label word")
        score += 1.0
        reasons.append(f"{distinct} distinct values")
        binary = is_binary_value_set(values) and len(values) == 2
        benign_hits = values & BENIGN_LABELS
        known = [v for v in values if v in LABEL_MAP or v in GENERIC_MALICIOUS_LABELS or _keyword_category(v)]
        non_benign = [v for v in values if v not in BENIGN_LABELS]
        known_share = len(known) / len(non_benign) if non_benign else 0.0
        if benign_hits:
            score += 2.0
            reasons.append("contains a benign value such as normal or benign")
        if known:
            # Weighted by coverage: one value that happens to contain "web"
            # must not outscore a real label column.
            score += 2.0 * known_share + (1.0 if known_share >= 0.5 else 0.0)
            reasons.append(f"{len(known)} of {len(non_benign)} attack-like values are known attack names")
        if binary:
            score += 0.5
            reasons.append("0/1 values")
        elif kind == "numeric" and not name_match:
            score -= 2.0
        if column == last:
            score += 0.5
            reasons.append("last column")
        name_like = name_match or _name_in(column, LABEL_NAME_KEYWORDS)
        if not (name_like or benign_hits or known or spec.layout == "generic"):
            continue  # a named feature column (such as fwd_psh_flags) is never a label
        if distinct == 1 and not (benign_hits or known or (name_match and whole_file)):
            continue  # one unrecognized value: a constant, not a label
        if score >= 1.5:
            candidates.append({"column": column, "score": round(score, 2), "binary": binary,
                               "name_match": name_match,
                               "recognized": bool(benign_hits) or binary or known_share >= 0.5,
                               "reasons": reasons})
    candidates.sort(key=lambda c: (-c["score"], spec.canon_names.index(c["column"])))
    return candidates


def find_binary_companion(sample: pd.DataFrame, spec: FileSpec, label: str) -> tuple[Optional[str], Optional[str]]:
    """Find a 0/1 label that agrees with a category label (as in UNSW-NB15).

    Returns (column, benign_value). Agreement is checked on the sample: every
    row whose category is benign (or blank) must carry the same 0/1 value.
    That also confirms which 0/1 value means benign, from the data itself.
    """
    categories = sample[label].map(normalize_label)
    kinds = categories.map(lambda v: "missing" if v is None else ("benign" if v in BENIGN_LABELS else "attack"))
    for column in spec.canon_names:
        if column == label or not (column in LABEL_NAME_ALIASES or _name_in(column, LABEL_NAME_KEYWORDS)):
            continue
        values = sample[column].map(normalize_label)
        distinct = set(values.dropna())
        if not (1 <= len(distinct) <= 2 and is_binary_value_set(distinct)):
            continue
        # Benign evidence: rows labeled benign, or (UNSW raw files) rows whose
        # category is blank, which is how those files mark normal traffic.
        on_benign = values[kinds == "benign"]
        if len(on_benign) == 0:
            on_benign = values[kinds == "missing"]
        on_attack = values[kinds == "attack"]
        if len(on_benign) == 0:
            return column, None
        for candidate in sorted(distinct):
            benign_ok = float((on_benign == candidate).mean()) >= 0.99
            attack_ok = len(on_attack) == 0 or float((on_attack != candidate).mean()) >= 0.99
            if benign_ok and attack_ok:
                return column, candidate
    return None, None


def is_label_proxy_name(column: str) -> bool:
    """True for names of numeric class codes or difficulty scores (classnum, label_id, ...)."""
    return any(re.search(pattern, column) for pattern in LABEL_PROXY_NAME_PATTERNS)


def text_feature_names(column: str) -> list[str]:
    return [f"{column}__{name}" for name in TEXT_FEATURES]


DERIVED_SUFFIXES = (set(TEXT_FEATURES) | set(URL_FEATURES) | set(USER_AGENT_FEATURES) | set(PORT_FEATURES)
                    | set(SOURCE_PORT_FEATURES))


def derived_parts(name: str) -> tuple[str, str]:
    """("url", "sql") for "url__sql"; ("", "") when the name is not derived."""
    base, _, suffix = name.rpartition("__")
    return (base, suffix) if base and suffix in DERIVED_SUFFIXES else ("", "")


def feature_family(name: str) -> str:
    """Which derived family a feature belongs to ("" for ordinary columns)."""
    base, suffix = derived_parts(name)
    if not base:
        return ""
    if suffix in TEXT_FEATURES:
        return f"text patterns of {base}"
    if suffix in URL_FEATURES:
        return f"URL structure of {base}"
    if suffix in USER_AGENT_FEATURES:
        return f"user-agent family of {base}"
    if suffix in SOURCE_PORT_FEATURES:
        return f"source-port range of {base}"
    return f"service-port flags of {base}"


def _add_derived(spec: "FileSpec", column: str, suffixes: Iterable[str]) -> None:
    for suffix in suffixes:
        name = f"{column}__{suffix}"
        if name not in spec.features:
            spec.features.append(name)
            spec.feature_types[name] = "numeric"
            spec.text_sources.setdefault(column, []).append(name)


def infer_benign_value(column: str, values: set[str]) -> tuple[Optional[str], str]:
    """Which 0/1 value means benign, judged from the column name."""
    positive = next((v for v in values if v in _POSITIVE_VALUES), "1")
    negative = next((v for v in values if v in _NEGATIVE_VALUES), "0")
    if _name_in(column, POSITIVE_MEANS_BENIGN):
        return positive, f"the name '{column}' means 1 = benign"
    if _name_in(column, POSITIVE_MEANS_ATTACK):
        return negative, f"the name '{column}' means 1 = attack"
    return None, f"the name '{column}' does not say which value is benign"


# ----------------------------------------------------------------------------
# Proposals: editable JSON files keyed by a fingerprint of the column names.
# ----------------------------------------------------------------------------
_PROPOSAL_KEYS = {
    "tool", "tool_version", "fingerprint", "created", "example_file", "has_header", "columns",
    "canonical_columns", "label_column", "label_confidence", "label_candidates",
    "binary_label_column", "benign_values", "feature_columns", "drop_columns", "confirmed",
    "confirmed_by", "how_to_confirm", "column_profile",
}


def proposal_path(proposals_dir: Path, fingerprint: str) -> Path:
    return Path(proposals_dir) / f"layout_{fingerprint}.json"


def load_proposal(path: Path, spec: FileSpec) -> Optional[dict[str, Any]]:
    """Read a proposal with the json module and validate every field.

    Proposal files are user-editable, so they are untrusted input: no eval,
    a size cap, a fixed set of keys, type checks, and every column name must
    exist in the file it describes.
    """
    if path.is_symlink():
        raise SecurityLimitError(f"Proposal {shown(path.name)} is a symbolic link; proposals are read only as "
                                 "plain files inside the proposals folder.", "Delete the link and run again.")
    if not path.is_file():
        return None
    if path.stat().st_size > SECURITY_LIMITS["max_proposal_bytes"]:
        raise SecurityLimitError(f"Proposal {shown(path.name)} is larger than the size limit.")
    data = load_json_file(path, f"Proposal {shown(path.name)}",
                          "Fix the file or delete it to let the tool write a new one.")
    problems = validate_proposal(data, spec)
    if problems:
        raise IDSError(f"Proposal {shown(path.name)} failed validation: " + "; ".join(problems[:5]),
                       "Fix the listed fields, or delete the file to start over.")
    return data


def load_json_file(path: Path, what: str, hint: str = "") -> Any:
    """Parse an untrusted JSON file (already size-checked by the caller).

    The json module raises RecursionError, not a JSON error, on deeply nested
    input such as 100,000 opening brackets; 1.2.2 caught only JSON errors, so
    one planted file stopped the whole run (for the trend chart, after all the
    training was done). Every parsing failure now means "invalid file".
    """
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise IDSError(f"{what} is not valid JSON ({type(exc).__name__}).", hint)


def validate_proposal(data: Any, spec: FileSpec) -> list[str]:
    problems: list[str] = []
    if not isinstance(data, dict):
        return ["top level must be a JSON object"]
    unknown = set(data) - _PROPOSAL_KEYS
    if unknown:
        problems.append("unknown keys: " + ", ".join(sorted(shown(k, 30) for k in unknown)[:5]))
    if data.get("fingerprint") != spec.fingerprint:
        problems.append("fingerprint does not match this file's columns")
    if not isinstance(data.get("confirmed", False), bool):
        problems.append("confirmed must be true or false")
    names = set(spec.canon_names) | set(spec.norm_names)

    def known_feature(value: str) -> bool:
        base, _ = derived_parts(value)
        return value in names or (bool(base) and base in names)

    for key in ("label_column", "binary_label_column"):
        value = data.get(key)
        if value is not None and (not isinstance(value, str) or value not in names):
            problems.append(f"{key} must be null or one of the file's columns")
    benign = data.get("benign_values", [])
    if not isinstance(benign, list) or len(benign) > 10 or not all(isinstance(v, str) and len(v) <= 100 for v in benign):
        problems.append("benign_values must be a short list of strings")
    features = data.get("feature_columns", [])
    if not isinstance(features, list) or not all(isinstance(v, str) and known_feature(v) for v in features):
        problems.append("feature_columns must list columns that exist in the file")
    drops = data.get("drop_columns", [])
    if not isinstance(drops, list):
        problems.append("drop_columns must be a list")
    else:
        for item in drops:
            column = item.get("column") if isinstance(item, dict) else item
            if not isinstance(column, str) or column not in names:
                problems.append("drop_columns entries must name columns that exist in the file")
                break
    label = data.get("label_column")
    if isinstance(features, list) and label in features:
        problems.append("the label column cannot also be a feature")
    return problems


def _canon(spec: FileSpec, name: Optional[str]) -> Optional[str]:
    """Accept a normalized or canonical name and return the canonical one."""
    if name is None:
        return None
    if name in spec.canon_names:
        return name
    if name in spec.norm_names:
        return spec.canon_names[spec.norm_names.index(name)]
    normalized = normalize_name(name)
    if normalized in spec.norm_names:
        return spec.canon_names[spec.norm_names.index(normalized)]
    if normalized in spec.canon_names:
        return normalized
    return None


# Column names that suggest secrets or personal data. Their sample values
# never go into proposals or summaries, whatever their type.
SENSITIVE_NAME_HINTS = ("pass", "pwd", "secret", "token", "key", "auth", "cookie", "session", "credential",
                        "email", "mail", "phone", "ssn", "user", "login", "account", "card", "host", "mac",
                        "address", "location", "first_name", "last_name", "full_name")


def shareable_profile(profile: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Column profiles with sample values withheld wherever they could be sensitive.

    Proposals and inspect summaries show a few sample values per column to
    help people pick the label column, and they are often shared. Samples of
    IP-address, timestamp, identifier and free-text columns (URLs with tokens
    in them, user agents, payloads) and of columns whose names suggest secrets
    or personal data are withheld; labels and numeric or categorical features
    keep theirs. Only this written copy changes: the profile used for every
    decision is untouched.
    """
    out: dict[str, dict[str, Any]] = {}
    for column, info in profile.items():
        copy_info = dict(info)
        kind = info.get("kind")
        name = str(column).lower()
        reason = ""
        if kind in ("ip", "datetime", "id", "text"):
            reason = f"{kind} column"
        elif any(hint in name for hint in SENSITIVE_NAME_HINTS):
            reason = "the column name suggests secret or personal data"
        if reason and info.get("samples"):
            copy_info["samples"] = []
            copy_info["samples_withheld"] = reason
        out[column] = copy_info
    return out


def build_proposal(spec: FileSpec, confirmed: bool, confirmed_by: str = "") -> dict[str, Any]:
    return {
        "tool": TOOL_NAME,
        "tool_version": __version__,
        "fingerprint": spec.fingerprint,
        "created": _dt.datetime.now().isoformat(timespec="seconds"),
        "example_file": shown(spec.source.display, 200),
        "has_header": spec.has_header,
        "columns": spec.norm_names,
        "canonical_columns": spec.canon_names,
        "label_column": spec.label,
        "label_confidence": spec.label_confidence,
        "label_candidates": spec.candidates[:6],
        "binary_label_column": spec.binary_col,
        "benign_values": list(spec.benign_values),
        "feature_columns": list(spec.features),
        "drop_columns": spec.dropped,
        "column_profile": {k: {kk: v.get(kk) for kk in ("kind", "distinct", "missing_pct", "samples",
                                                         "samples_withheld") if kk in v}
                           for k, v in shareable_profile(spec.profile).items()},
        "confirmed": confirmed,
        "confirmed_by": confirmed_by,
        "how_to_confirm": ("Check label_column, binary_label_column, benign_values, feature_columns and "
                           "drop_columns, then set confirmed to true. Confirmed proposals are reused "
                           "automatically for every file with these columns."),
    }


def _drop(spec: FileSpec, column: str, reason: str, confidence: str = "high") -> None:
    spec.dropped.append({"column": column, "reason": reason, "confidence": confidence})


def decide_columns(spec: FileSpec, sample: pd.DataFrame, overrides: Overrides) -> None:
    """Choose the label, the features and the dropped columns for one file."""
    spec.dropped, spec.features, spec.feature_types, spec.context = [], [], {}, []
    spec.text_sources = {}
    proposal: Optional[dict[str, Any]] = None
    ppath: Optional[Path] = None
    if spec.layout not in BUILTIN_LAYOUTS and overrides.proposals_dir is not None:
        ppath = proposal_path(overrides.proposals_dir, spec.fingerprint)
        spec.proposal_file = ppath.name
        existing = load_proposal(ppath, spec)
        if existing and existing.get("confirmed"):
            proposal = existing
            spec.proposal_status = "confirmed"
    override_label = _canon(spec, overrides.label_column) if overrides.label_column else None
    # A label-named column with one value in the profiled rows may come from a
    # file sorted by label: look across the whole file before deciding.
    across: dict[str, Counter] = {}
    if spec.layout not in BUILTIN_LAYOUTS and not override_label and proposal is None:
        for column in spec.canon_names:
            if column in LABEL_NAME_ALIASES and column in sample.columns and sample[column].nunique(dropna=True) == 1:
                values = label_values_across_file(spec, column)
                if values:
                    across[column] = values
    spec.label_scan = {c: dict(v.most_common(12)) for c, v in across.items()}
    spec.candidates = score_label_candidates(sample, spec, across) if spec.layout not in BUILTIN_LAYOUTS else []

    # 1. The label column.
    if override_label:
        spec.label, spec.label_confidence, spec.label_how = override_label, "confirmed", "--label-column"
    elif proposal is not None:
        spec.label = _canon(spec, proposal.get("label_column"))
        spec.label_confidence, spec.label_how = "confirmed", "confirmed proposal"
    elif spec.layout in BUILTIN_LAYOUTS:
        layout_label = BUILTIN_LAYOUTS[spec.layout]["label"]
        spec.label = _canon(spec, layout_label) if layout_label else None
        spec.label_confidence, spec.label_how = "high", f"built-in layout {spec.layout}"
    elif spec.candidates:
        top = spec.candidates[0]
        second = spec.candidates[1] if len(spec.candidates) > 1 else None
        margin = top["score"] - (second["score"] if second else 0.0)
        companion_ok = False
        if second is not None and second["binary"] and not top["binary"]:
            companion, _ = find_binary_companion(sample, spec, top["column"])
            companion_ok = companion == second["column"]
        if top["score"] >= 5.0 and top["recognized"] and (margin >= 2.0 or companion_ok):
            confidence = "high"
        elif top["score"] >= 3.5:
            confidence = "medium"
        else:
            confidence = "low"
        spec.label, spec.label_confidence, spec.label_how = top["column"], confidence, "scored candidates"

    # 2. A second, binary label that agrees with the category label.
    if spec.label is not None:
        if proposal is not None and proposal.get("binary_label_column"):
            spec.binary_col = _canon(spec, proposal["binary_label_column"])
        else:
            companion, benign_value = find_binary_companion(sample, spec, spec.label)
            spec.binary_col = companion
            if companion and benign_value is not None:
                spec.benign_values = [benign_value]
                spec.benign_how = f"cross-checked against '{spec.label}'"
        if spec.label in across:
            label_values = set(across[spec.label])
        else:
            label_values = {normalize_label(v) for v in pd.unique(sample[spec.label].dropna())}
        label_values.discard(None)
        spec.label_is_binary = is_binary_value_set(label_values) and not (label_values & BENIGN_LABELS)
        # 3. Which 0/1 value means benign.
        benign_source = None
        if overrides.benign_value is not None:
            spec.benign_values = [normalize_label(overrides.benign_value) or ""]
            benign_source = "--benign-value"
        elif proposal is not None and proposal.get("benign_values"):
            spec.benign_values = [normalize_label(v) or "" for v in proposal["benign_values"]]
            benign_source = "confirmed proposal"
        if benign_source:
            spec.benign_how = benign_source
        elif spec.label_is_binary and not spec.benign_values:
            value, how = infer_benign_value(spec.label, label_values)
            if value is not None:
                spec.benign_values, spec.benign_how = [value], how
            else:
                spec.benign_how = how

    # 4. Features and dropped columns.
    proposal_features = None
    if proposal is not None:
        proposal_features = {_canon(spec, c) for c in proposal.get("feature_columns", [])}
        for item in proposal.get("drop_columns", []):
            column = _canon(spec, item.get("column") if isinstance(item, dict) else item)
            reason = item.get("reason", "dropped in confirmed proposal") if isinstance(item, dict) else "dropped in confirmed proposal"
            if column and column not in (spec.label, spec.binary_col):
                _drop(spec, column, shown(reason, 120), "confirmed")
    already = {d["column"] for d in spec.dropped}
    for column in spec.canon_names:
        prof = spec.profile.get(column, {})
        kind = prof.get("kind", "empty")
        if column in CONTEXT_COLUMNS or kind == "ip" or column in ("src_port", "dst_port"):
            if column not in spec.context:
                spec.context.append(column)
        if column in already:
            continue
        if column == spec.label:
            continue
        if column == spec.binary_col:
            _drop(spec, column, "second label column (it gives away the answer)")
            continue
        if proposal_features is not None:
            if column in proposal_features:
                spec.features.append(column)
                spec.feature_types[column] = "numeric" if kind in ("numeric", "id") else "categorical"
            else:
                _drop(spec, column, "not listed as a feature in the confirmed proposal", "confirmed")
            continue
        if column in METADATA_COLUMNS:
            _drop(spec, column, "dataset metadata, not a traffic feature (would leak information)")
        elif is_label_proxy_name(column):
            _drop(spec, column, "class code or difficulty score: a label proxy that gives away the answer")
        elif column in LABEL_NAME_ALIASES and spec.label is not None:
            _drop(spec, column, "another label-like column (could give away the answer)", "medium")
        elif column == "src_port":
            # The port number itself identifies one connection; its range
            # (well-known, registered, ephemeral) describes behavior instead.
            _drop(spec, column, "identifier (the raw port number is never a feature); its port range is derived "
                                "instead")
            _add_derived(spec, column, SOURCE_PORT_FEATURES)
        elif column in IDENTIFIER_COLUMNS:
            _drop(spec, column, "identifier (would let a model memorize one capture)")
        elif kind == "ip":
            _drop(spec, column, "IP address (identifier)")
        elif kind == "datetime":
            _drop(spec, column, "timestamp (identifier)")
        elif kind == "id":
            _drop(spec, column, "row identifier (unique per record)", "medium")
        elif kind == "empty":
            _drop(spec, column, "empty in the sample", "medium")
        elif kind == "text" or (kind == "categorical" and _name_in(column, PAYLOAD_NAME_HINTS)
                                and int(prof.get("distinct", 0)) > 50):
            # The raw string would let a model memorize exact values, but its
            # shape (length, symbols, injection patterns) describes behavior.
            families = list(TEXT_FEATURES)
            if _name_in(column, URL_NAME_HINTS):
                families += list(URL_FEATURES)
            if _name_in(column, USER_AGENT_NAME_HINTS):
                families += list(USER_AGENT_FEATURES)
            _drop(spec, column, "free text or payload: replaced by derived numeric features", "medium")
            _add_derived(spec, column, families)
        else:
            spec.features.append(column)
            spec.feature_types[column] = "numeric" if kind == "numeric" else "categorical"
            # Low-cardinality user agents stay a categorical feature, plus
            # family flags (tool, scanner, bot, browser) that generalize
            # across versions. Destination ports get service-port flags.
            if kind != "numeric" and _name_in(column, USER_AGENT_NAME_HINTS):
                _add_derived(spec, column, USER_AGENT_FEATURES)
            if column == "dst_port" and kind == "numeric":
                _add_derived(spec, column, PORT_FEATURES)

    if proposal is not None:
        for name in proposal.get("feature_columns", []):
            base, suffix = derived_parts(str(name))
            base = _canon(spec, base) if base else None
            if base and name not in spec.features:
                _add_derived(spec, base, [suffix])

    # 5. Status.
    if spec.label is None:
        spec.status, spec.reason = "unlabeled", "no label column found"
    elif spec.label_confidence not in ("high", "confirmed"):
        names = ", ".join(f"{c['column']} (score {c['score']})" for c in spec.candidates[:4])
        spec.status = "uncertain"
        spec.reason = f"label column uncertain; candidates: {names}"
    elif spec.label_is_binary and not spec.benign_values:
        spec.status = "uncertain"
        spec.reason = (f"label '{spec.label}' is 0/1 and {spec.benign_how}; "
                       "confirm with --benign-value 0 or --benign-value 1")
    elif not spec.features:
        spec.status, spec.reason = "skipped", "no usable feature columns"
    else:
        spec.status, spec.reason = "ok", ""

    # 6. Save or update the proposal for non-built-in layouts.
    if ppath is not None:
        confirmed_now = bool(override_label) or (overrides.benign_value is not None and spec.label_is_binary)
        if confirmed_now and spec.status == "ok":
            safe_write_text(ppath, json.dumps(to_jsonable(build_proposal(spec, True, "command line")), indent=2) + "\n")
            spec.proposal_status = "confirmed (saved from command line)"
        elif not ppath.exists():
            safe_write_text(ppath, json.dumps(to_jsonable(build_proposal(spec, False)), indent=2) + "\n")
            spec.proposal_status = "new (not confirmed)"
        elif not spec.proposal_status:
            spec.proposal_status = "exists (not confirmed)"


# =============================================================================
# SECTION 6. INGESTION: SNIFFING FILES AND READING THEM IN CHUNKS
# =============================================================================

def detect_family(features: Iterable[str]) -> str:
    names = set(features)
    for family, markers in FAMILY_MARKERS.items():
        if len(names & markers) >= 3:
            return family
    return ""


def _skip(spec: FileSpec, reason: str, status: str = "skipped") -> tuple[FileSpec, None]:
    spec.status, spec.reason = status, reason
    return spec, None


def _clean_sample(frame: pd.DataFrame, spec: FileSpec) -> pd.DataFrame:
    frame = frame.dropna(how="all")
    if spec.has_header and len(frame):
        frame = frame[~_repeated_header_mask(frame, spec)]
    return frame.reset_index(drop=True)


def sniff_source(source: Source, overrides: Overrides) -> tuple[FileSpec, Optional[pd.DataFrame]]:
    """Detect format, encoding, header and layout, then decide the columns."""
    spec = FileSpec(source=source, dataset=source.dataset)
    try:
        head = read_head(source, int(SETTINGS["sniff_bytes"]))
    except SecurityLimitError:
        raise
    except IDSError as exc:
        return _skip(spec, exc.message, "error")
    if not head.strip():
        return _skip(spec, "empty file")
    truncated = len(head) >= int(SETTINGS["sniff_bytes"])
    if head[:4] == b"PAR1":
        if source.compression != "none":
            return _skip(spec, "compressed Parquet is not supported")
        return _sniff_parquet(spec, overrides)
    encoding, note = detect_encoding(head)
    if not encoding.startswith("utf-16") and b"\x00" in head[:65536]:
        return _skip(spec, "binary file (not text data)")
    spec.encoding, spec.encoding_note = encoding, note
    lines = decode_head(head, encoding, truncated)
    first = next((ln.strip() for ln in lines if ln.strip() and not ln.strip().startswith("%")), "")
    if first.lower().startswith("@relation"):
        return _sniff_arff(spec, lines, overrides)
    return _sniff_delimited(spec, lines, overrides)


def _finish_sniff(spec: FileSpec, sample: pd.DataFrame, overrides: Overrides) -> tuple[FileSpec, Optional[pd.DataFrame]]:
    sample = _clean_sample(sample, spec)
    if sample.empty:
        return _skip(spec, "no data rows found")
    spec.fingerprint = fingerprint_columns(spec.norm_names, spec.has_header, spec.layout)
    spec.profile = profile_frame(sample.head(int(SETTINGS["profile_rows"])))
    decide_columns(spec, sample, overrides)
    if not spec.family:
        spec.family = detect_family(spec.features)
    return spec, sample


def _set_names(spec: FileSpec, raw: Sequence[str]) -> None:
    spec.raw_names = [str(r) for r in raw]
    spec.norm_names = unique_names([normalize_name(r) for r in raw])
    spec.canon_names = canonical_names(spec.norm_names)


def _sniff_delimited(spec: FileSpec, lines: list[str], overrides: Overrides) -> tuple[FileSpec, Optional[pd.DataFrame]]:
    spec.fmt = "delimited"
    nonblank = [i for i, line in enumerate(lines) if line.strip()]
    if len(nonblank) < 2:
        return _skip(spec, "fewer than two non-empty lines")
    delimiter, consistency = detect_delimiter(lines)
    if consistency < 0.6:
        return _skip(spec, "not a delimited table (no consistent delimiter)")
    spec.delimiter = delimiter
    rows = [_split_line(lines[i], delimiter) for i in nonblank[:2000]]
    width = Counter(len(r) for r in rows).most_common(1)[0][0]
    if width < 2:
        return _skip(spec, "only one column")
    if width > SECURITY_LIMITS["max_columns"]:
        return _skip(spec, f"more than {SECURITY_LIMITS['max_columns']} columns (security limit)")
    spec.has_header, spec.header_note = detect_header(rows)
    if spec.has_header:
        raw = [str(v).strip() for v in rows[0]]
        if len(raw) < width:
            raw += [f"col_{k + 1}" for k in range(len(raw), width)]
        spec.layout = "header"
        data_lines = lines[nonblank[0] + 1:]
    else:
        layout = match_builtin_layout(rows)
        spec.layout = layout or "generic"
        if layout:
            raw = list(BUILTIN_LAYOUTS[layout]["columns"])
            spec.family = BUILTIN_LAYOUTS[layout]["family"]
        else:
            raw = [f"col_{k + 1}" for k in range(width)]
        data_lines = lines[nonblank[0]:]
    _set_names(spec, raw)
    sep = r"\s+" if delimiter == "whitespace" else delimiter
    try:
        sample = pd.read_csv(io.StringIO("\n".join(data_lines)), sep=sep, header=None,
                             names=spec.canon_names, dtype=str, index_col=False,
                             skipinitialspace=True, on_bad_lines="skip", engine="c",
                             nrows=int(SETTINGS["profile_rows"]) * 2, quotechar='"')
    except (pd.errors.ParserError, ValueError) as exc:
        return _skip(spec, f"could not parse the first rows ({type(exc).__name__})", "error")
    return _finish_sniff(spec, sample, overrides)


def _sniff_arff(spec: FileSpec, lines: list[str], overrides: Overrides) -> tuple[FileSpec, Optional[pd.DataFrame]]:
    spec.fmt, spec.delimiter, spec.has_header, spec.layout = "arff", ",", True, "header"
    try:
        attributes, start = parse_arff_header(lines)
    except IDSError as exc:
        return _skip(spec, exc.message, "error")
    if not attributes:
        return _skip(spec, "ARFF file declares no attributes")
    spec.header_note = "ARFF @attribute declarations"
    spec.arff_data_line = start
    _set_names(spec, [name for name, _ in attributes])
    data_lines = [ln for ln in lines[start:] if ln.strip() and not ln.strip().startswith("%")]
    if data_lines and data_lines[0].lstrip().startswith("{"):
        return _skip(spec, "sparse ARFF is not supported")
    try:
        sample = pd.read_csv(io.StringIO("\n".join(data_lines)), sep=",", header=None,
                             names=spec.canon_names, dtype=str, index_col=False, quotechar="'",
                             skipinitialspace=True, na_values=["?"], on_bad_lines="skip",
                             nrows=int(SETTINGS["profile_rows"]) * 2)
    except (pd.errors.ParserError, ValueError) as exc:
        return _skip(spec, f"could not parse ARFF data ({type(exc).__name__})", "error")
    return _finish_sniff(spec, sample, overrides)


def version_at_least(version: Any, minimum: str) -> bool:
    """Compare the leading numbers of two version strings ("14.0.1" >= "14.0.1")."""
    def numbers_of(text: Any) -> tuple[int, ...]:
        parts = []
        for piece in str(text).split(".")[:3]:
            digits = re.match(r"\d+", piece)
            if not digits:
                break
            parts.append(int(digits.group()))
        return tuple(parts + [0] * (3 - len(parts)))
    return numbers_of(version) >= numbers_of(minimum)


def open_parquet(path: Path, display: str) -> Any:
    """Open an untrusted Parquet file after checks that need no decoding.

    pyarrow must be 14.0.1 or newer, because older versions can run code
    hidden in a Parquet file (CVE-2023-47248). The metadata footer, which
    pyarrow parses in full when it opens the file, has a size limit, and so
    does the uncompressed size the metadata declares: a few kilobytes of
    compressed pages can otherwise decode to many gigabytes. The declared
    size can lie, so iter_parquet_batches also counts what is decoded.
    """
    import pyarrow
    import pyarrow.parquet as pq

    limits = SECURITY_LIMITS
    if not version_at_least(pyarrow.__version__, MIN_SAFE_VERSIONS["pyarrow"]):
        raise SecurityLimitError(
            f"pyarrow {shown(pyarrow.__version__, 20)} can run code hidden in a Parquet file (CVE-2023-47248); "
            f"Parquet files are read only with pyarrow {MIN_SAFE_VERSIONS['pyarrow']} or newer.",
            "Upgrade it with: pip install --upgrade pyarrow")
    size = Path(path).stat().st_size
    tail = b""
    if size >= 12:
        with open(path, "rb") as handle:
            handle.seek(size - 8)
            tail = handle.read(8)
    footer = int.from_bytes(tail[:4], "little") if len(tail) == 8 else -1
    if tail[4:] != b"PAR1" or not 0 < footer <= size - 12:
        raise IDSError(f"{shown(display)} has no valid Parquet footer (truncated or not Parquet).")
    if footer > limits["max_parquet_footer_bytes"]:
        raise SecurityLimitError(f"{shown(display)} has {footer / 1024 ** 2:.0f} MB of Parquet metadata (limit "
                                 f"{limits['max_parquet_footer_bytes'] // 1024 ** 2} MB).")
    parquet = pq.ParquetFile(str(path))
    meta = parquet.metadata
    declared = sum(meta.row_group(i).total_byte_size for i in range(meta.num_row_groups))
    if declared > limits["max_uncompressed_bytes"]:
        raise SecurityLimitError(f"{shown(display)} declares {declared / 1024 ** 3:.1f} GB of uncompressed data "
                                 f"(limit {limits['max_uncompressed_bytes'] // 1024 ** 3} GB).")
    return parquet


def iter_parquet_batches(parquet: Any, display: str, batch_size: int,
                         columns: Optional[list[str]] = None) -> Iterator[Any]:
    """Record batches of a Parquet file, stopping once the decoded bytes pass the limit."""
    decoded = 0
    limit = SECURITY_LIMITS["max_uncompressed_bytes"]
    for batch in parquet.iter_batches(batch_size=batch_size, columns=columns):
        decoded += int(batch.nbytes)
        if decoded > limit:
            raise SecurityLimitError(f"{shown(display)} decodes to more than the {limit // 1024 ** 3} GB limit "
                                     "(possible decompression bomb).")
        yield batch


def _sniff_parquet(spec: FileSpec, overrides: Overrides) -> tuple[FileSpec, Optional[pd.DataFrame]]:
    spec.fmt, spec.encoding, spec.encoding_note = "parquet", "binary", "Parquet (binary)"
    spec.delimiter, spec.has_header, spec.layout = "n/a", True, "header"
    spec.header_note = "Parquet schema"
    try:
        import pyarrow.parquet as pq
    except ImportError:
        return _skip(spec, "pyarrow is not installed, so Parquet cannot be read")
    del pq  # imported only to report a missing pyarrow clearly; open_parquet reads the file
    try:
        parquet = open_parquet(spec.source.path, spec.source.display)
        names = list(parquet.schema_arrow.names)
        if len(names) > SECURITY_LIMITS["max_columns"]:
            return _skip(spec, f"more than {SECURITY_LIMITS['max_columns']} columns (security limit)")
        batch = next(iter_parquet_batches(parquet, spec.source.display, int(SETTINGS["profile_rows"])), None)
    except IDSError:
        raise  # security limits and clear messages are reported as they are
    except Exception as exc:  # pyarrow raises several types for corrupt files
        return _skip(spec, f"unreadable Parquet file ({type(exc).__name__})", "error")
    _set_names(spec, names)
    if batch is None:
        return _skip(spec, "no data rows found")
    sample = _plain_text_columns(batch.to_pandas())
    sample.columns = spec.canon_names
    return _finish_sniff(spec, sample, overrides)


def _plain_text_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Text columns from Parquet become plain object columns; numbers stay numbers.

    Converting every column to object (as an earlier version did) made each
    value pass through Python one at a time later, which was several times
    slower on the large CIC-IDS2017 Parquet files.
    """
    for column in frame.columns:
        series = frame[column]
        if not (pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series)):
            frame[column] = series.astype(object).where(series.notna(), np.nan)
    return frame


def sniff_all(sources: Sequence[Source], overrides: Overrides) -> tuple[list[FileSpec], dict[str, pd.DataFrame]]:
    """Sniff every source; one bad file never stops the others."""
    specs: list[FileSpec] = []
    samples: dict[str, pd.DataFrame] = {}
    for source in sources:
        try:
            spec, sample = sniff_source(source, overrides)
        except SecurityLimitError as exc:
            spec, sample = FileSpec(source=source, dataset=source.dataset, status="skipped",
                                    reason="security limit: " + exc.message), None
            LOG.warning("Skipped %s: %s", shown(source.display), exc.message)
        except IDSError as exc:
            spec, sample = FileSpec(source=source, dataset=source.dataset, status="error",
                                    reason=exc.message), None
            LOG.warning("Problem with %s: %s", shown(source.display), exc.message)
        specs.append(spec)
        if sample is not None:
            samples[source.display] = sample
    _refine_root_datasets(specs)
    return specs, samples


def _refine_root_datasets(specs: Sequence[FileSpec]) -> None:
    """Files dropped straight into the data folder: split them by built-in layout.

    Each Kaggle download should have its own subfolder. When files sit
    directly in the data folder, NSL-KDD and KDD Cup 1999 files would look
    like one dataset; the built-in layout tells them apart.
    """
    def family(spec: FileSpec) -> str:
        return "nsl_kdd" if spec.layout == "nsl_kdd" else ("kdd99" if spec.layout.startswith("kdd") else spec.layout)

    loose = [s for s in specs if s.source.root_level and s.layout in BUILTIN_LAYOUTS]
    # Only a real mix needs splitting; one dataset's own folder keeps its name.
    if len({family(s) for s in loose}) > 1:
        for spec in loose:
            spec.dataset = family(spec)


# ----------------------------------------------------------------------------
# Chunked reading of whole files.
# ----------------------------------------------------------------------------
class EncodingRetry(Exception):
    """Raised mid-file when the chosen encoding fails; the file is re-read."""

    def __init__(self, encoding: str) -> None:
        super().__init__(encoding)
        self.encoding = encoding


def _repeated_header_mask(frame: pd.DataFrame, spec: FileSpec) -> pd.Series:
    """Rows that repeat the header (CIC files sometimes contain them mid-file)."""
    headers = {canon: str(raw).strip() for canon, raw in zip(spec.canon_names, spec.raw_names)}
    text_cols = [c for c in frame.columns if c in headers and not pd.api.types.is_numeric_dtype(frame[c])]
    if not text_cols:
        return pd.Series(False, index=frame.index)
    hits = pd.Series(0, index=frame.index)
    for column in text_cols:
        values = frame[column].astype(object)
        hits = hits + values.map(lambda v, h=headers[column]: isinstance(v, str) and v.strip() == h).astype(int)
    needed = max(2, int(math.ceil(0.5 * len(text_cols))))
    return hits >= needed


def _count_bad_lines(caught: Sequence[warnings.WarningMessage]) -> int:
    total = 0
    for item in caught:
        text = str(item.message)
        if "Skipping line" in text:
            total += max(1, text.count("Skipping line"))
    return total


def iter_raw_chunks(spec: FileSpec, stats: dict[str, int]) -> Iterator[pd.DataFrame]:
    """Yield cleaned chunks with canonical column names.

    Blank rows and repeated header rows are removed here, malformed lines are
    skipped and counted, and memory stays bounded by the chunk size.
    """
    chunk_rows = int(SETTINGS["chunk_rows"])
    hard_limit = SECURITY_LIMITS["max_rows_per_file"]
    if spec.fmt == "parquet":
        parquet = open_parquet(spec.source.path, spec.source.display)
        for batch in iter_parquet_batches(parquet, spec.source.display, chunk_rows):
            frame = _plain_text_columns(batch.to_pandas())
            frame.columns = spec.canon_names
            before = len(frame)
            frame = frame.dropna(how="all")
            stats["blank_rows"] += before - len(frame)
            room = hard_limit - stats["rows"]
            if len(frame) > room:
                frame = frame.iloc[:room]
                stats["truncated"] = 1
            stats["rows"] += len(frame)
            if len(frame):
                yield frame
            if stats["truncated"]:
                LOG.warning("%s: stopped reading at the %s-row security limit.",
                            shown(spec.source.display), fmt_int(hard_limit))
                break
        return
    stream = open_source_binary(spec.source)
    text = _LimitedText(io.TextIOWrapper(stream, encoding=spec.encoding, errors="strict", newline=""),
                        spec.source.display)
    try:
        if spec.fmt == "arff":
            while True:
                line = text.readline()
                if not line:
                    return
                if line.strip().lower().startswith("@data"):
                    break
            kwargs: dict[str, Any] = {"sep": ",", "quotechar": "'", "na_values": ["?"], "comment": "%"}
        else:
            if spec.has_header:
                while True:
                    line = text.readline()
                    if not line or line.strip():
                        break
            sep = r"\s+" if spec.delimiter == "whitespace" else spec.delimiter
            kwargs = {"sep": sep, "quotechar": '"'}
        reader = pd.read_csv(text, header=None, names=spec.canon_names, index_col=False,
                             skipinitialspace=True, on_bad_lines="warn", engine="c",
                             chunksize=chunk_rows, low_memory=True, **kwargs)
        iterator = iter(reader)
        while True:
            text.new_chunk()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                try:
                    frame = next(iterator)
                except StopIteration:
                    break
            stats["bad_lines"] += _count_bad_lines(caught)
            before = len(frame)
            frame = frame.dropna(how="all")
            stats["blank_rows"] += before - len(frame)
            if spec.has_header and spec.fmt != "arff" and len(frame):
                mask = _repeated_header_mask(frame, spec)
                if mask.any():
                    stats["header_rows"] += int(mask.sum())
                    frame = frame[~mask]
            room = hard_limit - stats["rows"]
            if len(frame) > room:
                frame = frame.iloc[:room]
                stats["truncated"] = 1
            stats["rows"] += len(frame)
            if len(frame):
                yield frame
            if stats["truncated"]:
                LOG.warning("%s: stopped reading at the %s-row security limit.",
                            shown(spec.source.display), fmt_int(hard_limit))
                break
    except UnicodeDecodeError:
        following = next_encoding(spec.encoding)
        if following is None:
            raise IDSError(f"{shown(spec.source.display)} could not be decoded as text.")
        raise EncodingRetry(following)
    except pd.errors.ParserError as exc:
        raise IDSError(f"{shown(spec.source.display)} could not be parsed ({shown(str(exc).splitlines()[0], 100)}).")
    except (OSError, EOFError, zlib_error()) as exc:
        raise IDSError(f"{shown(spec.source.display)} could not be read ({type(exc).__name__}); "
                       "the file may be truncated or corrupt.")
    finally:
        with contextlib.suppress(Exception):
            text.close()


def map_unique(series: pd.Series, func: Callable[[Any], Any]) -> pd.Series:
    """Apply a function once per distinct value (fast for label columns)."""
    codes, uniques = pd.factorize(series, use_na_sentinel=True)
    mapped = np.array([func(u) for u in uniques] + [None], dtype=object)
    return pd.Series(mapped[codes], index=series.index, dtype=object)


def resolve_labels(frame: pd.DataFrame, spec: FileSpec) -> pd.Series:
    """Normalized label per row (None when the row has no label)."""
    labels = map_unique(frame[spec.label], normalize_label)
    benign = set(spec.benign_values)
    if spec.binary_col and spec.binary_col in frame.columns:
        missing = labels.isna()
        if missing.any():
            binary = map_unique(frame.loc[missing, spec.binary_col], normalize_label)
            filled = binary.map(lambda v: None if v is None else ("benign" if v in benign else BINARY_MALICIOUS))
            labels = labels.copy()
            labels.loc[missing] = filled
    if spec.label_is_binary:
        labels = labels.map(lambda v: None if v is None else ("benign" if v in benign else BINARY_MALICIOUS))
    elif benign:
        labels = labels.map(lambda v: "benign" if v in benign else v)
    return labels


def as_object_text(series: pd.Series) -> pd.Series:
    """Text values as plain Python strings in an object column, NaN kept as NaN.

    pandas 2 and pandas 3 store text differently (object versus the new str
    dtype), so categorical features are always converted to this one form
    before hashing and before scikit-learn sees them.
    """
    values = series.to_numpy(dtype=object)
    out = np.empty(len(values), dtype=object)
    for i, value in enumerate(values):
        if value is None or (isinstance(value, float) and math.isnan(value)) or value is pd.NA:
            out[i] = np.nan
        else:
            text = str(value).strip()
            out[i] = text if text else np.nan
    return pd.Series(out, index=series.index, dtype=object)


_F32_MAX = float(np.finfo(np.float32).max)


# Linear-time forms of the feature patterns that need them. Python's regular
# expressions backtrack, and three of the patterns above take time that grows
# with the square of the text length on hostile input: a URL of 100,000 "?"
# characters (query_params), a user agent repeating "mozilla/5" (ua_browser)
# or a payload repeating "select " (sql) could each stall a run for hours.
# Each form below finds exactly the same matches as its pattern above:
#   query_params  only the first "?" or "&" of each run between "=", "&" and
#                 "#" can start a match, so only that one is tried.
#   ua_browser    only the first "mozilla/<digit>" on a line can start a
#                 match, and a line holds at most one; the lookahead finds it
#                 once instead of rescanning the line from every later one.
#   sql           kept as it is; _sql_linear_text first disables the "select"
#                 starts that can never begin a select...from match.
# The self-test (_st_regex_safety) compares the counts with the original
# patterns on thousands of random strings and times the hostile inputs.
_LINEAR_FORMS: dict[str, str] = {
    "query_params": r"(?<=&)[^=&#]+=|(?:^|(?<=[=&#]))[^=&#?]*\?[^=&#]+=",
    "ua_browser": r"(?m)^(?=([^\n]*?mozilla/\d))\1.*(chrome|firefox|safari|edg)",
}
_TEXT_REGEX_CACHE: dict[str, re.Pattern] = {}
_SQL_SELECT_START = re.compile(r"select(?=\s)", re.IGNORECASE)
_SQL_FROM_AT = re.compile(r"(?=\sfrom)", re.IGNORECASE)
_SQL_UNION_SELECT = re.compile(r"union\s+select", re.IGNORECASE)


def _text_regex(name: str) -> re.Pattern:
    regex = _TEXT_REGEX_CACHE.get(name)
    if regex is None:
        pattern = (_LINEAR_FORMS.get(name) or TEXT_FEATURES.get(name) or URL_FEATURES.get(name)
                   or USER_AGENT_FEATURES[name])
        regex = _TEXT_REGEX_CACHE[name] = re.compile(pattern, re.IGNORECASE)
    return regex


def _sql_linear_text(text: str) -> str:
    """text with every "select" that cannot start a select...from match
    changed to "Xelect", so the sql pattern's count is unchanged but its
    time is linear.

    "select\\s.+\\sfrom" at position c needs a whitespace, then "from", at some
    j with c + 8 <= j <= the first line break at or after c + 7 ("." never
    crosses a line break). A start that fails is tried again by the engine at
    every later "select" on the same line, each time reading to the end of the
    line; those later starts fail too, so they are disabled before the count.
    A "select" right after "union" plus spaces is left alone, because the
    union...select alternative consumes it. Nothing else in the pattern can
    use an "s" there, and "X" is a letter like "s", so word boundaries and
    every other match stay the same.
    """
    starts = [m.start() for m in _SQL_SELECT_START.finditer(text)]
    if len(starts) < 2:
        return text
    froms = [m.start() for m in _SQL_FROM_AT.finditer(text)]
    breaks = [m.start() for m in re.finditer("\n", text)]
    protected = {m.end() - 6 for m in _SQL_UNION_SELECT.finditer(text)}
    dead = []
    for start in starts:
        if start in protected:
            continue
        k = bisect.bisect_left(breaks, start + 7)
        line_end = breaks[k] if k < len(breaks) else len(text)
        j = bisect.bisect_right(froms, line_end) - 1
        if j < 0 or froms[j] < start + 8:
            dead.append(start)
    if not dead:
        return text
    parts, previous = [], 0
    for start in dead:
        parts.append(text[previous:start])
        parts.append("X")
        previous = start + 1
    parts.append(text[previous:])
    return "".join(parts)


def count_matches(regex: re.Pattern, text: str) -> int:
    """Number of non-overlapping matches, as len(findall) counts them. A very
    long value is counted match by match instead, so no list as long as the
    text is ever built."""
    if len(text) <= 65_536:
        return len(regex.findall(text))
    return sum(1 for _ in regex.finditer(text))


def _text_feature(text: pd.Series, name: str) -> np.ndarray:
    """One derived numeric feature from a text column (see TEXT_FEATURES,
    URL_FEATURES and USER_AGENT_FEATURES): a length or a pattern count."""
    if name == "len":
        return text.str.len().to_numpy(dtype="float64")
    regex = _text_regex(name)
    values = text.to_numpy(dtype=object)
    if name == "sql":
        counts = [count_matches(regex, _sql_linear_text(v)) if isinstance(v, str) else np.nan for v in values]
    else:
        counts = [count_matches(regex, v) if isinstance(v, str) else np.nan for v in values]
    return np.asarray(counts, dtype="float64")


def _port_feature(values: pd.Series, name: str) -> np.ndarray:
    port = pd.to_numeric(values, errors="coerce").to_numpy(dtype="float64")
    if name == "range":
        # Ordinal range code (see SOURCE_PORT_RANGES); not a port number.
        code = np.full(len(port), np.nan)
        for index, (low, high) in enumerate(SOURCE_PORT_RANGES):
            code[(port >= low) & (port <= high)] = float(index)
        return code
    if name == "common_service":
        flag = np.isin(port, np.array(sorted(COMMON_SERVICE_PORTS), dtype="float64")).astype("float64")
    else:
        flag = (port < 1024).astype("float64")
    return np.where(np.isnan(port), np.nan, flag)


def coerce_features(frame: pd.DataFrame, features: Sequence[str], types: dict[str, str],
                    stats: Optional[dict[str, int]] = None) -> pd.DataFrame:
    """Numeric features become float32 with inf replaced by NaN; others become text.

    Names of the form "<column>__<feature>" are derived from a text column
    (for example url__sql counts SQL-injection patterns in the url column).
    """
    columns: dict[str, Any] = {}
    texts: dict[str, pd.Series] = {}
    for column in features:
        base, derived = derived_parts(column)
        if base and column not in frame.columns:
            raw = frame[base] if base in frame.columns else pd.Series(np.nan, index=frame.index)
            if derived in PORT_FEATURES or derived in SOURCE_PORT_FEATURES:
                values = _port_feature(raw, derived)
            else:
                if base not in texts:
                    texts[base] = raw.astype(object).where(raw.notna(), "").astype(str)
                values = _text_feature(texts[base], derived)
            columns[column] = np.where(np.isfinite(values), values, np.nan).astype(np.float32)
            continue
        if column in frame.columns:
            series = frame[column]
        else:
            series = pd.Series(np.nan, index=frame.index)
        if types.get(column) == "numeric":
            if not pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
                if pd.api.types.is_bool_dtype(series):
                    series = series.astype(float)
                else:
                    # Vectorized: strip spaces, then parse ("Infinity" -> inf).
                    text = series.astype(object).where(series.notna(), np.nan)
                    series = pd.to_numeric(text.astype("string").str.strip(), errors="coerce")
            values = series.to_numpy(dtype="float64", na_value=np.nan)
            infinite = np.isinf(values)
            if infinite.any():
                if stats is not None:
                    stats["inf_values"] += int(infinite.sum())
                values = values.copy()
                values[infinite] = np.nan
            values = np.clip(values, -_F32_MAX, _F32_MAX) + 0.0
            columns[column] = values.astype(np.float32)
        else:
            columns[column] = as_object_text(series)
    return pd.DataFrame(columns, index=frame.index)


_HASH_MIX = np.uint64(0x9E3779B97F4A7C15)


def feature_hash(frame: pd.DataFrame, features: Sequence[str]) -> np.ndarray:
    """One 64-bit hash per row over the feature columns (used for duplicates)."""
    if not len(frame):
        return np.zeros(0, dtype=np.uint64)
    return pd.util.hash_pandas_object(frame[list(features)], index=False).to_numpy(dtype=np.uint64)


def label_hash(labels: pd.Series) -> np.ndarray:
    return pd.util.hash_pandas_object(labels.astype(object), index=False).to_numpy(dtype=np.uint64)


def _new_stats() -> dict[str, int]:
    return {"rows": 0, "blank_rows": 0, "header_rows": 0, "bad_lines": 0, "no_label": 0,
            "duplicates": 0, "inf_values": 0, "truncated": 0}


@dataclass
class FileData:
    """What one file contributes: a stratified sample plus counts and hashes."""

    spec: FileSpec
    sample: Optional[pd.DataFrame]
    unique_fhash: np.ndarray
    stats: dict[str, int]
    label_counts: Counter
    label_examples: dict[str, str]
    distinct_rows: int = 0
    label_kind: str = ""           # category, binary, benign_only, none
    distinct_label_counts: Counter = field(default_factory=Counter)
    # Distinct feature hashes that carried a benign or an attack label (used
    # to trace false positives back to the training file).
    benign_fhash: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.uint64))
    attack_fhash: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.uint64))


def stratified_cap(frame: pd.DataFrame, total_cap: int, label: str = "__label__", floor: int = 200) -> pd.DataFrame:
    """Shrink a frame to about total_cap rows, keeping class proportions.

    Every class keeps at least min(count, floor) rows, so rare attack types
    survive the cut. Rows with the smallest random keys are kept, which makes
    the sample a uniform random sample within each class.
    """
    if total_cap <= 0 or len(frame) <= total_cap:
        return frame
    counts = frame[label].value_counts()
    scale = total_cap / max(1, len(frame))
    allowed = {cls: int(min(n, max(min(n, floor), round(n * scale)))) for cls, n in counts.items()}
    ordered = frame.sort_values("__key__", kind="stable")
    rank = ordered.groupby(label, sort=False).cumcount()
    keep = rank < ordered[label].map(allowed).astype(int)
    return ordered[keep.to_numpy()].sort_index()


def per_class_cap(frame: pd.DataFrame, cap: int, label: str = "__label__") -> pd.DataFrame:
    if cap <= 0 or frame.empty:
        return frame
    counts = frame[label].value_counts()
    if not (counts > cap).any():
        return frame
    ordered = frame.sort_values("__key__", kind="stable")
    return ordered.groupby(label, sort=False).head(cap).sort_index()


def _file_rng(display: str) -> np.random.Generator:
    seed = (RANDOM_SEED * 1_000_003 + int(hashlib.sha256(display.encode("utf-8")).hexdigest()[:8], 16)) % (2 ** 32)
    return np.random.default_rng(seed)


def collect_file(spec: FileSpec, features: Sequence[str], types: dict[str, str],
                 class_cap: int, file_cap: int, keep_sample: bool = True,
                 keep_duplicates: bool = False) -> FileData:
    """Stream one labeled file: count, hash and keep a stratified sample.

    Exact duplicate records (same features and label) are dropped as the file
    is read, so training samples are drawn from distinct records only, but
    each kept record remembers how often it occurred (column __count__):
    resolving conflicting labels and weighting benign records when the alert
    threshold is chosen both need those counts. Official test files are the
    exception (keep_duplicates): duplicates inside a test set cannot leak
    anything, and keeping them keeps results comparable with published
    numbers. Per-class caps use a bottom-k sample on random keys, which needs
    one pass and bounded memory even for the 4.9-million-row KDD Cup 1999 file.
    """
    for _attempt in range(len(ENCODING_FALLBACKS) + 1):
        stats = _new_stats()
        counts: Counter = Counter()
        distinct_counts: Counter = Counter()
        examples: dict[str, str] = {}
        seen_rows = np.zeros(0, dtype=np.uint64)
        occurrences = np.zeros(0, dtype=np.int64)  # aligned with seen_rows (sorted)
        fhash_parts: list[np.ndarray] = []
        benign_parts: list[np.ndarray] = []
        attack_parts: list[np.ndarray] = []
        kept: Optional[pd.DataFrame] = None
        rng = _file_rng(spec.source.display)
        try:
            for raw in iter_raw_chunks(spec, stats):
                labels = resolve_labels(raw, spec)
                has_label = labels.notna().to_numpy()
                stats["no_label"] += int((~has_label).sum())
                if not has_label.all():
                    raw, labels = raw[has_label], labels[has_label]
                if raw.empty:
                    continue
                for value, count in labels.value_counts().items():
                    counts[value] += int(count)
                    if value not in examples:
                        first = raw.loc[labels == value, spec.label].iloc[0]
                        examples[value] = shown(first, 60)
                feats = coerce_features(raw, features, types, stats)
                fh = feature_hash(feats, features)
                rh = np.bitwise_xor(fh, label_hash(labels) * _HASH_MIX)
                _, first_idx = np.unique(rh, return_index=True)
                fresh = np.zeros(len(rh), dtype=bool)
                fresh[first_idx] = True
                if len(seen_rows):
                    fresh &= ~np.isin(rh, seen_rows)
                stats["duplicates"] += int(len(rh) - fresh.sum())
                chunk_keys, chunk_counts = np.unique(rh, return_counts=True)
                merged, inverse = np.unique(np.concatenate([seen_rows, chunk_keys]), return_inverse=True)
                occurrences = np.bincount(inverse, weights=np.concatenate([occurrences, chunk_counts]),
                                          minlength=len(merged)).astype(np.int64)
                seen_rows = merged
                fhash_parts.append(np.unique(fh))
                benign_label = map_unique(labels, lambda v: classify_label(v)[0] == "benign").to_numpy(dtype=bool)
                benign_parts.append(np.unique(fh[benign_label]))
                attack_parts.append(np.unique(fh[~benign_label]))
                for value, count in labels[fresh].value_counts().items():
                    distinct_counts[value] += int(count)
                take = np.ones(len(rh), dtype=bool) if keep_duplicates else fresh
                if keep_sample and take.any():
                    part = feats[take].copy()
                    part["__label__"] = labels[take].to_numpy()
                    part["__fhash__"] = fh[take]
                    part["__rhash__"] = rh[take]
                    part["__key__"] = rng.random(int(take.sum()))
                    kept = part if kept is None else pd.concat([kept, part], ignore_index=True)
                    kept = per_class_cap(kept, class_cap)
                    kept = kept.reset_index(drop=True)
            break
        except EncodingRetry as retry:
            LOG.info("  %s: switching encoding from %s to %s and re-reading.",
                     shown(spec.source.display), spec.encoding, retry.encoding)
            spec.encoding_note = f"{retry.encoding.upper()} (fallback after a decode error mid-file)"
            spec.encoding = retry.encoding
    else:
        raise IDSError(f"{shown(spec.source.display)} could not be decoded with any fallback encoding.")
    unique_f = np.unique(np.concatenate(fhash_parts)) if fhash_parts else np.zeros(0, dtype=np.uint64)
    sample = None
    if keep_sample and kept is not None:
        sample = stratified_cap(kept, file_cap).reset_index(drop=True)
        if keep_duplicates:
            sample["__count__"] = 1  # every row of a test file stands for itself
        else:
            where = np.searchsorted(seen_rows, sample["__rhash__"].to_numpy(dtype=np.uint64))
            sample["__count__"] = occurrences[np.clip(where, 0, max(0, len(occurrences) - 1))].astype(np.int64)
        sample = sample.drop(columns="__rhash__")
    data = FileData(spec, sample, unique_f, stats, counts, examples, int(len(seen_rows)))
    data.label_kind = file_label_kind(counts)
    data.distinct_label_counts = distinct_counts
    if benign_parts:
        data.benign_fhash = np.unique(np.concatenate(benign_parts))
        data.attack_fhash = np.unique(np.concatenate(attack_parts))
    return data


def file_label_kind(counts: Counter) -> str:
    """category: names attack types; binary: only benign/attack; benign_only."""
    if not counts:
        return "none"
    kinds = {classify_label(label)[0] for label in counts}
    attacks = kinds - {"benign"}
    if not attacks:
        return "benign_only"
    if attacks == {BINARY_MALICIOUS}:
        return "binary"
    return "category"


# =============================================================================
# SECTION 7. COMBINING DATASETS AND SPLITTING WITHOUT LEAKAGE
# Files whose features map to the same canonical feature set form a schema
# group. Groups with different features are never padded and merged: a model
# would learn which dataset a row came from instead of what makes it malicious.
# =============================================================================

@dataclass
class Group:
    gid: str
    family: str
    specs: list[FileSpec]
    features: list[str]
    types: dict[str, str]
    not_shared: dict[str, list[str]] = field(default_factory=dict)
    official: dict[str, bool] = field(default_factory=dict)
    files: list[FileData] = field(default_factory=list)
    excluded: list[dict[str, str]] = field(default_factory=list)
    label_mode: str = ""
    notes: list[str] = field(default_factory=list)
    label_table: list[dict[str, Any]] = field(default_factory=list)
    rare: dict[str, Any] = field(default_factory=dict)
    leakage: dict[str, int] = field(default_factory=dict)
    duplicates_across_files: int = 0
    train: Optional[pd.DataFrame] = None
    val: Optional[pd.DataFrame] = None
    test: Optional[pd.DataFrame] = None
    # Training plus validation data after Random Forest's per-class cap: the
    # final models' training rows (see fit_final_models).
    final: Optional[pd.DataFrame] = None
    # Rows per dataset in each part right after the split (before the leakage
    # guard and the caps): train, validation, test.
    split_sizes: dict[str, dict[str, int]] = field(default_factory=dict)
    classes: list[str] = field(default_factory=list)
    skip_reason: str = ""
    capped: bool = False
    model_features: list[str] = field(default_factory=list)
    training_drops: list[dict[str, str]] = field(default_factory=list)
    majority_class: str = ""
    untrained_test_classes: dict[str, int] = field(default_factory=dict)
    family_selection: list[dict[str, Any]] = field(default_factory=list)
    # Per dataset: rows read, duplicates removed, conflicts resolved, records
    # removed by the leakage guard, missing values filled (the report's
    # data-cleaning table).
    cleaning: dict[str, Counter] = field(default_factory=dict)
    guard_removed: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.uint64))

    def clean(self, dataset: Any) -> Counter:
        return self.cleaning.setdefault(str(dataset), Counter())

    @property
    def datasets(self) -> list[str]:
        return sorted({fd.spec.dataset for fd in self.files} or {s.dataset for s in self.specs})


def _jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / max(1, len(a | b))


def form_groups(specs: Sequence[FileSpec]) -> list[Group]:
    """Cluster usable files by the similarity of their canonical feature sets."""
    usable = sorted((s for s in specs if s.status == "ok"),
                    key=lambda s: (-len(s.features), s.source.display))
    threshold = float(SETTINGS["group_similarity"])
    groups: list[Group] = []
    references: list[set[str]] = []
    for spec in usable:
        feats = set(spec.features)
        best, best_score = None, 0.0
        for index, reference in enumerate(references):
            score = _jaccard(feats, reference)
            if score >= threshold and score > best_score:
                best, best_score = index, score
        if best is None:
            groups.append(Group(gid="", family=spec.family, specs=[spec], features=list(spec.features),
                                types=dict(spec.feature_types)))
            references.append(feats)
        else:
            groups[best].specs.append(spec)
    used_ids: set[str] = set()
    for group in groups:
        shared = set(group.specs[0].features)
        for spec in group.specs[1:]:
            shared &= set(spec.features)
        group.features = [f for f in group.specs[0].features if f in shared]
        group.types = {}
        for feature in group.features:
            kinds = {spec.feature_types.get(feature, "categorical") for spec in group.specs}
            group.types[feature] = "numeric" if kinds == {"numeric"} else "categorical"
        for spec in group.specs:
            extra = [f for f in spec.features if f not in shared]
            if extra:
                group.not_shared[spec.source.display] = extra
        families = {spec.family for spec in group.specs if spec.family}
        family = families.pop() if len(families) == 1 else ""
        group.family = family
        base = family or "group_" + sanitize_id("_".join(sorted({s.dataset for s in group.specs}))[:40])
        gid, n = sanitize_id(base), 2
        while gid in used_ids:
            gid = f"{sanitize_id(base)}_{n}"
            n += 1
        used_ids.add(gid)
        group.gid = gid
        for spec in group.specs:
            spec.group = gid
    return groups


def assign_roles(group: Group) -> None:
    """Honor official splits: a dataset with test-named and other files keeps them.

    In a same-distribution evaluation (SETTINGS["same_distribution"]) official
    files are ignored and every dataset is split 80/20 at random, so test
    attacks are the same types seen in training.
    """
    if SETTINGS.get("same_distribution"):
        for spec in group.specs:
            spec.role = "pool"
            group.official[spec.dataset] = False
        return
    by_dataset: dict[str, list[FileSpec]] = {}
    for spec in group.specs:
        by_dataset.setdefault(spec.dataset, []).append(spec)
    for dataset, specs in by_dataset.items():
        def is_test(spec: FileSpec) -> bool:
            name = (spec.source.inner_name or spec.source.display).lower()
            return any(re.search(p, name) for p in TEST_FILE_PATTERNS)

        tests = [s for s in specs if is_test(s)]
        others = [s for s in specs if not is_test(s)]
        official = bool(tests) and bool(others)
        group.official[dataset] = official
        for spec in specs:
            spec.role = ("test" if spec in tests else "train") if official else "pool"


_KIND_RANK = {"category": 0, "binary": 1, "benign_only": 2, "none": 3}


def drop_duplicate_files(group: Group) -> None:
    """Use each record once: skip files that are copies or subsets of another.

    NSL-KDD ships .txt and .arff copies of each file plus 20Percent and -21
    subsets; KDD Cup 1999 ships a 10 percent subset. Within one dataset and
    role, a file whose distinct records are (almost) all inside another kept
    file is skipped. The copy with attack-type labels is preferred, then the
    larger file. This is content-based, so it needs no file-name rules.
    """
    containment = float(SETTINGS["duplicate_containment"])
    kept_all: list[FileData] = []
    buckets: dict[tuple[str, str], list[FileData]] = {}
    for fd in group.files:
        buckets.setdefault((fd.spec.dataset, fd.spec.role), []).append(fd)
    for (_dataset, _role), items in buckets.items():
        items.sort(key=lambda fd: (_KIND_RANK.get(fd.label_kind, 9), -len(fd.unique_fhash), fd.spec.source.display))
        kept: list[FileData] = []
        for fd in items:
            owner = None
            size = len(fd.unique_fhash)
            for other in kept:
                if size == 0:
                    break
                inside = np.intersect1d(fd.unique_fhash, other.unique_fhash, assume_unique=True).size
                if inside >= containment * size:
                    owner = other
                    share = 100.0 * inside / size
                    break
            if owner is None:
                kept.append(fd)
            else:
                if _KIND_RANK.get(owner.label_kind, 9) < _KIND_RANK.get(fd.label_kind, 9):
                    why = "attack-type labels"
                elif len(owner.unique_fhash) > size:
                    why = "more records"
                else:
                    why = "identical copy"
                group.excluded.append({
                    "file": fd.spec.source.display, "group": group.gid,
                    "reason": f"duplicate: {share:.1f}% of its records are also in "
                              f"{owner.spec.source.display} (kept that copy: {why})"})
        kept_all.extend(kept)
    # Leakage between roles: a test file that repeats a training file (or the
    # reverse) would put training records in the test set. Such a file is
    # excluded and named in the report instead of being used.
    final: list[FileData] = []
    for fd in kept_all:
        size = len(fd.unique_fhash)
        owner = None
        if size and fd.spec.role in ("test", "train"):
            other_role = "train" if fd.spec.role == "test" else "test"
            for other in kept_all:
                if other is fd or other.spec.dataset != fd.spec.dataset or other.spec.role != other_role:
                    continue
                if fd.spec.role == "train" and len(other.unique_fhash) < size:
                    continue  # only drop a training file that a larger test file contains
                inside = np.intersect1d(fd.unique_fhash, other.unique_fhash, assume_unique=True).size
                if inside >= containment * size:
                    owner, share = other, 100.0 * inside / size
                    break
        if owner is None:
            final.append(fd)
        else:
            what = "a test file" if fd.spec.role == "test" else "a training file"
            group.excluded.append({
                "file": fd.spec.source.display, "group": group.gid,
                "reason": f"leakage: {what} whose records ({share:.1f}%) repeat "
                          f"{owner.spec.source.display}; a test set must not contain training records"})
            LOG.warning("[%s] Excluded %s: it repeats %s (%.1f%% of its records).", group.gid,
                        shown(fd.spec.source.display), shown(owner.spec.source.display), share)
    group.files = final


def map_group_labels(group: Group) -> None:
    """Decide category versus binary training and record how labels mapped."""
    kinds = {fd.label_kind for fd in group.files}
    if "category" in kinds:
        group.label_mode = "category"
    elif "binary" in kinds:
        group.label_mode = "binary"
    else:
        group.label_mode = "none"
    kept: list[FileData] = []
    for fd in group.files:
        if fd.label_kind == "none":
            group.excluded.append({"file": fd.spec.source.display, "group": group.gid,
                                   "reason": "no labeled rows"})
        elif group.label_mode == "category" and fd.label_kind == "binary":
            group.excluded.append({"file": fd.spec.source.display, "group": group.gid,
                                   "reason": "only benign/attack labels; this group trains on attack categories"})
        else:
            kept.append(fd)
    group.files = kept
    table: dict[str, dict[str, Any]] = {}
    for fd in group.files:
        for label, count in fd.label_counts.items():
            category, how = classify_label(label)
            if group.label_mode == "binary":
                category = "benign" if category == "benign" else BINARY_MALICIOUS
            elif category == BINARY_MALICIOUS:
                category, how = "unknown_attack", "generic"
            row = table.setdefault(label, {"label": label, "example": fd.label_examples.get(label, label),
                                           "category": category, "how": how, "rows": 0, "files": set()})
            row["rows"] += int(count)
            row["files"].add(fd.spec.source.display)
    group.label_table = sorted(
        ({**row, "files": sorted(row["files"])} for row in table.values()),
        key=lambda r: (-r["rows"], r["label"]))


def _target_for(label: str, mode: str) -> str:
    category, _ = classify_label(label)
    if mode == "binary":
        return "benign" if category == "benign" else BINARY_MALICIOUS
    return "unknown_attack" if category == BINARY_MALICIOUS else category


def safe_split(frame: pd.DataFrame, second_share: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified split that cannot fail on tiny classes.

    Classes with fewer than 3 rows go entirely to the first part, and if
    stratification is still impossible the split falls back to random.
    """
    empty = frame.iloc[0:0]
    if len(frame) < 4 or second_share <= 0:
        return frame, empty
    counts = frame["__target__"].value_counts()
    tiny_mask = frame["__target__"].isin(counts[counts < 3].index).to_numpy()
    rest = frame[~tiny_mask]
    if len(rest) < 4:
        return frame, empty
    try:
        first, second = train_test_split(rest, test_size=second_share, random_state=seed,
                                         stratify=rest["__target__"])
    except ValueError:
        first, second = train_test_split(rest, test_size=second_share, random_state=seed)
    if tiny_mask.any():
        first = pd.concat([first, frame[tiny_mask]])
    return first, second


def merge_duplicates(frame: pd.DataFrame) -> tuple[pd.DataFrame, Counter]:
    """Drop exact duplicates (same dataset, features and label), adding up how
    often each record occurred. Returns the frame and rows removed per dataset."""
    keys = ["__dataset__", "__fhash__", "__raw__"]
    if frame.empty:
        return frame, Counter()
    if "__count__" in frame.columns:
        total = frame.groupby(keys, sort=False)["__count__"].transform("sum").to_numpy(dtype=np.int64)
        frame = frame.assign(**{"__count__": total})
    dup = frame.duplicated(subset=keys, keep="first").to_numpy()
    removed = Counter({str(k): int(v) for k, v in frame.loc[dup, "__dataset__"].value_counts().items()})
    return frame[~dup], removed


def resolve_conflicts(frame: pd.DataFrame, label_mode: str) -> tuple[pd.DataFrame, dict[str, Counter]]:
    """Give each feature vector one label: the one it carries most often.

    Removing duplicates keeps one row per (features, label) and forgets how
    often each label occurred, so a pattern seen 500 times as benign and twice
    as an attack would count as one of each, and Random Forest's class
    balancing would then tip it toward attack. Here identical feature vectors
    of one dataset take the label they carry most often, counted before
    duplicates were removed (column __count__). Ties are left as they are.
    Returns the frame (duplicates merged again) and, per dataset, the distinct
    records relabeled ("records"), the occurrences they stood for
    ("occurrences") and the feature vectors left tied ("ties").
    """
    stats: dict[str, Counter] = {}
    if frame.empty or "__count__" not in frame.columns:
        return frame, stats
    keys = ["__dataset__", "__fhash__"]
    labels_per_vector = frame.groupby(keys, sort=False)["__raw__"].transform("nunique").to_numpy()
    conflicted = labels_per_vector > 1
    if not conflicted.any():
        return frame, stats
    part = frame.loc[conflicted, keys + ["__raw__", "__count__"]]
    totals = part.groupby(keys + ["__raw__"], sort=False)["__count__"].sum().reset_index()
    totals = totals.sort_values(keys + ["__count__", "__raw__"], ascending=[True, True, False, True], kind="stable")
    rank = totals.groupby(keys, sort=False).cumcount().to_numpy()
    top = totals[rank == 0].set_index(keys)
    runner_up = totals[rank == 1].set_index(keys)["__count__"]
    tied = top["__count__"].reindex(runner_up.index).to_numpy() == runner_up.to_numpy()
    tied_keys = set(runner_up.index[tied])
    majority = top["__raw__"]
    if tied_keys:
        majority = majority[~majority.index.isin(list(tied_keys))]
    winner = part.join(majority.rename("__major__"), on=keys)["__major__"]
    change = winner.notna().to_numpy() & (winner.to_numpy(dtype=object) != part["__raw__"].to_numpy(dtype=object))
    frame = frame.copy()
    rows = frame.index[conflicted][change]
    for dataset, block in part[change].groupby("__dataset__", sort=False):
        stats.setdefault(str(dataset), Counter()).update({"records": len(block),
                                                           "occurrences": int(block["__count__"].sum())})
    for dataset, _ in tied_keys:
        stats.setdefault(str(dataset), Counter())["ties"] += 1
    if len(rows):
        new_raw = winner[change].to_numpy(dtype=object)
        frame.loc[rows, "__raw__"] = new_raw
        frame.loc[rows, "__target__"] = [_target_for(label, label_mode) for label in new_raw]
        frame, _ = merge_duplicates(frame)
    return frame, stats


def _leak_mask(frame: pd.DataFrame, test: pd.DataFrame, official: dict[str, bool]) -> np.ndarray:
    """Rows of frame whose features repeat a test record they must not see.

    A record that repeats a test record of another dataset in the group is
    leakage (KDD Cup 1999 and NSL-KDD share records). Overlap between a
    dataset's own official training and test files is part of that published
    benchmark and stays; for a dataset the tool splits itself, any repeat of
    its own test records is removed too.
    """
    hit = np.zeros(len(frame), dtype=bool)
    if frame.empty or test.empty:
        return hit
    test_sets = {str(d): np.unique(test.loc[test["__dataset__"] == d, "__fhash__"].to_numpy(dtype=np.uint64))
                 for d in pd.unique(test["__dataset__"])}
    names = frame["__dataset__"].astype(str).to_numpy()
    hashes = frame["__fhash__"].to_numpy(dtype=np.uint64)
    for dataset in pd.unique(names):
        others = [h for d, h in test_sets.items() if d != dataset or not official.get(dataset)]
        if not others:
            continue
        mask = names == dataset
        hit[mask] = np.isin(hashes[mask], np.unique(np.concatenate(others)))
    return hit


def assemble_group(group: Group) -> None:
    """Pool the files of a group, map labels, split, remove leakage and cap.

    Order matters for leakage. The split is made first; the model's features
    are then chosen on the training split only; and duplicate and leakage
    checks compare rows on exactly those features, so a column the models
    never see (such as a dropped class code) cannot hide a duplicate.
    """
    seed = RANDOM_SEED
    parts = []
    for fd in group.files:
        if fd.sample is None or fd.sample.empty:
            continue
        frame = fd.sample.copy()
        frame["__file__"] = fd.spec.source.display
        frame["__dataset__"] = fd.spec.dataset
        frame["__role__"] = fd.spec.role
        parts.append(frame)
    if not parts:
        group.skip_reason = "no labeled rows after ingestion"
        return
    pooled = pd.concat(parts, ignore_index=True)
    del parts
    # The per-file samples are now copied into the pooled frame; free them so
    # only one copy of the data stays in memory (this matters on Colab with
    # the large Random Forest caps).
    for fd in group.files:
        fd.sample = None
    pooled["__raw__"] = pooled["__label__"].astype(object)
    mapping = {label: _target_for(label, group.label_mode) for label in pd.unique(pooled["__raw__"])}
    pooled["__target__"] = pooled["__raw__"].map(mapping).astype(object)
    if "__count__" not in pooled.columns:
        pooled["__count__"] = 1
    pooled["__count__"] = pooled["__count__"].fillna(1).astype(np.int64)
    for fd in group.files:
        tally = group.clean(fd.spec.dataset)
        tally["rows"] += int(fd.stats.get("rows", 0))
        tally["infinite"] += int(fd.stats.get("inf_values", 0))
        if fd.spec.role != "test":  # official test files keep their duplicates
            tally["duplicates"] += int(fd.stats.get("duplicates", 0))
    # Exact duplicates across files of one dataset (within-file duplicates were
    # removed while reading). Official test files keep their duplicates.
    is_test = (pooled["__role__"] == "test").to_numpy()
    fit_side, removed = merge_duplicates(pooled[~is_test])
    group.duplicates_across_files = sum(removed.values())
    for dataset, n in removed.items():
        group.clean(dataset)["duplicates"] += n
    # Identical features with different labels take the label they carry most
    # often (counted before duplicates were removed). This covers official
    # training files and, before their split, datasets the tool splits itself;
    # official test files stay as published.
    fit_side, conflicts = resolve_conflicts(fit_side, group.label_mode)
    for dataset, tally in conflicts.items():
        group.clean(dataset).update(tally)
    pooled = pd.concat([fit_side, pooled[is_test]], ignore_index=True)

    # Rare classes, decided on non-test rows so stratified splitting cannot fail.
    minimum = int(SETTINGS["min_class_rows"])
    counts = pooled.loc[pooled["__role__"] != "test", "__target__"].value_counts()
    rare = [c for c, n in counts.items() if n < minimum and c != "benign"]
    action = str(SETTINGS["rare_class_action"])
    group.rare = {"classes": {c: int(counts[c]) for c in rare}, "action": "none"}
    rare_map: dict[str, Optional[str]] = {}
    if rare and group.label_mode == "category":
        merged_total = int(sum(counts[c] for c in rare) + counts.get("unknown_attack", 0))
        if action == "merge" and merged_total >= minimum:
            pooled.loc[pooled["__target__"].isin(rare), "__target__"] = "unknown_attack"
            rare_map = {c: "unknown_attack" for c in rare}
            group.rare["action"] = "merged into unknown_attack"
        else:
            drop = pooled["__target__"].isin(rare) & (pooled["__role__"] != "test")
            pooled = pooled[~drop.to_numpy()]
            rare_map = {c: None for c in rare}
            if action == "merge":
                group.rare["action"] = (f"excluded from training: merging was not possible because the merged "
                                        f"total ({merged_total} rows) is below the minimum of {minimum}")
            else:
                group.rare["action"] = "excluded from training"
        LOG.warning("[%s] Rare classes below %d training rows (%s) were %s.", group.gid, minimum,
                    ", ".join(f"{c}={n}" for c, n in group.rare["classes"].items()), group.rare["action"])
    elif rare:
        LOG.warning("[%s] Only %s malicious rows are available for training; results will be unreliable.",
                    group.gid, fmt_int(sum(counts[c] for c in rare)))

    # Split each dataset on its own, then pool the parts. A dataset with
    # official train/test files keeps them; any other dataset is split 80/20
    # into training and test records, stratified by class. Validation rows
    # then come out of the training records, the same share in both cases.
    share_test = float(SETTINGS["split_test"])
    share_val = float(SETTINGS["split_validation_share"])
    trains, vals, tests = [], [], []
    for dataset in sorted(pd.unique(pooled["__dataset__"])):
        rows = pooled[pooled["__dataset__"] == dataset]
        if group.official.get(dataset):
            fit_part = rows[rows["__role__"] == "train"]
            test_part = rows[rows["__role__"] == "test"]
        else:
            fit_part, test_part = safe_split(rows, share_test, seed)
        train_part, val_part = safe_split(fit_part, share_val, seed)
        group.split_sizes[str(dataset)] = {"train": int(len(train_part)), "validation": int(len(val_part)),
                                           "test": int(len(test_part))}
        trains.append(train_part)
        vals.append(val_part)
        tests.append(test_part)
    train = pd.concat(trains)
    val = pd.concat(vals)
    test = pd.concat(tests)
    del trains, vals, tests, pooled, fit_side
    if val.empty and len(train) >= 20:
        train, val = safe_split(train, share_val, seed)
        group.notes.append("Validation rows were carved from training data because none were left.")
    if train.empty or train["__target__"].nunique() < 2:
        group.skip_reason = (f"training data has fewer than two classes "
                             f"({', '.join(sorted(set(train['__target__']))) or 'none'}); "
                             "add files with both benign and attack traffic")
        return

    # Model features, chosen on training rows only. Derived feature families
    # (URL structure, user-agent family, service-port flags, payload patterns)
    # stay only if they improve cross-validated results on the training split.
    group.model_features, group.training_drops = fit_column_drops(train, group.features)
    group.model_features, group.family_selection = select_feature_families(train, group.model_features, group.types)
    for row in group.family_selection:
        if not row["kept"]:
            group.training_drops.append({
                "column": ", ".join(row["features"]), "confidence": "cross-validated",
                "reason": (f"{row['family']}: did not improve cross-validated ROC AUC on the training split "
                           f"({row['auc_with']:.3f} with versus {row['auc_without']:.3f} without)")})
    if not group.model_features:
        group.skip_reason = "no usable features after removing constant, duplicate and label-proxy columns"
        return
    train, val, test = train.copy(), val.copy(), test.copy()
    test["__fhash_full__"] = test["__fhash__"]  # all-feature hash, to trace false positives to training files
    for frame in (train, val, test):
        frame["__fhash__"] = feature_hash(frame, group.model_features)
    # Dropped columns can make records identical: merge those duplicates and
    # resolve any conflicting labels they reveal, in each split separately.
    before = len(train) + len(val)
    train, removed_train = merge_duplicates(train)
    val, removed_val = merge_duplicates(val)
    group.duplicates_across_files += before - len(train) - len(val)
    for dataset, n in (removed_train + removed_val).items():
        group.clean(dataset)["duplicates"] += n
    train, conflicts_train = resolve_conflicts(train, group.label_mode)
    val, conflicts_val = resolve_conflicts(val, group.label_mode)
    for tallies in (conflicts_train, conflicts_val):
        for dataset, tally in tallies.items():
            group.clean(dataset).update(tally)

    # Leakage guard on the model features (see _leak_mask): no training or
    # validation record may repeat another dataset's test records (KDD Cup
    # 1999 and NSL-KDD share records), and no validation record may repeat a
    # training record. Overlap with a dataset's own official test file stays.
    hit = _leak_mask(train, test, group.official)
    group.leakage["train_rows_matching_test"] = int(hit.sum())
    group.guard_removed = np.unique(train.loc[hit, "__fhash__"].to_numpy(dtype=np.uint64))
    for dataset, n in train.loc[hit, "__dataset__"].value_counts().items():
        group.clean(dataset)["leakage"] += int(n)
    train = train[~hit]
    hit = _leak_mask(val, test, group.official)
    group.leakage["val_rows_matching_test"] = int(hit.sum())
    for dataset, n in val.loc[hit, "__dataset__"].value_counts().items():
        group.clean(dataset)["leakage"] += int(n)
    val = val[~hit]
    hit = np.isin(val["__fhash__"].to_numpy(dtype=np.uint64), np.unique(train["__fhash__"].to_numpy(dtype=np.uint64)))
    group.leakage["val_rows_matching_train"] = int(hit.sum())
    val = val[~hit]
    # Report-only counts for each dataset with an official test file, shown
    # under the report's data-cleaning table. Both are kept as published:
    # records of the training data (training plus validation rows, the final
    # models' training data) whose model features match a record of the
    # dataset's own test file, and test records that repeat an earlier record
    # of that test file (same features as read, same label).
    own_total = 0
    for dataset in sorted(d for d, flag in group.official.items() if flag):
        own_test = test[test["__dataset__"] == dataset]
        if own_test.empty:
            continue
        test_hashes = np.unique(own_test["__fhash__"].to_numpy(dtype=np.uint64))
        fit_hashes = np.concatenate([frame.loc[frame["__dataset__"] == dataset, "__fhash__"].to_numpy(dtype=np.uint64)
                                     for frame in (train, val)])
        tally = group.clean(dataset)
        tally["training_rows"] = int(len(fit_hashes))
        tally["training_rows_in_own_test"] = int(np.isin(fit_hashes, test_hashes).sum())
        tally["test_rows"] = int(len(own_test))
        tally["test_repeats"] = int(own_test.duplicated(subset=["__fhash_full__", "__raw__"]).sum())
        own_total += tally["training_rows_in_own_test"]
    group.leakage["train_rows_matching_own_test"] = own_total  # training plus validation rows
    if group.leakage["train_rows_matching_test"]:
        LOG.info("  [%s] Dropped %s training rows that repeat test records they must not see (leakage guard).",
                 group.gid, fmt_int(group.leakage["train_rows_matching_test"]))
    if group.leakage["train_rows_matching_own_test"]:
        LOG.info("  [%s] Kept %s training rows that also appear in their own dataset's official test file (part of "
                 "that published benchmark).", group.gid, fmt_int(group.leakage["train_rows_matching_own_test"]))

    # Caps keep training time bounded and reduce class imbalance. "capped"
    # records whether any cap removed records, which matters when the report
    # explains which rule ended training.
    before_cap = len(train)
    rf_cap = int(SETTINGS["rf_max_rows_per_class"])
    # This is Random Forest's training set during selection; the SVM and the
    # neural network later take their own, smaller per-class samples from it.
    train = per_class_cap(train, rf_cap, label="__target__")
    # The final models' rows: training plus validation data under the same
    # per-class cap. Capping the capped training rows together with the
    # validation rows keeps exactly the rows that capping all of them would:
    # the cap keeps each class's rows with the smallest random keys, and none
    # of those is a training row that the first cap dropped.
    final = per_class_cap(pd.concat([train, val]), rf_cap, label="__target__")
    group.capped = len(train) < before_cap or len(final) < before_cap + len(val)
    val = stratified_cap(val, int(SETTINGS["max_val_rows"]), label="__target__")
    group.train = train.reset_index(drop=True)
    group.val = val.reset_index(drop=True)
    group.test = test.reset_index(drop=True)
    group.final = final.reset_index(drop=True)
    del final
    for frame in (group.train, group.val, group.test):
        if len(frame) and group.model_features:
            missing = frame[group.model_features].isna().sum(axis=1).to_numpy()
            for dataset, n in pd.Series(missing).groupby(frame["__dataset__"].astype(str).to_numpy()).sum().items():
                group.clean(dataset)["missing"] += int(n)
    present = set(group.train["__target__"])
    order = list(CATEGORIES) + [BINARY_MALICIOUS]
    group.classes = [c for c in order if c in present] + sorted(present - set(order))
    test_counts = group.test["__target__"].value_counts()
    group.untrained_test_classes = {c: int(n) for c, n in test_counts.items() if c not in present}

    # The majority class of the uncapped training data (distinct records),
    # used by the baseline. Caps make the training sample more balanced than
    # the data really is, so the sample's own majority would be misleading.
    majority: Counter = Counter()
    for fd in group.files:
        if fd.spec.role == "test":
            continue
        for label, count in fd.distinct_label_counts.items():
            target = _target_for(label, group.label_mode)
            target = rare_map.get(target, target) if target in rare_map else target
            if target is not None:
                majority[target] += count
    candidates = [c for c, _ in majority.most_common() if c in present]
    group.majority_class = candidates[0] if candidates else ""
    if len(group.classes) < 2:
        group.skip_reason = (f"after removing leaked and duplicate records, the training data has only one class "
                             f"({', '.join(group.classes) or 'none'})")
    elif group.test.empty:
        group.skip_reason = "no test rows (the group is too small to split)"
    elif group.val.empty:
        group.skip_reason = "no validation rows (the group is too small to split)"


def split_table(group: Group) -> pd.DataFrame:
    """Rows per class in each split, for the report: Random Forest's training
    rows during selection, the validation sample, the final models' training
    rows (training plus validation data) and the test records."""
    rows = []
    final = final_training_rows(group)
    labels = sorted(set(group.train["__target__"]) | set(group.val["__target__"]) | set(group.test["__target__"])
                    | set(final["__target__"]),
                    key=lambda c: (list(CATEGORIES) + [BINARY_MALICIOUS]).index(c)
                    if c in CATEGORIES or c == BINARY_MALICIOUS else 99)
    for label in labels:
        rows.append({"class": label,
                     "train": int((group.train["__target__"] == label).sum()),
                     "validation": int((group.val["__target__"] == label).sum()),
                     "final_training": int((final["__target__"] == label).sum()),
                     "test": int((group.test["__target__"] == label).sum())})
    return pd.DataFrame(rows)


def final_training_rows(group: Group) -> pd.DataFrame:
    """The final models' training rows: training plus validation data after
    the per-class caps (the training split when a group has no such frame)."""
    return group.final if group.final is not None else group.train


# =============================================================================
# SECTION 8. PREPROCESSING AND MODELS
# Every transformation lives inside a scikit-learn Pipeline, so it is fit on
# training rows only and applied unchanged to validation, test and new data.
# =============================================================================

def fit_column_drops(train: pd.DataFrame, features: Sequence[str]) -> tuple[list[str], list[dict[str, str]]]:
    """Columns to drop, decided on training data only (so nothing leaks).

    Constant columns carry no information. Exact duplicate columns (CIC-IDS2017
    repeats "Fwd Header Length") only add noise. A column that maps one-to-one
    onto the label is a disguised copy of the answer and would make results
    look perfect for the wrong reason.
    """
    kept: list[str] = []
    dropped: list[dict[str, str]] = []
    fingerprints: dict[str, str] = {}
    target = train["__target__"].astype(object)
    n_target = target.nunique()
    for column in features:
        series = train[column]
        if series.nunique(dropna=True) <= 1:
            dropped.append({"column": column, "reason": "constant in the training data", "confidence": "high"})
            continue
        digest = hashlib.sha256(pd.util.hash_pandas_object(series, index=False).to_numpy().tobytes()).hexdigest()
        if digest in fingerprints and series.equals(train[fingerprints[digest]]):
            dropped.append({"column": column, "reason": f"identical to {fingerprints[digest]}", "confidence": "high"})
            continue
        fingerprints.setdefault(digest, column)
        distinct = series.nunique(dropna=False)
        if 2 <= distinct <= 50 and distinct == n_target and n_target >= 2:
            pair = pd.DataFrame({"c": series.astype(object).where(series.notna(), "<na>"), "t": target})
            col_pure = pair.groupby("c")["t"].agg(lambda s: s.value_counts(normalize=True).iloc[0]).min()
            tgt_pure = pair.groupby("t")["c"].agg(lambda s: s.value_counts(normalize=True).iloc[0]).min()
            if col_pure >= 0.999 and tgt_pure >= 0.999:
                dropped.append({"column": column, "reason": "mirrors the label one-to-one (would leak the answer)",
                                "confidence": "high"})
                continue
        kept.append(column)
    threshold = float(SETTINGS["label_proxy_threshold"])
    if threshold <= 1.0 and kept:
        for column, score in single_feature_scores(train, kept).items():
            if score >= threshold:
                kept.remove(column)
                dropped.append({"column": column, "confidence": "high",
                                "reason": f"predicts the label almost on its own (macro-F1 {score:.3f} from this "
                                          "column alone): treated as a label proxy"})
    return kept, dropped


def select_feature_families(train: pd.DataFrame, features: Sequence[str],
                            types: dict[str, str]) -> tuple[list[str], list[dict[str, Any]]]:
    """Keep a derived feature family only if it improves cross-validated results.

    Each family (for example the URL-structure features of a url column) is
    added on its own to the ordinary features, and a Random Forest is scored
    by 3-fold cross-validated ROC AUC (benign versus malicious) on a sample of
    the training split. Families that do not raise the AUC by at least
    family_min_gain are dropped. Only training rows are used.
    """
    from sklearn.model_selection import StratifiedKFold, cross_val_predict

    families: dict[str, list[str]] = {}
    for name in features:
        family = feature_family(name)
        if family:
            families.setdefault(family, []).append(name)
    if not families:
        return list(features), []
    sample = stratified_cap(train, int(SETTINGS["family_cv_rows"]), label="__target__")
    if "benign" not in set(sample["__target__"]):
        return list(features), []
    y = (sample["__target__"] != "benign").to_numpy(dtype=int)
    if y.sum() < 10 or (len(y) - y.sum()) < 10:
        return list(features), []
    base = [f for f in features if not feature_family(f)]

    def cv_auc(columns: list[str]) -> float:
        if not columns:
            return 0.5
        numeric = [c for c in columns if types.get(c) == "numeric"]
        categorical = [c for c in columns if types.get(c) != "numeric"]
        model = Pipeline([("prep", build_preprocessor(numeric, categorical, False)),
                          ("clf", RandomForestClassifier(n_estimators=100, class_weight="balanced_subsample",
                                                         min_samples_leaf=2, n_jobs=int(SETTINGS["n_jobs"]),
                                                         random_state=RANDOM_SEED))])
        folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_SEED)
        with quiet_warnings():
            scores = cross_val_predict(model, sample[columns], y, cv=folds, method="predict_proba")[:, 1]
        return float(roc_auc_score(y, scores))

    without = cv_auc(base)
    kept = set(base)
    rows: list[dict[str, Any]] = []
    for family, columns in families.items():
        with_family = cv_auc(base + columns)
        keep = with_family - without >= float(SETTINGS["family_min_gain"])
        rows.append({"family": family, "features": columns, "auc_without": without, "auc_with": with_family,
                     "gain": with_family - without, "kept": keep, "rows": int(len(sample))})
        if keep:
            kept.update(columns)
    return [f for f in features if f in kept], rows


def single_feature_scores(train: pd.DataFrame, features: Sequence[str], max_rows: int = 20_000) -> dict[str, float]:
    """How well each column predicts the label by itself.

    A small decision tree is trained on one column at a time (half of a
    stratified training sample) and scored on the other half. Real traffic
    features rarely come close to perfect on their own; a class code, a
    difficulty score or another restatement of the label does.
    """
    from sklearn.tree import DecisionTreeClassifier

    sample = stratified_cap(train, max_rows, label="__target__")
    y = sample["__target__"].astype(str).to_numpy()
    if len(set(y)) < 2 or len(sample) < 40:
        return {}
    index = np.arange(len(sample))
    try:
        fit_idx, test_idx = train_test_split(index, test_size=0.5, random_state=RANDOM_SEED, stratify=y)
    except ValueError:
        fit_idx, test_idx = train_test_split(index, test_size=0.5, random_state=RANDOM_SEED)
    labels = sorted(set(y[test_idx]))
    scores: dict[str, float] = {}
    for column in features:
        series = sample[column]
        if pd.api.types.is_numeric_dtype(series):
            x = series.to_numpy(dtype="float64")
            x = np.where(np.isfinite(x), x, -1e30)
        else:
            x = pd.factorize(series.astype(object).where(series.notna(), "<na>"))[0].astype("float64")
        tree = DecisionTreeClassifier(min_samples_leaf=20, class_weight="balanced", random_state=RANDOM_SEED)
        tree.fit(x[fit_idx].reshape(-1, 1), y[fit_idx])
        scores[column] = float(f1_score(y[test_idx], tree.predict(x[test_idx].reshape(-1, 1)),
                                        labels=labels, average="macro", zero_division=0))
    return scores


def build_preprocessor(numeric: Sequence[str], categorical: Sequence[str], scale: bool) -> ColumnTransformer:
    """Imputation, encoding and (for SVM and MLP) scaling.

    Infinite values become NaN first, then missing values are imputed with the
    training median. Random Forest needs no scaling because tree splits ignore
    the scale of a feature. The SVM and neural network do: network traffic
    counts are extremely skewed (bytes range from 0 to billions), so a signed
    log transform (arcsinh, which also handles negative values) comes before
    standard scaling. One-hot encoding groups rare categories into one column
    and maps categories never seen in training to that same column.
    """
    numeric_steps: list[tuple[str, Any]] = [
        ("finite", FunctionTransformer(np.nan_to_num, kw_args={"nan": np.nan, "posinf": np.nan, "neginf": np.nan},
                                       feature_names_out="one-to-one")),
        ("impute", SimpleImputer(strategy="median")),
    ]
    if scale:
        numeric_steps += [("signed_log", FunctionTransformer(np.arcsinh, feature_names_out="one-to-one")),
                          ("scale", StandardScaler())]
    transformers: list[tuple[str, Any, list[str]]] = []
    if numeric:
        transformers.append(("num", Pipeline(numeric_steps), list(numeric)))
    if categorical:
        transformers.append(("cat", Pipeline([
            ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
            ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                     min_frequency=int(SETTINGS["onehot_min_frequency"]),
                                     max_categories=int(SETTINGS["onehot_max_categories"]),
                                     sparse_output=False, dtype=np.float32)),
        ]), list(categorical)))
    return ColumnTransformer(transformers, remainder="drop")


def score_metric(y_true: Any, y_pred: Any, metric: str) -> float:
    if metric == "accuracy":
        return float(accuracy_score(y_true, y_pred))
    if metric == "weighted_f1":
        return float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    return float(f1_score(y_true, y_pred, average="macro", zero_division=0))


def _class_fraction(frame: pd.DataFrame, fraction: float) -> pd.DataFrame:
    """A stratified, nested subset: the same rows are kept as fractions grow."""
    if fraction >= 0.999:
        return frame
    ordered = frame.sort_values("__key__", kind="stable")
    rank = ordered.groupby("__target__", sort=False).cumcount()
    sizes = ordered["__target__"].map(ordered["__target__"].value_counts())
    keep = rank < np.maximum(1, np.ceil(sizes * fraction)).astype(int)
    return ordered[keep.to_numpy()]


def _fraction_rows(frame: pd.DataFrame, fraction: float) -> int:
    """How many rows _class_fraction(frame, fraction) keeps, without sorting."""
    if fraction >= 0.999:
        return len(frame)
    sizes = frame["__target__"].value_counts().to_numpy()
    return int(np.maximum(1, np.ceil(sizes * fraction)).astype(int).sum())


@dataclass
class ModelResult:
    name: str
    status: str = "ok"
    reason: str = ""
    model: Any = None
    params: dict[str, Any] = field(default_factory=dict)
    train_seconds: float = 0.0
    train_rows: int = 0
    val_score: Optional[float] = None
    tuning: list[dict[str, Any]] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)
    test: dict[str, Any] = field(default_factory=dict)
    curves: dict[str, Any] = field(default_factory=dict)


@dataclass
class GroupResult:
    group: Group
    features: list[str] = field(default_factory=list)
    numeric: list[str] = field(default_factory=list)
    categorical: list[str] = field(default_factory=list)
    training_drops: list[dict[str, str]] = field(default_factory=list)
    models: dict[str, ModelResult] = field(default_factory=dict)
    selected: str = ""
    rf_won: Optional[bool] = None
    rf_margin: Optional[float] = None
    runner_up: str = ""
    learning_curve: list[dict[str, Any]] = field(default_factory=list)
    chosen_fraction: float = 1.0
    stop_rule: str = ""
    stop_detail: str = ""
    mlp_history: list[dict[str, Any]] = field(default_factory=list)
    mlp_stop: str = ""
    importances: dict[str, Any] = field(default_factory=dict)
    cross_dataset: list[dict[str, Any]] = field(default_factory=list)
    novel: dict[str, Any] = field(default_factory=dict)
    rules_used: list[str] = field(default_factory=list)
    budget_events: list[str] = field(default_factory=list)
    charts: dict[str, str] = field(default_factory=dict)
    split_counts: Optional[pd.DataFrame] = None
    train_raw_labels: list[str] = field(default_factory=list)
    plateau_fraction: Optional[float] = None
    warnings: list[str] = field(default_factory=list)
    threshold: dict[str, Any] = field(default_factory=dict)
    training_rows: dict[str, str] = field(default_factory=dict)
    fp_sources: dict[str, dict[str, Any]] = field(default_factory=dict)  # see false_positive_sources
    final_training: dict[str, Any] = field(default_factory=dict)  # see fit_final_models


def _rf(params: dict[str, Any], n_estimators: int, n_rows: int = 0) -> RandomForestClassifier:
    cap = int(MODEL_SETTINGS["random_forest"].get("max_rows_per_tree", 0) or 0)
    max_samples = (cap / n_rows) if cap and n_rows > cap else None
    return RandomForestClassifier(n_estimators=n_estimators, class_weight="balanced_subsample",
                                  n_jobs=int(SETTINGS["n_jobs"]), random_state=RANDOM_SEED,
                                  max_samples=max_samples, **params)


def _svm(params: dict[str, Any], calibrated: bool) -> Any:
    base = LinearSVC(C=float(params.get("C", 1.0)), class_weight="balanced", dual=False,
                     max_iter=int(MODEL_SETTINGS["svm"]["max_iter"]), random_state=RANDOM_SEED)
    if not calibrated:
        return base
    return CalibratedClassifierCV(base, method="sigmoid", cv=int(MODEL_SETTINGS["svm"]["calibration_folds"]))


def _mlp(params: dict[str, Any], n_rows: int) -> MLPClassifier:
    return MLPClassifier(hidden_layer_sizes=tuple(params.get("hidden_layer_sizes", (128,))),
                         alpha=float(params.get("alpha", 1e-4)),
                         learning_rate_init=float(params.get("learning_rate_init", 1e-3)),
                         batch_size=int(min(MODEL_SETTINGS["mlp"]["batch_size"], max(1, n_rows))),
                         solver="adam", shuffle=True, random_state=RANDOM_SEED)


def holdout_search(name: str, space: dict[str, list[Any]], build: Callable[[dict[str, Any]], Any],
                   X_fit: pd.DataFrame, y_fit: pd.Series, X_val: pd.DataFrame, y_val: pd.Series,
                   deadline: Deadline, metric: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """A short randomized search scored on the validation set.

    Candidates are compared on a subsample of the training data and scored on
    the separate validation set (never the test set). The search stops early
    when its share of the time budget is used up.
    """
    grid_size = 1
    for values in space.values():
        grid_size *= max(1, len(values))
    n_iter = max(1, min(int(SETTINGS["tuning_iterations"]), grid_size))
    candidates = list(ParameterSampler(space, n_iter=n_iter, random_state=RANDOM_SEED))
    results: list[dict[str, Any]] = []
    for params in candidates:
        if results and deadline.passed():
            LOG.info("    %s tuning stopped early (time share used).", MODEL_TITLES.get(name, name))
            break
        started = time.perf_counter()
        try:
            with quiet_warnings():
                model = build(params)
                model.fit(X_fit, y_fit)
                score = score_metric(y_val, model.predict(X_val), metric)
        except Exception as exc:  # one bad candidate must not end the search
            LOG.debug("tuning candidate failed: %s", exc)
            continue
        results.append({"params": params, "val_score": score, "seconds": time.perf_counter() - started})
    if not results:
        return dict(candidates[0]), []
    best = max(results, key=lambda r: (r["val_score"], -r["seconds"]))
    return dict(best["params"]), results


def train_mlp_early_stopping(prep: ColumnTransformer, params: dict[str, Any], X_fit: pd.DataFrame, y_fit: pd.Series,
                             X_val: pd.DataFrame, y_val: pd.Series, classes: Sequence[str], max_epochs: int,
                             patience: int, deadline: Deadline, metric: str) -> tuple[Pipeline, list[dict[str, Any]], str, int]:
    """Train the network one epoch at a time and keep the best epoch.

    After every pass over the training data the network is scored on the
    validation set. Training stops when the score has not improved for
    `patience` epochs (early stopping), when the epoch limit is reached, or
    when the time budget runs out. The weights from the best epoch are kept.
    """
    Xt = prep.fit_transform(X_fit)
    Xv = prep.transform(X_val)
    yt = np.asarray(y_fit, dtype=object)
    yv = np.asarray(y_val, dtype=object)
    network = _mlp(params, len(Xt))
    best_score, best_epoch, best_net = -1.0, 0, None
    history: list[dict[str, Any]] = []
    waited = 0
    stop = f"reached the {max_epochs}-epoch limit"
    for epoch in range(1, max_epochs + 1):
        with quiet_warnings():
            network.partial_fit(Xt, yt, classes=np.asarray(list(classes), dtype=object))
        score = score_metric(yv, network.predict(Xv), metric)
        history.append({"epoch": epoch, "val_score": score, "loss": float(getattr(network, "loss_", float("nan")))})
        if score > best_score + 1e-4:
            best_score, best_epoch, best_net, waited = score, epoch, copy.deepcopy(network), 0
        else:
            waited += 1
        if waited >= patience:
            stop = f"early stopping: no validation gain for {patience} epochs (best epoch {best_epoch})"
            break
        if deadline.passed():
            stop = f"time budget reached after epoch {epoch} (best epoch {best_epoch})"
            break
    final = Pipeline([("prep", prep), ("clf", best_net if best_net is not None else network)])
    return final, history, stop, best_epoch


# ----------------------------------------------------------------------------
# Rule-based detector (signature stand-in). Rules are data, not code: no eval.
# ----------------------------------------------------------------------------
def applicable_rules(available: Iterable[str]) -> list[dict[str, Any]]:
    names = set(available)
    return [rule for rule in DETECTION_RULES
            if all(cond[0] in names for cond in rule["conditions"]) and rule["category"] in KNOWLEDGE_BASE]


def apply_rules(frame: pd.DataFrame, rules: Sequence[dict[str, Any]], mode: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (predicted class, matched rule name) per row; no match means benign."""
    n = len(frame)
    predicted = np.array(["benign"] * n, dtype=object)
    matched = np.array([""] * n, dtype=object)
    undecided = np.ones(n, dtype=bool)
    for rule in rules:
        hit = np.ones(n, dtype=bool)
        for column, op, value in rule["conditions"]:
            series = frame[column]
            if isinstance(value, str):
                values = series.astype(object).map(lambda v: str(v).lower() if isinstance(v, str) else "")
                target = value.lower()
                test = (values == target) if op == "==" else (values != target)
                hit &= test.to_numpy(dtype=bool)
            else:
                numbers = pd.to_numeric(series, errors="coerce").to_numpy(dtype="float64")
                with np.errstate(invalid="ignore"):
                    if op == ">=":
                        hit &= numbers >= value
                    elif op == "<=":
                        hit &= numbers <= value
                    elif op == ">":
                        hit &= numbers > value
                    elif op == "<":
                        hit &= numbers < value
                    elif op == "==":
                        hit &= numbers == value
                    elif op == "!=":
                        hit &= numbers != value
                    else:
                        hit &= False
        newly = hit & undecided
        label = BINARY_MALICIOUS if mode == "binary" else rule["category"]
        predicted[newly] = label
        matched[newly] = rule["name"]
        undecided &= ~hit
    return predicted, matched


# ----------------------------------------------------------------------------
# Random Forest alert threshold (flag by total attack probability).
# ----------------------------------------------------------------------------
def attack_probability(proba: np.ndarray, classes: Sequence[str]) -> np.ndarray:
    """1 - P(benign): the chance that a record is some kind of attack."""
    names = [str(c) for c in classes]
    if "benign" in names:
        return 1.0 - proba[:, names.index("benign")]
    return np.ones(len(proba))


def flagged_predictions(proba: np.ndarray, classes: Sequence[str],
                        threshold: Optional[float]) -> tuple[np.ndarray, np.ndarray]:
    """Flag a record when its total attack probability reaches the threshold.

    The most likely class alone would label a record benign even when it is,
    say, 60% likely to be some attack spread over several categories. Flagged
    records keep their most likely attack category. Returns (predicted class,
    attack probability).
    """
    names = np.asarray([str(c) for c in classes], dtype=object)
    attack_p = attack_probability(proba, names)
    if threshold is None or "benign" not in set(names) or len(names) < 2:
        return names[np.argmax(proba, axis=1)], attack_p
    attack_cols = np.where(names != "benign")[0]
    best_attack = names[attack_cols[np.argmax(proba[:, attack_cols], axis=1)]]
    return np.where(attack_p >= threshold, best_attack, "benign").astype(object), attack_p


def type_weights(types: Sequence[Any]) -> np.ndarray:
    """Weights that give every attack type the same total weight.

    Counting records lets a few very large types (smurf, neptune) decide the
    detection rate. New attacks arrive as new types, not in proportion to how
    common the old ones were, so each held-out type counts equally: the
    records of one type share one unit of weight among them.
    """
    labels = np.asarray([str(t) for t in types], dtype=object)
    if not len(labels):
        return np.zeros(0)
    _, inverse, counts = np.unique(labels, return_inverse=True, return_counts=True)
    return 1.0 / counts[inverse].astype(float)


def _rates(attack_scores: np.ndarray, benign_scores: np.ndarray, threshold: float,
           weights: Optional[np.ndarray] = None, benign_weights: Optional[np.ndarray] = None) -> dict[str, float]:
    """Detection rate, false-positive rate and accuracy at one threshold.

    With weights, the detection rate is a weighted share of the attack
    records (type_weights turns it into the average over attack types). With
    benign_weights (how often each benign record occurred in the training
    file), the false-positive rate counts each benign record that many times,
    the way an official test file kept whole counts its repeated records.
    Accuracy counts attack records once each and benign records with the same
    benign weights.
    """
    attack = np.asarray(attack_scores, dtype=float)
    benign = np.asarray(benign_scores, dtype=float)
    bw = np.ones(len(benign)) if benign_weights is None else np.asarray(benign_weights, dtype=float)
    hits = attack >= threshold
    if not len(attack):
        detected = float("nan")
    elif weights is None:
        detected = float(np.mean(hits))
    else:
        detected = float(np.average(hits, weights=np.asarray(weights, dtype=float)))
    flagged = benign >= threshold
    false_pos = float(np.sum(bw * flagged) / np.sum(bw)) if len(benign) and np.sum(bw) > 0 else float("nan")
    total = len(attack) + float(np.sum(bw))
    correct = int(np.sum(hits)) + float(np.sum(bw * ~flagged))
    return {"threshold": float(threshold), "detection_rate": detected, "false_positive_rate": false_pos,
            "accuracy": correct / total if total else float("nan")}


def choose_threshold(attack_scores: np.ndarray, benign_scores: np.ndarray, target: float, cap: float,
                     weights: Optional[np.ndarray] = None,
                     benign_weights: Optional[np.ndarray] = None) -> dict[str, Any]:
    """The alert threshold rule.

    Start at 0.5. If the false-positive rate there is already above the cap,
    raise the threshold (in steps of 0.01) until it meets the cap, and record
    how much detection that costs. Otherwise lower it only as far as needed to
    reach the detection target, never so far that the false-positive rate
    passes the cap. With weights and benign_weights, rates are measured with
    them (see _rates).
    """
    attack_scores = np.asarray(attack_scores, dtype=float)
    benign_scores = np.asarray(benign_scores, dtype=float)

    def rates(t: float) -> dict[str, float]:
        return _rates(attack_scores, benign_scores, t, weights, benign_weights)

    at_half = rates(0.5)
    if len(attack_scores) == 0 or len(benign_scores) == 0:
        return {"threshold": 0.5, "reason": "the selection data lacks attack or benign records, so 0.5 was kept",
                "at_threshold": at_half, "target_reached": False}
    if at_half["false_positive_rate"] > cap:
        chosen, met = 0.99, False
        for step in range(51, 100):
            if rates(step / 100)["false_positive_rate"] <= cap:
                chosen, met = step / 100, True
                break
        at = rates(chosen)
        cost = at_half["detection_rate"] - at["detection_rate"]
        if met:
            reason = (f"raised from 0.5 to {chosen:.2f}, the lowest threshold that brings the false-positive rate "
                      f"within the {cap:.0%} cap (it was {at_half['false_positive_rate']:.2%} at 0.5); this costs "
                      f"{100 * cost:.1f} points of detection on the selection data ({at_half['detection_rate']:.1%} "
                      f"to {at['detection_rate']:.1%})")
        else:
            reason = (f"raised from 0.5 to {chosen:.2f}, the highest threshold the search tries; the false-positive "
                      f"rate is still above the {cap:.0%} cap there ({at['false_positive_rate']:.2%}, against "
                      f"{at_half['false_positive_rate']:.2%} at 0.5), and detection fell from "
                      f"{at_half['detection_rate']:.1%} to {at['detection_rate']:.1%}")
        return {"threshold": chosen, "at_threshold": at, "target_reached": at["detection_rate"] >= target,
                "reason": reason, "raised": {"from": at_half, "detection_cost": cost, "cap_met": met}}
    if at_half["detection_rate"] >= target:
        return {"threshold": 0.5, "reason": f"0.5 already reaches the {target:.0%} detection target",
                "at_threshold": at_half, "target_reached": True}
    best, cap_reached = 0.5, False
    for step in range(49, 0, -1):
        threshold = step / 100
        current = rates(threshold)
        if current["false_positive_rate"] > cap:
            cap_reached = True
            break
        best = threshold
        if current["detection_rate"] >= target:
            return {"threshold": threshold, "at_threshold": current, "target_reached": True,
                    "reason": f"lowered from 0.5 to {threshold:.2f}, the highest threshold that reaches the "
                              f"{target:.0%} detection target"}
    current = rates(best)
    if best == 0.5:
        reason = (f"kept at 0.5: one step lower would pass the {cap:.0%} false-positive cap; the {target:.0%} "
                  f"detection target was not reachable (detection {current['detection_rate']:.1%})")
    elif cap_reached:
        reason = (f"lowered from 0.5 to {best:.2f}, the lowest threshold that keeps the false-positive rate within "
                  f"the {cap:.0%} cap; the {target:.0%} detection target was not reachable "
                  f"(detection {current['detection_rate']:.1%})")
    else:
        # The cap never bound: the search ran out of steps (0.01 is its lowest).
        reason = (f"lowered from 0.5 to {best:.2f}, the lowest threshold the search tries; the {target:.0%} "
                  f"detection target was not reachable even there (detection {current['detection_rate']:.1%}, "
                  f"false-positive rate {current['false_positive_rate']:.2%})")
    return {"threshold": best, "at_threshold": current, "target_reached": False, "reason": reason}


def fpr_needed_for(attack_scores: np.ndarray, benign_scores: np.ndarray, target: float,
                   weights: Optional[np.ndarray] = None,
                   benign_weights: Optional[np.ndarray] = None) -> Optional[float]:
    """False-positive rate needed to detect the target share of attacks (evidence for the report)."""
    if not len(attack_scores) or not len(benign_scores):
        return None
    attack = np.asarray(attack_scores, dtype=float)
    benign = np.asarray(benign_scores, dtype=float)
    if weights is None:
        cut = float(np.quantile(attack, max(0.0, 1.0 - target)))
    else:
        # Highest score cut that still reaches the target weighted detection.
        order = np.argsort(-attack, kind="stable")
        ordered_weights = np.asarray(weights, dtype=float)[order]
        reached = np.cumsum(ordered_weights) / max(float(ordered_weights.sum()), 1e-12)
        k = min(int(np.searchsorted(reached, target - 1e-12)), len(attack) - 1)
        cut = float(attack[order][k])
    bw = np.ones(len(benign)) if benign_weights is None else np.asarray(benign_weights, dtype=float)
    return float(np.sum(bw * (benign >= cut)) / max(float(np.sum(bw)), 1e-12))


HELD_OUT_SOURCE = ("{name} held-out attack types: {folds}-fold cross-validation on the training data, grouped by "
                   "attack type, so each attack record was scored by a model that never saw its type; each of "
                   "the {types} attack types weighted equally")


def held_out_type_scores(group: Group, result: "GroupResult", rf: "ModelResult", rows: pd.DataFrame,
                         budget: Budget) -> tuple[Optional[pd.DataFrame], int]:
    """Out-of-fold attack probabilities from cross-validation grouped by attack type.

    For datasets with an official test file, ordinary validation data holds
    only attack types seen in training and looks nearly perfect at any
    threshold. Here each fold holds out whole attack types, from every dataset
    in the group at once (plus a share of benign records), so every attack
    record is scored by a model that never saw its type, much like the
    never-seen attacks in an official test file. Training rows only.

    Returns (frame with score, dataset, type and is_attack per record, number
    of folds), or (None, 0) when there is too little time or too few types.
    """
    if "benign" not in set(rows["__target__"]):
        return None, 0
    frame = per_class_cap(rows, int(SETTINGS["threshold_max_rows_per_class"]), label="__target__")
    is_attack = (frame["__target__"] != "benign").to_numpy()
    type_of = frame["__raw__"].astype(str).map(attack_type_key)
    types = type_of[is_attack].value_counts()
    folds = min(int(SETTINGS["threshold_folds"]), len(types))
    if folds < 2 or budget.remaining() <= 60:
        return None, 0
    load, fold_of = np.zeros(folds), {}
    for name, count in types.items():
        k = int(np.argmin(load))
        fold_of[name] = k
        load[k] += count
    rng = np.random.default_rng(RANDOM_SEED)
    fold = np.where(is_attack, type_of.map(fold_of).fillna(0).to_numpy(),
                    rng.integers(0, folds, len(frame))).astype(int)
    scores = np.zeros(len(frame))
    for k in range(folds):
        fit = frame[fold != k]
        model = Pipeline([("prep", build_preprocessor(result.numeric, result.categorical, False)),
                          ("clf", _rf(rf.params, int(SETTINGS["threshold_trees"]), len(fit)))])
        with quiet_warnings():
            model.fit(fit[result.features], fit["__target__"].astype(object))
            held = frame[fold == k]
            scores[fold == k] = attack_probability(model.predict_proba(held[result.features]), model.classes_)
    counts = frame["__count__"].to_numpy(dtype=float) if "__count__" in frame.columns else np.ones(len(frame))
    held_out = pd.DataFrame({"score": scores, "dataset": frame["__dataset__"].astype(str).to_numpy(),
                             "type": type_of.to_numpy(), "is_attack": is_attack, "count": counts})
    return held_out, folds


BENIGN_WEIGHTING = "each benign record counted as often as it occurred in the training file"


def _threshold_decision(attack: np.ndarray, benign: np.ndarray, weights: Optional[np.ndarray], target: float,
                        cap: float, source: str, types: Optional[int] = None,
                        benign_weights: Optional[np.ndarray] = None) -> dict[str, Any]:
    """Apply the threshold rule to one set of selection scores and describe the result."""
    attack = np.asarray(attack, dtype=float)
    benign = np.asarray(benign, dtype=float)
    decision = choose_threshold(attack, benign, target, cap, weights, benign_weights)
    table = [_rates(attack, benign, t, weights, benign_weights)
             for t in sorted(set(SETTINGS["report_thresholds"]) | {decision["threshold"]}, reverse=True)]
    auc = None
    if len(attack) and len(benign):
        aw = np.ones(len(attack)) if weights is None else np.asarray(weights, dtype=float)
        bw = np.ones(len(benign)) if benign_weights is None else np.asarray(benign_weights, dtype=float)
        sample_weight = None if weights is None and benign_weights is None else np.r_[aw, bw]
        auc = float(roc_auc_score(np.r_[np.ones(len(attack)), np.zeros(len(benign))], np.r_[attack, benign],
                                  sample_weight=sample_weight))
    out = {"threshold": decision["threshold"], "reason": decision["reason"], "source": source,
           "target_reached": decision["target_reached"], "selection": decision["at_threshold"], "table": table,
           "weighting": "each attack type weighted equally" if weights is not None else "each record weighted equally",
           "benign_weighting": BENIGN_WEIGHTING if benign_weights is not None else "",
           "selection_attack_rows": int(len(attack)), "selection_benign_rows": int(len(benign)),
           "selection_benign_occurrences": int(np.sum(benign_weights)) if benign_weights is not None else int(len(benign)),
           "selection_attack_types": types, "selection_roc_auc": auc,
           "fpr_needed_for_target": fpr_needed_for(attack, benign, target, weights, benign_weights)}
    if decision.get("raised"):
        out["raised"] = decision["raised"]
    return out


DEFAULT_THRESHOLD_ROLE = "the threshold predict and evaluate use when a file's dataset is unknown (no --dataset)"


def thresholds_from_scores(held: Optional[pd.DataFrame], folds: int, validation: pd.DataFrame,
                           datasets: Sequence[str], official: dict[str, bool], target: float,
                           cap: float) -> dict[str, Any]:
    """Per-dataset alert thresholds plus the group default, from selection scores.

    held: out-of-fold scores on held-out attack types (columns score,
    dataset, type, is_attack), or None. validation: the final model's scores
    on the validation rows (columns score, dataset, is_attack).

    Each dataset gets its own threshold from its own records. A dataset with
    an official test file uses its held-out attack types, each type weighted
    equally, and counts each benign record as often as it occurred in the
    training file: the official test file is kept whole, so its
    false-positive rate counts repeated benign records every time, and the
    selection rate now measures the same thing. Any other dataset, whose
    test records are distinct records like its validation rows, uses its
    validation rows, each record weighted equally. The group default applies
    the same rule to all of the group's held-out attack types (or to all of
    its validation rows when no dataset has an official test file); predict
    and evaluate use it when a file's dataset is unknown.
    """
    per: dict[str, dict[str, Any]] = {}
    if held is not None and "count" not in held.columns:
        held = held.assign(count=1.0)
    for dataset in datasets:
        if official.get(dataset) and held is not None:
            rows = held[held["dataset"] == dataset]
            attacks, benign = rows[rows["is_attack"]], rows[~rows["is_attack"]]
            if len(attacks) and len(benign):
                types = int(attacks["type"].nunique())
                per[dataset] = _threshold_decision(
                    attacks["score"].to_numpy(), benign["score"].to_numpy(), type_weights(attacks["type"]),
                    target, cap, HELD_OUT_SOURCE.format(name=f"{dataset}'s", folds=folds, types=types), types,
                    benign_weights=benign["count"].to_numpy(dtype=float))
                continue
        rows = validation[validation["dataset"] == dataset]
        if len(rows):
            per[dataset] = _threshold_decision(
                rows.loc[rows["is_attack"], "score"].to_numpy(), rows.loc[~rows["is_attack"], "score"].to_numpy(),
                None, target, cap, f"{dataset}'s validation data (same attack types as the test set)")
    if len(datasets) == 1 and datasets[0] in per:
        default = dict(per[datasets[0]])  # one dataset: its threshold is also the default
    elif held is not None and any(official.get(d) for d in datasets):
        attacks = held[held["is_attack"]]
        benign = held[~held["is_attack"]]
        types = int(attacks["type"].nunique())
        counted = benign["dataset"].map(lambda d: bool(official.get(d))).to_numpy(dtype=bool)
        default = _threshold_decision(attacks["score"].to_numpy(), benign["score"].to_numpy(),
                                      type_weights(attacks["type"]), target, cap,
                                      HELD_OUT_SOURCE.format(name="all of the group's", folds=folds, types=types),
                                      types, benign_weights=np.where(counted, benign["count"].to_numpy(dtype=float), 1.0))
    else:
        default = _threshold_decision(validation.loc[validation["is_attack"], "score"].to_numpy(),
                                      validation.loc[~validation["is_attack"], "score"].to_numpy(), None, target,
                                      cap, "the group's validation data (same attack types as the test set)")
    return {**default, "role": DEFAULT_THRESHOLD_ROLE, "target": target, "fpr_cap": cap, "datasets": per}


def choose_alert_thresholds(group: Group, result: "GroupResult", rf: "ModelResult", rows: pd.DataFrame,
                            budget: Budget) -> dict[str, Any]:
    """Random Forest's alert thresholds: one per dataset, plus the group default.

    Training and validation data only: rows are Random Forest's training
    rows and the validation rows come from group.val. The test records are
    never used. See thresholds_from_scores for the rule.
    """
    target, cap = float(SETTINGS["detection_target"]), float(SETTINGS["fpr_cap"])
    datasets = sorted(set(rows["__dataset__"].astype(str)))
    held, folds = None, 0
    if any(group.official.get(d) for d in datasets):
        held, folds = held_out_type_scores(group, result, rf, rows, budget)
        if held is None:
            result.budget_events.append(f"[{group.gid}] Thresholds chosen on validation data: too little time "
                                        "or too few attack types for grouped cross-validation.")
    val = group.val
    scores = np.zeros(len(val))
    if rf.model is not None and len(val):
        with quiet_warnings():
            scores = attack_probability(rf.model.predict_proba(val[result.features]), rf.model.classes_)
    validation = pd.DataFrame({"score": scores, "dataset": val["__dataset__"].astype(str).to_numpy(),
                               "is_attack": (val["__target__"] != "benign").to_numpy()})
    return thresholds_from_scores(held, folds, validation, datasets, group.official, target, cap)


def row_thresholds(frame: pd.DataFrame, default: Optional[float],
                   per_dataset: Optional[dict[str, float]] = None) -> Any:
    """Each record's alert threshold: its own dataset's when known, else the default."""
    if default is None or not per_dataset or "__dataset__" not in frame.columns:
        return default
    return frame["__dataset__"].astype(str).map(per_dataset).fillna(default).to_numpy(dtype=float)


def cv_evidence(train: pd.DataFrame, features: Sequence[str], types: dict[str, str],
                params: dict[str, Any]) -> dict[str, Any]:
    """Cross-validated Random Forest scores on the training split (3 folds).

    Used as evidence when the detection target is out of reach: the ROC AUC,
    and the false-positive rate the target detection rate would require.
    Training rows only.
    """
    from sklearn.model_selection import StratifiedKFold, cross_val_predict

    sample = stratified_cap(train, int(SETTINGS["family_cv_rows"]), label="__target__")
    y = (sample["__target__"] != "benign").to_numpy(dtype=int)
    if y.sum() < 6 or (len(y) - y.sum()) < 6:
        return {}
    numeric = [c for c in features if types.get(c) == "numeric"]
    categorical = [c for c in features if types.get(c) != "numeric"]
    model = Pipeline([("prep", build_preprocessor(numeric, categorical, False)),
                      ("clf", _rf(params, int(MODEL_SETTINGS["random_forest"]["n_estimators"]), len(sample)))])
    with quiet_warnings():
        scores = cross_val_predict(model, sample[list(features)], y, method="predict_proba",
                                   cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_SEED))[:, 1]
    target = float(SETTINGS["detection_target"])
    return {"roc_auc": float(roc_auc_score(y, scores)), "rows": int(len(y)), "attack_rows": int(y.sum()),
            "fpr_needed": fpr_needed_for(scores[y == 1], scores[y == 0], target),
            "detection_at_cap": float(np.mean(scores[y == 1] >= np.quantile(scores[y == 0], 1 - float(SETTINGS["fpr_cap"]))))}


def _deadline_for(group_deadline: Deadline, share: float, minimum: float = 5.0) -> Deadline:
    return Deadline(max(minimum, group_deadline.remaining() * share))


def training_cost(group: Group) -> float:
    """Rough relative cost of training a group: rows times features."""
    rows = 0 if group.train is None else len(group.train)
    return float(max(1, rows) * max(1, len(group.features)))


def train_group(group: Group, budget: Budget, share: float) -> GroupResult:
    """Train, tune and select models for one schema group within its time share.

    The share is this group's fraction of the remaining budget, weighted by
    its training cost, so a small group does not hold time a large one needs.
    """
    result = GroupResult(group=group)
    metric = str(SETTINGS["selection_metric"])
    group_deadline = Deadline(max(60.0, budget.remaining() * min(1.0, max(0.0, share))))
    started = time.monotonic()
    train, val = group.train, group.val
    features, result.training_drops = list(group.model_features), list(group.training_drops)
    if not features:
        raise IDSError(f"Group {group.gid} has no usable features after removing constant columns.")
    result.features = features
    result.numeric = [f for f in features if group.types.get(f) == "numeric"]
    result.categorical = [f for f in features if group.types.get(f) != "numeric"]
    result.split_counts = split_table(group)
    result.train_raw_labels = sorted(set(train["__raw__"]))
    classes = list(group.classes)
    X_val, y_val = val[features], val["__target__"].astype(object)
    LOG.info("  [%s] %s training / %s validation / %s test rows, %d features, %d classes (%s).",
             group.gid, fmt_int(len(train)), fmt_int(len(val)), fmt_int(len(group.test)), len(features),
             len(classes), ", ".join(classes))

    tune_frame = stratified_cap(train, int(SETTINGS["tuning_max_rows"]), label="__target__")
    X_tune, y_tune = tune_frame[features], tune_frame["__target__"].astype(object)

    # ---- Random Forest: tune, then the learning-curve check decides how much data to use.
    rf = ModelResult("random_forest")
    rf_settings = MODEL_SETTINGS["random_forest"]
    tune_deadline = _deadline_for(group_deadline, 0.10)
    rf.params, rf.tuning = holdout_search(
        "random_forest", rf_settings["search"],
        lambda p: Pipeline([("prep", build_preprocessor(result.numeric, result.categorical, False)),
                            ("clf", _rf(p, int(rf_settings["tuning_estimators"]), len(X_tune)))]),
        X_tune, y_tune, X_val, y_val, tune_deadline, metric)
    LOG.info("    Random Forest tuning: best %s = %s with %s", metric,
             fmt_num(max((r["val_score"] for r in rf.tuning), default=float("nan"))), rf.params)
    curve_deadline = _deadline_for(group_deadline, 0.45)
    fractions = sorted(float(f) for f in SETTINGS["learning_curve_fractions"])
    min_gain = float(SETTINGS["learning_curve_min_gain"])
    fitted: dict[float, tuple[Any, float, float, int]] = {}
    previous, last_seconds, last_rows = None, 0.0, 0
    stop_rule, stop_detail = "", ""
    def fit_rf(fraction: float) -> tuple[Any, float, float, int]:
        subset = _class_fraction(train, fraction)
        t0 = time.perf_counter()
        model = Pipeline([("prep", build_preprocessor(result.numeric, result.categorical, False)),
                          ("clf", _rf(rf.params, int(rf_settings["n_estimators"]), len(subset)))])
        with quiet_warnings(result.warnings, "Random Forest"):
            model.fit(subset[features], subset["__target__"].astype(object))
        seconds = time.perf_counter() - t0
        score = score_metric(y_val, model.predict(X_val), metric)
        fitted[fraction] = (model, score, seconds, len(subset))
        result.learning_curve.append({"fraction": fraction, "rows": len(subset), "val_score": score,
                                      "seconds": seconds})
        LOG.info("    Learning curve: %3.0f%% of training data (%s rows) -> validation %s %s (%.1fs)",
                 100 * fraction, fmt_int(len(subset)), metric, fmt_num(score), seconds)
        return fitted[fraction]

    # Random Forest trains on all of its capped rows. The learning curve is a
    # report-only check of how much the data helps; the only rule that can
    # make Random Forest train on less is the time budget: when the projected
    # fit on all rows, plus the final model's fit on training plus validation
    # data (see fit_final_models), would run past the remaining budget, it
    # trains on the largest fraction that fits.
    def projected(rows: int) -> float:
        # Tree building grows a little faster than the row count, so the
        # estimate is deliberately pessimistic.
        return last_seconds * (rows / max(1, last_rows)) ** 1.2 if last_rows else 0.0

    final_rows = group.final if group.final is not None else train

    def final_fit(fraction: float) -> float:
        """Projected seconds for the final Random Forest on this share of its rows."""
        return projected(_fraction_rows(final_rows, fraction))

    full_rows = len(train)
    curve_note = ""
    for fraction in [f for f in fractions if f < 0.999]:
        rows = len(_class_fraction(train, fraction))
        if last_rows and (projected(rows) > curve_deadline.remaining()
                          or projected(rows) + projected(full_rows) + final_fit(1.0) > budget.remaining()):
            curve_note = (f"the report-only learning curve stopped before {fraction:.0%} to leave time for the "
                          "fit on all rows")
            result.budget_events.append(f"Learning curve stopped before {fraction:.0%}: time budget.")
            break
        _, score, seconds, rows = fit_rf(fraction)
        if previous is not None and score - previous < min_gain and result.plateau_fraction is None:
            result.plateau_fraction = fraction
        previous, last_seconds, last_rows = score, seconds, rows
    estimate = projected(full_rows) + final_fit(1.0)
    if not last_rows or estimate <= budget.remaining():
        _, score, _, _ = fit_rf(1.0)
        if previous is not None and score - previous < min_gain and result.plateau_fraction is None:
            result.plateau_fraction = 1.0
        best_fraction = 1.0
        if group.capped:
            stop_rule = "row caps"
            stop_detail = ("Random Forest trained on all of its rows after the per-file and per-class row caps, "
                           "which set the training size")
        else:
            stop_rule = "all available data"
            stop_detail = "Random Forest trained on every available training record"
    else:
        fits = [f for f in fitted if f < 0.999] or [min(fitted)]
        affordable = [f for f in sorted(set(fractions) | set(fitted)) if f < 0.999
                      and (0.0 if f in fitted else projected(len(_class_fraction(train, f)))) + final_fit(f)
                      <= budget.remaining()]
        best_fraction = max(affordable) if affordable else max(fits)
        if best_fraction not in fitted:
            fit_rf(best_fraction)
        stop_rule = "time budget"
        stop_detail = (f"training on all {fmt_int(full_rows)} rows, and then the final model on training plus "
                       f"validation data, would take about {estimate:.0f}s, more than the {budget.remaining():.0f}s "
                       f"left in the time budget, so Random Forest trained on {best_fraction:.0%} of its rows")
        result.budget_events.append(f"Random Forest trained on {best_fraction:.0%} of its rows: time budget.")
    curve = [x for x in result.learning_curve]
    if len(curve) >= 2:
        gain = 100 * (curve[-1]["val_score"] - curve[-2]["val_score"])
        stop_detail += (f"; the report-only learning curve changed validation {metric} by {gain:+.2f} points between "
                        f"{curve[-2]['fraction']:.0%} and {curve[-1]['fraction']:.0%} of the data")
        if result.plateau_fraction is not None:
            stop_detail += f" (it flattened at {result.plateau_fraction:.0%})"
    if curve_note:
        stop_detail += f"; {curve_note}"
    model, score, seconds, rows = fitted[best_fraction]
    rf.model, rf.val_score, rf.train_seconds, rf.train_rows = model, score, seconds, rows
    result.chosen_fraction, result.stop_rule, result.stop_detail = best_fraction, stop_rule, stop_detail
    result.models["random_forest"] = rf
    chosen = _class_fraction(train, best_fraction)
    X_fit, y_fit = chosen[features], chosen["__target__"].astype(object)
    result.train_raw_labels = sorted(set(chosen["__raw__"]))
    LOG.info("    Random Forest training size set by: %s (using %.0f%% = %s rows).", stop_rule, 100 * best_fraction,
             fmt_int(len(chosen)))

    # ---- Random Forest alert thresholds: one per dataset, plus the group
    # default for files whose dataset is unknown. Training/validation data only.
    if "benign" in classes:
        result.threshold = choose_alert_thresholds(group, result, rf, chosen, budget)
        rf.extra["threshold"] = result.threshold["threshold"]
        rf.extra["thresholds"] = {d: v["threshold"] for d, v in result.threshold["datasets"].items()}
        missed = [d for d, v in result.threshold["datasets"].items()
                  if not v["target_reached"] and not group.official.get(d)]
        if missed and budget.remaining() > 30:
            try:
                result.threshold["cv_evidence"] = cv_evidence(chosen, features, group.types, rf.params)
            except Exception as exc:  # evidence is optional; never fail training over it
                LOG.debug("cross-validated evidence failed: %s", exc)
        for dataset, decision in result.threshold["datasets"].items():
            LOG.info("    Alert threshold %.2f for %s (%s); on %s: detection %s, false-positive rate %s.",
                     decision["threshold"], shown(dataset, 40), decision["reason"], decision["source"].split(":")[0],
                     fmt_pct(decision["selection"]["detection_rate"]),
                     fmt_pct(decision["selection"]["false_positive_rate"], 2))
        if len(result.threshold["datasets"]) != 1:
            LOG.info("    Default alert threshold %.2f for files whose dataset is unknown (%s; on %s).",
                     result.threshold["threshold"], result.threshold["reason"],
                     result.threshold["source"].split(":")[0])

    # ---- Linear SVM.
    svm = ModelResult("svm")
    try:
        svm_deadline = _deadline_for(group_deadline, 0.25)
        svm_settings = MODEL_SETTINGS["svm"]
        svm.params, svm.tuning = holdout_search(
            "svm", svm_settings["search"],
            lambda p: Pipeline([("prep", build_preprocessor(result.numeric, result.categorical, True)),
                                ("clf", _svm(p, calibrated=False))]),
            X_tune, y_tune, X_val, y_val, svm_deadline, metric)
        t0 = time.perf_counter()
        svm_frame = per_class_cap(chosen, int(SETTINGS["max_rows_per_class"]), label="__target__")
        svm.model = Pipeline([("prep", build_preprocessor(result.numeric, result.categorical, True)),
                              ("clf", _svm(svm.params, calibrated=True))])
        with quiet_warnings(result.warnings, "Linear SVM"):
            svm.model.fit(svm_frame[features], svm_frame["__target__"].astype(object))
        svm.train_seconds, svm.train_rows = time.perf_counter() - t0, len(svm_frame)
        svm.val_score = score_metric(y_val, svm.model.predict(X_val), metric)
        LOG.info("    Linear SVM: C=%s, validation %s %s (%.1fs)", svm.params.get("C"), metric,
                 fmt_num(svm.val_score), svm.train_seconds)
    except Exception as exc:
        svm.status, svm.reason, svm.model = "failed", f"{type(exc).__name__}: {shown(exc, 160)}", None
        LOG.warning("Linear SVM failed in group %s: %s", group.gid, svm.reason)
    result.models["svm"] = svm

    # ---- Neural network with early stopping on the validation set.
    mlp = ModelResult("mlp")
    try:
        mlp_settings = MODEL_SETTINGS["mlp"]
        mlp_frame = per_class_cap(chosen, int(mlp_settings["class_cap"]), label="__target__")
        mlp_deadline = _deadline_for(group_deadline, 0.60)
        tune_epochs = int(mlp_settings["tuning_epochs"])

        def _short_mlp(params: dict[str, Any]) -> Any:
            return _ShortMLP(params, tune_epochs, result.numeric, result.categorical, classes)

        mlp.params, mlp.tuning = holdout_search("mlp", mlp_settings["search"], _short_mlp, X_tune, y_tune,
                                                X_val, y_val, Deadline(mlp_deadline.remaining() * 0.35), metric)
        t0 = time.perf_counter()
        mlp.model, result.mlp_history, result.mlp_stop, best_epoch = train_mlp_early_stopping(
            build_preprocessor(result.numeric, result.categorical, True), mlp.params,
            mlp_frame[features], mlp_frame["__target__"].astype(object), X_val, y_val, classes,
            int(mlp_settings["max_epochs"]), int(mlp_settings["patience"]), mlp_deadline, metric)
        mlp.train_seconds, mlp.train_rows = time.perf_counter() - t0, len(mlp_frame)
        mlp.val_score = score_metric(y_val, mlp.model.predict(X_val), metric)
        mlp.extra = {"best_epoch": best_epoch, "stop": result.mlp_stop, "epochs_run": len(result.mlp_history)}
        LOG.info("    Neural network: %s, validation %s %s; %s", mlp.params.get("hidden_layer_sizes"),
                 metric, fmt_num(mlp.val_score), result.mlp_stop)
    except Exception as exc:
        mlp.status, mlp.reason, mlp.model = "failed", f"{type(exc).__name__}: {shown(exc, 160)}", None
        LOG.warning("Neural network failed in group %s: %s", group.gid, mlp.reason)
    result.models["mlp"] = mlp

    # ---- Isolation Forest on benign training traffic only.
    iso = ModelResult("isolation_forest")
    try:
        benign = chosen[chosen["__target__"] == "benign"]
        if len(benign) < 20:
            raise IDSError("fewer than 20 benign training rows")
        iso_settings = MODEL_SETTINGS["isolation_forest"]
        t0 = time.perf_counter()
        iso.model = Pipeline([("prep", build_preprocessor(result.numeric, result.categorical, False)),
                              ("clf", IsolationForest(n_estimators=int(iso_settings["n_estimators"]),
                                                      max_samples=min(int(iso_settings["max_samples"]), len(benign)),
                                                      random_state=RANDOM_SEED, n_jobs=int(SETTINGS["n_jobs"])))])
        with quiet_warnings():
            iso.model.fit(benign[features])
        iso.train_seconds, iso.train_rows = time.perf_counter() - t0, len(benign)
        val_scores = iso.model.score_samples(X_val)
        benign_val = val_scores[(y_val == "benign").to_numpy()]
        reference = benign_val if len(benign_val) >= 20 else iso.model.score_samples(benign[features])
        threshold = float(np.quantile(reference, float(iso_settings["target_fpr"])))
        iso.extra = {"threshold": threshold, "target_fpr": float(iso_settings["target_fpr"])}
        val_pred = np.where(val_scores < threshold, "malicious", "benign")
        iso.val_score = score_metric((y_val != "benign").map({True: "malicious", False: "benign"}), val_pred, metric)
    except Exception as exc:
        iso.status, iso.reason, iso.model = "failed", f"{type(exc).__name__}: {shown(exc, 160)}", None
        LOG.warning("Isolation Forest skipped in group %s: %s", group.gid, iso.reason)
    result.models["isolation_forest"] = iso

    # ---- Random Forest + Isolation Forest: flag when either one flags.
    combo = ModelResult("rf_plus_iforest")
    if rf.model is not None and iso.model is not None and rf.extra.get("threshold") is not None:
        combo.model = {"rf": rf.model, "iso": iso.model}
        combo.extra = {"rf_threshold": rf.extra["threshold"], "rf_thresholds": dict(rf.extra.get("thresholds") or {}),
                       "iso_threshold": iso.extra["threshold"]}
        combo.train_rows = 0
    else:
        combo.status, combo.reason = "not applicable", "needs both Random Forest and the Isolation Forest"
    result.models["rf_plus_iforest"] = combo

    # ---- Rule-based detector (no training) and the majority-class baseline.
    rules = ModelResult("rules")
    usable_rules = applicable_rules(group.features)
    result.rules_used = [r["name"] for r in usable_rules]
    if usable_rules:
        rules.extra = {"rules": [{"name": r["name"], "category": r["category"], "why": r["why"],
                                  "conditions": r["conditions"]} for r in usable_rules]}
        predicted, _ = apply_rules(val, usable_rules, group.label_mode)
        rules.val_score = score_metric(y_val, predicted, metric)
    else:
        rules.status, rules.reason = "not applicable", "none of the rule features exist in this group"
    result.models["rules"] = rules
    dummy = ModelResult("dummy")
    t0 = time.perf_counter()
    if group.majority_class in classes:
        baseline = DummyClassifier(strategy="constant", constant=group.majority_class)
        dummy.extra = {"predicts": group.majority_class,
                       "basis": "majority class of the uncapped training data (distinct records)"}
    else:
        baseline = DummyClassifier(strategy="most_frequent")
        dummy.extra = {"basis": "majority class of the training sample"}
    dummy.model = Pipeline([("prep", build_preprocessor(result.numeric, result.categorical, False)),
                            ("clf", baseline)])
    dummy.model.fit(X_fit, y_fit)
    dummy.train_seconds, dummy.train_rows = time.perf_counter() - t0, len(X_fit)
    dummy.val_score = score_metric(y_val, dummy.model.predict(X_val), metric)
    result.models["dummy"] = dummy

    result.training_rows = training_rows_text(result)

    # ---- Model selection on validation data only.
    contenders = {n: m for n, m in result.models.items()
                  if n in SUPERVISED_MODELS and m.status == "ok" and m.val_score is not None}
    ranked = sorted(contenders, key=lambda n: (-round(contenders[n].val_score, 6), SUPERVISED_MODELS.index(n)))
    result.selected = ranked[0]
    rf_score = contenders.get("random_forest").val_score if "random_forest" in contenders else None
    others = [n for n in ranked if n != "random_forest"]
    if rf_score is not None and others:
        best_other = others[0]
        result.rf_won = result.selected == "random_forest"
        result.runner_up = best_other if result.rf_won else result.selected
        result.rf_margin = rf_score - contenders[result.runner_up].val_score
    LOG.info("    Selected model: %s (validation %s %s).", MODEL_TITLES[result.selected], metric,
             fmt_num(contenders[result.selected].val_score))
    result.budget_events.extend(budget.events)

    # ---- Permutation importance on validation rows. It is the last step that
    # reads validation data, so it runs here, with the model trained during
    # selection, before the final models add those rows to their training data.
    if rf.model is not None:
        if budget.remaining() > 30:
            try:
                sample = stratified_cap(val, int(SETTINGS["permutation_max_rows"]), label="__target__")
                with quiet_warnings():
                    perm = permutation_importance(rf.model, sample[features], sample["__target__"].astype(object),
                                                  scoring="f1_macro", n_repeats=int(SETTINGS["permutation_repeats"]),
                                                  random_state=RANDOM_SEED, n_jobs=1)
                result.importances["permutation"] = dict(sorted(
                    zip(features, (float(v) for v in perm.importances_mean)), key=lambda kv: -kv[1]))
                result.importances["permutation_rows"] = int(len(sample))
            except Exception as exc:
                LOG.debug("permutation importance failed: %s", exc)
        else:
            result.budget_events.append(f"[{group.gid}] Permutation importance skipped: time budget.")
    LOG.debug("group %s training took %.1fs", group.gid, time.monotonic() - started)
    return result


class _ShortMLP:
    """Tuning helper: a briefly trained network for comparing settings."""

    def __init__(self, params: dict[str, Any], epochs: int, numeric: Sequence[str],
                 categorical: Sequence[str], classes: Sequence[str]) -> None:
        self.params, self.epochs, self.classes = params, epochs, list(classes)
        self.pipeline = Pipeline([("prep", build_preprocessor(numeric, categorical, True)),
                                  ("clf", _mlp(params, 1000))])

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "_ShortMLP":
        prep = self.pipeline.named_steps["prep"]
        network = _mlp(self.params, len(X))
        Xt = prep.fit_transform(X)
        for _ in range(self.epochs):
            network.partial_fit(Xt, np.asarray(y, dtype=object), classes=np.asarray(self.classes, dtype=object))
        self.pipeline.steps[-1] = ("clf", network)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.pipeline.predict(X)


FINAL_DATA = "training plus validation data"
SELECTION_DATA = "the training split (fit during selection)"


def fit_final_models(result: GroupResult) -> None:
    """Retrain the final models on training plus validation data.

    Every choice was made before this point, on the training split and the
    validation rows: the features, each model's settings, Random Forest's
    alert thresholds and share of rows, the Isolation Forest's operating point
    (the share of benign records it flags), the neural network's stopping
    epoch and the selected model. The models named in
    SETTINGS["final_retrain_models"] are fit again with those choices on
    training plus validation data (for a dataset with official files, its
    whole official training file after the row caps). Any other model keeps
    its fit from selection, on the training split only, and so does a model
    whose second fit fails (with a warning). The test records are scored
    after this, once. The validation sample is dropped here, so no later step
    can read it as validation data.
    """
    group = result.group
    retrain = set(SETTINGS["final_retrain_models"])
    rf = result.models.get("random_forest")
    selection_rows = rf.train_rows if rf else 0
    rows = _class_fraction(final_training_rows(group), result.chosen_fraction)
    classes = class_order(set(group.classes) | set(rows["__target__"]))
    if classes != list(group.classes):
        # A class whose rows all ended up in the validation sample: the final
        # models learn it too, so it is no longer an untrained test class.
        LOG.info("  [%s] The final models also learn %s (validation rows only).", group.gid,
                 ", ".join(c for c in classes if c not in group.classes))
        group.classes = classes
        group.untrained_test_classes = {c: n for c, n in group.untrained_test_classes.items() if c not in classes}
    started = time.perf_counter()
    retrained: list[str] = []
    kept: list[str] = []
    failed: list[str] = []
    for name in SUPERVISED_MODELS + REFERENCE_MODELS:
        mr = result.models.get(name)
        if mr is None or mr.status != "ok" or mr.model is None or name in ("rules", "rf_plus_iforest"):
            continue
        epochs = int(mr.extra.get("best_epoch") or 0) if name == "mlp" else 0
        if name not in retrain or (name == "mlp" and epochs < 1):
            mr.extra["trained_on"] = SELECTION_DATA
            kept.append(name)
            continue
        t0 = time.perf_counter()
        try:
            model, used, cutoff = _final_fit(name, mr, result, rows, classes, epochs)
        except Exception as exc:  # keep the selection fit rather than lose the group
            message = (f"{MODEL_TITLES[name]} could not be retrained on {FINAL_DATA} ({type(exc).__name__}: "
                       f"{shown(exc, 120)}); it keeps the fit from selection")
            LOG.warning("    %s.", message)
            result.warnings.append(message + ".")
            mr.extra["trained_on"] = SELECTION_DATA
            failed.append(name)
            continue
        if cutoff is not None:
            mr.extra["selection_threshold"] = mr.extra.get("threshold")
            mr.extra["threshold"] = cutoff
        mr.model, mr.train_seconds, mr.train_rows = model, time.perf_counter() - t0, used
        mr.extra["trained_on"] = FINAL_DATA
        retrained.append(name)
    combo = result.models.get("rf_plus_iforest")
    if combo and combo.status == "ok" and isinstance(combo.model, dict):
        iso = result.models["isolation_forest"]
        combo.model = {"rf": result.models["random_forest"].model, "iso": iso.model}
        combo.extra["iso_threshold"] = iso.extra["threshold"]
    result.train_raw_labels = sorted(set(rows["__raw__"]))
    seconds = time.perf_counter() - started
    result.final_training = {
        "trained_on": FINAL_DATA, "rows": int(len(rows)), "share_of_rows": result.chosen_fraction,
        "selection_rows": int(selection_rows), "retrained": retrained, "kept_from_selection": kept,
        "retraining_failed": failed,
        "rows_by_dataset": {str(d): int(n) for d, n in rows["__dataset__"].value_counts().sort_index().items()},
        "seconds": round(seconds, 1)}
    result.training_rows = training_rows_text(result)
    learned = [MODEL_TITLES[n] for n in retrained if n != "dummy"]
    LOG.info("    Final models: %s retrained on %s (%s rows, %.1fs)%s.", _join_and(learned) or "none", FINAL_DATA,
             fmt_int(len(rows)), seconds,
             f"; {_join_and([MODEL_TITLES[n] for n in kept])} kept the fit from selection" if kept else "")
    group.val = None


def _final_fit(name: str, mr: ModelResult, result: GroupResult, rows: pd.DataFrame, classes: Sequence[str],
               epochs: int) -> tuple[Any, int, Optional[float]]:
    """Fit one final model with the choices made during selection.

    Returns (model, training rows used, new Isolation Forest cutoff or None)."""
    features = result.features
    X, y = rows[features], rows["__target__"].astype(object)
    cutoff = None
    if name == "random_forest":
        model = Pipeline([("prep", build_preprocessor(result.numeric, result.categorical, False)),
                          ("clf", _rf(mr.params, int(MODEL_SETTINGS["random_forest"]["n_estimators"]), len(rows)))])
        with quiet_warnings(result.warnings, "Random Forest"):
            model.fit(X, y)
        used = len(rows)
    elif name == "isolation_forest":
        benign = rows[rows["__target__"] == "benign"]
        iso_settings = MODEL_SETTINGS["isolation_forest"]
        model = Pipeline([("prep", build_preprocessor(result.numeric, result.categorical, False)),
                          ("clf", IsolationForest(n_estimators=int(iso_settings["n_estimators"]),
                                                  max_samples=min(int(iso_settings["max_samples"]), len(benign)),
                                                  random_state=RANDOM_SEED, n_jobs=int(SETTINGS["n_jobs"])))])
        with quiet_warnings():
            model.fit(benign[features])
        # The operating point chosen during selection is kept: flag the target
        # share of benign records. A raw anomaly-score cutoff belongs to one
        # fitted forest and does not carry over to a refit one (refitting with
        # another random seed moves it too), so the final forest's cutoff is
        # the same quantile of its own scores on its benign training rows, the
        # rule selection falls back on when validation has too few benign rows.
        target = float(mr.extra.get("target_fpr", iso_settings["target_fpr"]))
        cutoff = float(np.quantile(model.score_samples(benign[features]), target))
        used = len(benign)
    elif name == "mlp":
        # As many epochs as the best epoch found with early stopping.
        frame = per_class_cap(rows, int(MODEL_SETTINGS["mlp"]["class_cap"]), label="__target__")
        prep = build_preprocessor(result.numeric, result.categorical, True)
        Xt = prep.fit_transform(frame[features])
        yt = np.asarray(frame["__target__"], dtype=object)
        network = _mlp(mr.params, len(Xt))
        for _ in range(epochs):
            with quiet_warnings():
                network.partial_fit(Xt, yt, classes=np.asarray(list(classes), dtype=object))
        model, used = Pipeline([("prep", prep), ("clf", network)]), len(frame)
    elif name == "svm":
        frame = per_class_cap(rows, int(SETTINGS["max_rows_per_class"]), label="__target__")
        model = Pipeline([("prep", build_preprocessor(result.numeric, result.categorical, True)),
                          ("clf", _svm(mr.params, calibrated=True))])
        with quiet_warnings(result.warnings, "Linear SVM"):
            model.fit(frame[features], frame["__target__"].astype(object))
        used = len(frame)
    else:  # the baseline: same strategy (and constant), new rows
        model = clone(mr.model)
        model.fit(X, y)
        used = len(rows)
    return model, used, cutoff


def _join_and(items: Sequence[str]) -> str:
    items = list(items)
    if len(items) <= 2:
        return " and ".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def training_rows_text(result: GroupResult) -> dict[str, str]:
    """How each model's training rows were chosen, for the report's appendix."""
    models = result.models
    cap_rf = fmt_int(SETTINGS["rf_max_rows_per_class"])
    final = result.final_training or {}

    def rows_of(name: str) -> str:
        return fmt_int(models[name].train_rows) if name in models else "0"

    def source(name: str) -> str:
        mr = models.get(name)
        on_final = mr is not None and mr.extra.get("trained_on") == FINAL_DATA
        return FINAL_DATA if on_final else "the training split"

    text = {}
    rf = models.get("random_forest")
    if rf is not None:
        text["random_forest"] = (
            f"{rows_of('random_forest')} rows of {source('random_forest')}: up to {cap_rf} per class"
            + (f", {result.chosen_fraction:.0%} of them because of the time budget" if result.chosen_fraction < 0.999
               else "")
            + (f" (during selection, {fmt_int(final['selection_rows'])} rows of the training split)"
               if final.get("selection_rows") and source("random_forest") == FINAL_DATA else "")
            + f"; each tree draws a bootstrap sample of at most "
            f"{fmt_int(MODEL_SETTINGS['random_forest']['max_rows_per_tree'])} rows, with "
            "class_weight=balanced_subsample")
    if "svm" in models:
        text["svm"] = (f"{rows_of('svm')} rows: up to {fmt_int(SETTINGS['max_rows_per_class'])} per class of "
                       f"{source('svm')}, with class_weight=balanced"
                       + ("; fit during selection and not retrained on training plus validation data, because a "
                          "second fit would push a full run past the time budget"
                          if final and source("svm") != FINAL_DATA else ""))
    if "mlp" in models:
        epochs = models["mlp"].extra.get("best_epoch")
        text["mlp"] = (f"{rows_of('mlp')} rows: up to {fmt_int(MODEL_SETTINGS['mlp']['class_cap'])} per class of "
                       f"{source('mlp')}"
                       + (f", trained for {epochs} epochs, the best epoch found with early stopping during selection"
                          if source("mlp") == FINAL_DATA and epochs else "")
                       + " (the network has no class weights)")
    if "isolation_forest" in models:
        default_share = MODEL_SETTINGS["isolation_forest"]["target_fpr"]
        share = float(models["isolation_forest"].extra.get("target_fpr", default_share))
        text["isolation_forest"] = (
            f"{rows_of('isolation_forest')} benign rows of {source('isolation_forest')}; it flags a record when it "
            f"looks more anomalous than {1 - share:.0%} of benign records"
            + (" (the cutoff recomputed for the final forest on its benign training rows)"
               if source("isolation_forest") == FINAL_DATA else ""))
    text["dummy"] = "predicts one class and learns nothing else"
    return text


# =============================================================================
# SECTION 9. EVALUATION
# The test set is used once, here, for final reporting. Accuracy alone is
# never used to judge a model: the report shows per-class precision, recall
# and F1, confusion matrices, ROC and precision-recall curves, and the two
# operational figures: detection rate and false-positive rate.
# =============================================================================

def class_order(labels: Iterable[str]) -> list[str]:
    order = list(CATEGORIES) + [BINARY_MALICIOUS]
    present = set(labels)
    return [c for c in order if c in present] + sorted(present - set(order))


def _downsample_curve(x: np.ndarray, y: np.ndarray, limit: int = 1500) -> tuple[list[float], list[float]]:
    if len(x) > limit:
        idx = np.unique(np.linspace(0, len(x) - 1, limit).astype(int))
        x, y = x[idx], y[idx]
    return [float(v) for v in x], [float(v) for v in y]


def evaluate_predictions(y_true: Sequence[str], y_pred: Sequence[str], proba: Optional[np.ndarray],
                         proba_classes: Sequence[str], binary_score: Optional[np.ndarray],
                         multiclass: bool = True,
                         trained_classes: Optional[Sequence[str]] = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """All metrics for one model on one dataset, plus curve points for charts.

    Two kinds of scores are kept apart. Binary scores (benign versus
    malicious) use every row and exist for every model. Multi-class scores
    (attack categories) use only rows whose category the models were trained
    on, and average over those categories: a category with no training rows
    would score zero for every model and say nothing about the models.
    Attack types seen only in testing are covered by the binary and
    novel-attack results instead. multiclass=False marks a model that only
    says benign or malicious (the Isolation Forest).

    The classification report and its averages cover only classes that have
    test records here. A class with none (CIC-DDoS2019, which shares a model
    with CIC-IDS2017, has no probe or web-attack records) would score zero
    and pull the macro average down without saying anything about the model.
    """
    y_true = np.asarray(y_true, dtype=object)
    y_pred = np.asarray(y_pred, dtype=object)
    metrics: dict[str, Any] = {"rows": int(len(y_true)), "multiclass": bool(multiclass)}
    curves: dict[str, Any] = {"per_class_roc": {}, "per_class_pr": {}}
    truth_bin = np.where(y_true == "benign", "benign", "malicious").astype(object)
    pred_bin = np.where(y_pred == "benign", "benign", "malicious").astype(object)
    if multiclass:
        known = list(trained_classes) if trained_classes else sorted(set(y_true) | set(y_pred))
        mask = np.isin(y_true, known)
        eval_true, eval_pred = y_true[mask], y_pred[mask]
        shown_classes = class_order(known)
        untrained = Counter(y_true[~mask].tolist())
        metrics["untrained_rows"] = int((~mask).sum())
        metrics["untrained_classes"] = dict(untrained)
    else:
        eval_true, eval_pred = truth_bin, pred_bin
        shown_classes = class_order(set(eval_true) | set(eval_pred))
    present = set(eval_true.tolist())
    averaged = [c for c in shown_classes if c in present]
    # The confusion matrix shows every test row, including categories with no
    # training rows, so it is visible where those rows went.
    matrix_true, matrix_pred = (y_true, y_pred) if multiclass else (truth_bin, pred_bin)
    labels = class_order(set(matrix_true) | set(matrix_pred) | set(shown_classes))
    metrics["labels"] = averaged
    metrics["matrix_labels"] = labels
    if len(eval_true):
        metrics["accuracy"] = float(accuracy_score(eval_true, eval_pred))
        metrics["macro_f1"] = float(f1_score(eval_true, eval_pred, labels=averaged, average="macro", zero_division=0))
        metrics["weighted_f1"] = float(f1_score(eval_true, eval_pred, labels=averaged, average="weighted", zero_division=0))
        report = classification_report(eval_true, eval_pred, labels=averaged, output_dict=True, zero_division=0)
    else:
        metrics["accuracy"] = metrics["macro_f1"] = metrics["weighted_f1"] = None
        report = {}
    metrics["classification_report"] = report
    metrics["macro_precision"] = float(report["macro avg"]["precision"]) if report else None
    metrics["macro_recall"] = float(report["macro avg"]["recall"]) if report else None
    matrix = confusion_matrix(matrix_true, matrix_pred, labels=labels)
    sums = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(matrix, sums, out=np.zeros_like(matrix, dtype=float), where=sums > 0)
    metrics["confusion"] = matrix.tolist()
    metrics["confusion_normalized"] = np.round(normalized, 4).tolist()
    is_attack = truth_bin == "malicious"
    flagged = pred_bin == "malicious"
    tp = int(np.sum(is_attack & flagged))
    fn = int(np.sum(is_attack & ~flagged))
    fp = int(np.sum(~is_attack & flagged))
    tn = int(np.sum(~is_attack & ~flagged))
    binary: dict[str, Any] = {"tp": tp, "fp": fp, "tn": tn, "fn": fn,
                              "detection_rate": tp / (tp + fn) if (tp + fn) else None,
                              "false_positive_rate": fp / (fp + tn) if (fp + tn) else None,
                              "precision": tp / (tp + fp) if (tp + fp) else None,
                              "accuracy": (tp + tn) / max(1, len(y_true))}
    if binary["precision"] is not None and binary["detection_rate"] is not None and (binary["precision"] + binary["detection_rate"]) > 0:
        binary["f1"] = 2 * binary["precision"] * binary["detection_rate"] / (binary["precision"] + binary["detection_rate"])
    else:
        binary["f1"] = None
    if binary_score is not None and 0 < is_attack.sum() < len(is_attack):
        score = np.nan_to_num(np.asarray(binary_score, dtype=float), nan=0.0)
        binary["roc_auc"] = float(roc_auc_score(is_attack.astype(int), score))
        binary["average_precision"] = float(average_precision_score(is_attack.astype(int), score))
        fpr, tpr, _ = roc_curve(is_attack.astype(int), score)
        precision, recall, _ = precision_recall_curve(is_attack.astype(int), score)
        curves["binary_roc"] = _downsample_curve(fpr, tpr)
        curves["binary_pr"] = _downsample_curve(recall, precision)
    else:
        binary["roc_auc"] = None
        binary["average_precision"] = None
    metrics["binary"] = binary
    per_class_auc: dict[str, float] = {}
    if multiclass and proba is not None and len(proba_classes) > 2:
        for index, cls in enumerate(proba_classes):
            positive = (y_true == cls).astype(int)
            if 0 < positive.sum() < len(positive):
                column = np.nan_to_num(proba[:, index].astype(float))
                per_class_auc[cls] = float(roc_auc_score(positive, column))
                fpr, tpr, _ = roc_curve(positive, column)
                precision, recall, _ = precision_recall_curve(positive, column)
                curves["per_class_roc"][cls] = _downsample_curve(fpr, tpr) + (per_class_auc[cls],)
                curves["per_class_pr"][cls] = _downsample_curve(recall, precision) + (
                    float(average_precision_score(positive, column)),)
    metrics["per_class_roc_auc"] = per_class_auc
    metrics["macro_roc_auc"] = float(np.mean(list(per_class_auc.values()))) if per_class_auc else binary["roc_auc"]
    return metrics, curves


def run_model(name: str, mr: ModelResult, frame: pd.DataFrame, features: Sequence[str],
              mode: str) -> tuple[np.ndarray, Optional[np.ndarray], list[str], Optional[np.ndarray], float]:
    """Predict with one model. Returns (pred, proba, proba_classes, binary_score, seconds).

    Random Forest flags by total attack probability at its alert threshold:
    each test record uses its own dataset's threshold, and records of an
    unknown dataset use the group default. The combined detector flags when
    Random Forest or the Isolation Forest does; its score is the larger of the
    two scores relative to their thresholds, so the record is flagged exactly
    when that score reaches 1.
    """
    X = frame[list(features)]
    t0 = time.perf_counter()
    malicious = BINARY_MALICIOUS
    if name == "isolation_forest":
        scores = mr.model.score_samples(X)
        pred = np.where(scores < mr.extra["threshold"], malicious, "benign").astype(object)
        return pred, None, [], -scores, time.perf_counter() - t0
    if name == "rf_plus_iforest":
        rf_model, iso_model = mr.model["rf"], mr.model["iso"]
        with quiet_warnings():
            proba = rf_model.predict_proba(X)
        rf_threshold = row_thresholds(frame, mr.extra["rf_threshold"], mr.extra.get("rf_thresholds"))
        rf_pred, attack_p = flagged_predictions(proba, rf_model.classes_, rf_threshold)
        iso_scores = iso_model.score_samples(X)
        iso_flag = iso_scores < mr.extra["iso_threshold"]
        rf_flag = rf_pred != "benign"
        pred = np.where(rf_flag, rf_pred, np.where(iso_flag, malicious, "benign")).astype(object)
        score = np.maximum(attack_p / np.maximum(rf_threshold, 1e-9),
                           (-iso_scores) / max(-mr.extra["iso_threshold"], 1e-9))
        return pred, None, [], score, time.perf_counter() - t0
    if name == "rules":
        rules = [r for r in DETECTION_RULES if r["name"] in {x["name"] for x in mr.extra.get("rules", [])}]
        pred, _ = apply_rules(frame, rules, mode)
        return pred, None, [], (pred != "benign").astype(float), time.perf_counter() - t0
    with quiet_warnings():
        proba = mr.model.predict_proba(X)
    classes = [str(c) for c in mr.model.classes_]
    if name == "random_forest" and mr.extra.get("threshold") is not None:
        threshold = row_thresholds(frame, mr.extra["threshold"], mr.extra.get("thresholds"))
        pred, binary_score = flagged_predictions(proba, classes, threshold)
    else:
        pred = np.asarray(classes, dtype=object)[np.argmax(proba, axis=1)]
        binary_score = attack_probability(proba, classes)
    return pred, proba, classes, binary_score, time.perf_counter() - t0


BINARY_ONLY_MODELS = ("isolation_forest", "rf_plus_iforest")


def dataset_results(test: pd.DataFrame, y_test: np.ndarray, pred: np.ndarray, proba: Optional[np.ndarray],
                    classes: Sequence[str], binary_score: Optional[np.ndarray], multiclass: bool,
                    trained: Sequence[str], train_raw: set[str], threshold: Optional[float],
                    per_dataset: Optional[dict[str, float]] = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """Full metrics on each dataset's own test rows (for example NSL-KDD's
    official KDDTest+ file), so every benchmark gets its own section even
    when several datasets share a schema group. Returns (metrics, curves)."""
    out: dict[str, Any] = {}
    curves: dict[str, Any] = {}
    for dataset in sorted(set(test["__dataset__"])):
        mask = (test["__dataset__"] == dataset).to_numpy()
        m, c = evaluate_predictions(y_test[mask], pred[mask], None if proba is None else proba[mask], classes,
                                    None if binary_score is None else binary_score[mask], multiclass, trained)
        m["novel_attacks"] = novel_attack_check(test["__raw__"].to_numpy()[mask], pred[mask], train_raw)
        m["files"] = sorted(set(test.loc[mask, "__file__"]))
        if threshold is not None and binary_score is not None:
            operating = (per_dataset or {}).get(dataset, threshold)
            is_attack = y_test[mask] != "benign"
            score = np.asarray(binary_score)[mask]
            m["threshold"] = operating
            m["threshold_table"] = [_rates(score[is_attack], score[~is_attack], t)
                                    for t in sorted(set(SETTINGS["report_thresholds"]) | {operating}, reverse=True)]
        out[dataset], curves[dataset] = m, c
    return out, curves


def novel_attack_check(raw_test: Sequence[str], pred: np.ndarray, train_raw: Iterable[str]) -> dict[str, Any]:
    """Detection rate on attack types that never appeared in training.

    Types are compared with attack_type_key, which ignores case, separators
    and a DrDoS_ prefix (CIC-DDoS2019 names one attack two ways)."""
    raw = np.asarray(raw_test, dtype=object)
    seen = {attack_type_key(r) for r in train_raw}
    keys = {r: attack_type_key(r) for r in pd.unique(raw)} if len(raw) else {}
    novel_mask = np.array([(keys[r] not in seen) and classify_label(r)[0] != "benign" for r in raw], dtype=bool)
    out: dict[str, Any] = {"rows": int(novel_mask.sum()), "labels": {}}
    if not novel_mask.any():
        out["detection_rate"] = None
        return out
    detected = pred != "benign"
    out["detection_rate"] = float(detected[novel_mask].mean())
    for label in sorted(set(raw[novel_mask])):
        mask = raw == label
        out["labels"][label] = {"rows": int(mask.sum()), "detected": int(detected[mask].sum())}
    return out


def rf_impurity_importance(pipeline: Pipeline, features: Sequence[str], categorical: Sequence[str]) -> pd.Series:
    """Random Forest importances, summed back onto the original columns."""
    prep = pipeline.named_steps["prep"]
    forest = pipeline.named_steps["clf"]
    names = list(prep.get_feature_names_out())
    totals: dict[str, float] = {f: 0.0 for f in features}
    cats = sorted(categorical, key=len, reverse=True)
    for name, value in zip(names, forest.feature_importances_):
        if name.startswith("num__"):
            source = name[5:]
        else:
            rest = name[5:] if name.startswith("cat__") else name
            source = next((c for c in cats if rest == c or rest.startswith(c + "_")), rest)
        totals[source] = totals.get(source, 0.0) + float(value)
    return pd.Series(totals).sort_values(ascending=False)


def evaluate_group(result: GroupResult, budget: Budget) -> None:
    """Score every model on the test set, then add explanations if time allows."""
    group = result.group
    test = group.test
    y_test = test["__target__"].astype(object).to_numpy()
    train_raw = set(result.train_raw_labels)
    rf_flagged: Optional[np.ndarray] = None
    for name in list(SUPERVISED_MODELS) + list(REFERENCE_MODELS):
        mr = result.models.get(name)
        if mr is None or mr.status != "ok":
            continue
        if name != "rules" and mr.model is None:
            continue
        try:
            pred, proba, classes, binary_score, seconds = run_model(name, mr, test, result.features, group.label_mode)
            if name == "random_forest":
                rf_flagged = np.asarray(pred, dtype=object) != "benign"
            multiclass = name not in BINARY_ONLY_MODELS
            metrics, curves = evaluate_predictions(y_test, pred, proba, classes, binary_score, multiclass,
                                                   trained_classes=group.classes)
            metrics["predict_seconds"] = seconds
            metrics["throughput_rps"] = len(test) / seconds if seconds > 0 else None
            metrics["novel_attacks"] = novel_attack_check(test["__raw__"].to_numpy(), pred, train_raw)
            threshold = mr.extra.get("threshold") if name == "random_forest" else None
            metrics["by_dataset"], curves["by_dataset"] = dataset_results(
                test, y_test, pred, proba, classes, binary_score, multiclass, group.classes, train_raw, threshold,
                mr.extra.get("thresholds") if name == "random_forest" else None)
            mr.test, mr.curves = metrics, curves
        except Exception as exc:
            mr.status, mr.reason = "failed", f"evaluation failed: {type(exc).__name__}: {shown(exc, 160)}"
            LOG.warning("Evaluating %s in group %s failed: %s", name, group.gid, mr.reason)
    result.novel = {name: mr.test.get("novel_attacks", {}) for name, mr in result.models.items() if mr.test}
    if rf_flagged is not None:
        try:
            result.fp_sources = false_positive_sources(result, rf_flagged, budget)
        except Exception as exc:  # explanation only
            LOG.debug("false-positive sources failed: %s", exc)
    rf = result.models.get("random_forest")
    if rf and rf.model is not None:
        try:
            result.importances["impurity"] = rf_impurity_importance(rf.model, result.features, result.categorical).to_dict()
        except Exception as exc:
            LOG.debug("impurity importance failed: %s", exc)
    # Permutation importance was measured on validation rows in train_group,
    # before the final models were retrained on them.
    result.cross_dataset = cross_dataset_results(result, budget)


def false_positive_sources(result: GroupResult, flagged: np.ndarray, budget: Budget) -> dict[str, dict[str, Any]]:
    """Where Random Forest's false positives on an official test file come from.

    Report only, computed after the test records were scored (the test labels
    explain results here; they choose nothing). For each dataset with an
    official test file whose test false-positive rate is above the cap, the
    benign test records Random Forest flags are traced back: how many exactly
    match a record of the training file (and how many of those carried an
    attack label there), how many match a record the leakage guard removed,
    how many repeat within the test file, and how many do neither. Then a
    small Random Forest tries to tell the training file's benign records from
    the test file's (distinct records on both sides, 3-fold cross-validated):
    a ROC AUC well above 0.5 means the test file's normal traffic differs from
    the training file's, which no training-data check can warn about.
    """
    group, test = result.group, result.group.test
    cap = float(SETTINGS["fpr_cap"])
    out: dict[str, dict[str, Any]] = {}
    benign_test = (test["__target__"] == "benign").to_numpy()
    for dataset in sorted(set(test["__dataset__"].astype(str))):
        if not group.official.get(dataset) or budget.remaining() < 30:
            continue
        in_set = (test["__dataset__"].astype(str) == dataset).to_numpy()
        benign = in_set & benign_test
        fp = benign & flagged
        if not benign.any() or fp.sum() / benign.sum() <= cap:
            continue
        files = [fd for fd in group.files if fd.spec.dataset == dataset and fd.spec.role == "train"]
        known = np.unique(np.concatenate([fd.unique_fhash for fd in files])) if files else np.zeros(0, np.uint64)
        attack_known = (np.unique(np.concatenate([fd.attack_fhash for fd in files])) if files
                        else np.zeros(0, np.uint64))
        full = test.loc[fp, "__fhash_full__"].to_numpy(dtype=np.uint64) if "__fhash_full__" in test.columns \
            else test.loc[fp, "__fhash__"].to_numpy(dtype=np.uint64)
        model_hash = test.loc[fp, "__fhash__"].to_numpy(dtype=np.uint64)
        in_train = np.isin(full, known)
        with_attack_label = np.isin(full, attack_known)
        own_hashes, own_counts = np.unique(test.loc[in_set, "__fhash__"].to_numpy(dtype=np.uint64),
                                           return_counts=True)
        repeats = own_counts[np.searchsorted(own_hashes, model_hash)] > 1
        guard = np.isin(model_hash, group.guard_removed)
        entry: dict[str, Any] = {
            "false_positives": int(fp.sum()), "distinct": int(len(np.unique(model_hash))),
            "match_training_record": int(in_train.sum()), "attack_label_in_training": int(with_attack_label.sum()),
            "match_guard_removed": int(guard.sum()), "repeat_in_test": int(repeats.sum()),
            "neither": int((~in_train & ~repeats).sum()), "shift_roc_auc": None}
        # Do the files' normal records look alike? Distinct records on both sides.
        limit = int(SETTINGS["fp_source_max_rows"])
        fit = final_training_rows(group)
        train_benign = fit[(fit["__dataset__"].astype(str) == dataset) & (fit["__target__"] == "benign")]
        test_benign = test[benign].drop_duplicates(subset="__fhash__")
        if len(train_benign) >= 50 and len(test_benign) >= 50 and budget.remaining() > 60:
            try:
                from sklearn.model_selection import StratifiedKFold, cross_val_predict

                a = train_benign.sample(min(limit, len(train_benign)), random_state=RANDOM_SEED)
                b = test_benign.sample(min(limit, len(test_benign)), random_state=RANDOM_SEED)
                both = pd.concat([a[result.features], b[result.features]], ignore_index=True)
                side = np.r_[np.zeros(len(a)), np.ones(len(b))]
                probe = Pipeline([("prep", build_preprocessor(result.numeric, result.categorical, False)),
                                  ("clf", RandomForestClassifier(n_estimators=50, min_samples_leaf=2,
                                                                 n_jobs=int(SETTINGS["n_jobs"]),
                                                                 random_state=RANDOM_SEED))])
                with quiet_warnings():
                    score = cross_val_predict(probe, both, side, cv=StratifiedKFold(3, shuffle=True,
                                                                                    random_state=RANDOM_SEED),
                                              method="predict_proba")[:, 1]
                entry["shift_roc_auc"] = float(roc_auc_score(side, score))
                entry["shift_rows"] = [int(len(a)), int(len(b))]
            except Exception as exc:  # explanation only; never fail evaluation over it
                LOG.debug("benign shift check failed: %s", exc)
        out[dataset] = entry
    return out


def cross_dataset_results(result: GroupResult, budget: Budget) -> list[dict[str, Any]]:
    """Train on one dataset, test on another, to measure generalization.

    Like the final models, each of these trains on training plus validation
    data (its own dataset's rows only)."""
    group = result.group
    fit = final_training_rows(group)
    datasets = sorted(set(fit["__dataset__"]))
    test_sets = sorted(set(group.test["__dataset__"]))
    pairs = [(a, b) for a in datasets for b in test_sets if a != b]
    rows: list[dict[str, Any]] = []
    if len(set(datasets) | set(test_sets)) < 2:
        return rows
    rf = result.models.get("random_forest")
    params = rf.params if rf else {}
    for source, target in pairs[: int(SETTINGS["max_cross_dataset_pairs"])]:
        if budget.remaining() < 20:
            result.budget_events.append(f"[{group.gid}] Cross-dataset results skipped: time budget.")
            break
        train = per_class_cap(fit[fit["__dataset__"] == source],
                              int(SETTINGS["max_rows_per_class"]) // 2, label="__target__")
        test = group.test[group.test["__dataset__"] == target]
        if train["__target__"].nunique() < 2 or test.empty:
            continue
        model = Pipeline([("prep", build_preprocessor(result.numeric, result.categorical, False)),
                          ("clf", _rf(params, int(MODEL_SETTINGS["random_forest"]["tuning_estimators"]), len(train)))])
        with quiet_warnings():
            model.fit(train[result.features], train["__target__"].astype(object))
            pred = model.predict(test[result.features])
        metrics, _ = evaluate_predictions(test["__target__"].to_numpy(), pred, None, [], None, True,
                                          trained_classes=sorted(set(train["__target__"])))
        seen = set(train["__target__"])
        unseen = sorted(set(test["__target__"]) - seen)
        rows.append({"train_dataset": source, "test_dataset": target, "train_rows": int(len(train)),
                     "test_rows": int(len(test)), "macro_f1": metrics["macro_f1"], "accuracy": metrics["accuracy"],
                     "detection_rate": metrics["binary"]["detection_rate"],
                     "false_positive_rate": metrics["binary"]["false_positive_rate"],
                     "classes_missing_from_training": unseen})
        LOG.info("    Cross-dataset %s -> %s: macro-F1 %s, detection %s, FPR %s", shown(source, 30), shown(target, 30),
                 fmt_num(metrics["macro_f1"]), fmt_pct(metrics["binary"]["detection_rate"]),
                 fmt_pct(metrics["binary"]["false_positive_rate"]))
    return rows


# =============================================================================
# SECTION 10. CHARTS
# Every chart is a PNG file (embedded in the HTML report as well), drawn with
# the non-interactive backend. Colors stay the same for each model throughout.
# =============================================================================

MODEL_COLORS = {
    "random_forest": "#1f6f5c", "svm": "#355c9a", "mlp": "#8b4c9e",
    "isolation_forest": "#c27a12", "rules": "#6f6f6f", "dummy": "#b5b5b5",
}
BENIGN_COLOR, MALICIOUS_COLOR = "#2f7d4f", "#b3352b"


def _style_axes(ax: Any) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=8)
    ax.grid(axis="y", color="#e3e6ea", linewidth=0.8)
    ax.set_axisbelow(True)


def _save(fig: Any, path: Path) -> str:
    try:
        target = write_file_atomically(path, lambda handle: fig.savefig(
            handle, format=Path(path).suffix.lstrip(".") or "png", dpi=110, bbox_inches="tight",
            facecolor="white"), binary=True)
    finally:
        plt.close(fig)
    return str(target)


def chart_confusion(metrics: dict[str, Any], title: str, path: Path) -> Optional[str]:
    labels = metrics.get("matrix_labels") or metrics.get("labels") or []
    if not labels:
        return None
    counts = np.asarray(metrics["confusion"], dtype=float)
    normalized = np.asarray(metrics["confusion_normalized"], dtype=float)
    size = max(3.2, 0.55 * len(labels) + 1.6)
    fig, axes = plt.subplots(1, 2, figsize=(2 * size + 1.0, size))
    for ax, data, name in ((axes[0], counts, "Counts"), (axes[1], normalized, "Row-normalized (recall)")):
        shown_data = np.log10(data + 1) if name == "Counts" else data
        ax.imshow(shown_data, cmap="Blues", vmin=0, vmax=max(1e-9, shown_data.max()))
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7.5)
        ax.set_yticklabels(labels, fontsize=7.5)
        ax.set_xlabel("Predicted", fontsize=8)
        ax.set_ylabel("Actual", fontsize=8)
        ax.set_title(name, fontsize=9, loc="left")
        if len(labels) <= 12:
            limit = shown_data.max() if shown_data.max() > 0 else 1
            for r in range(len(labels)):
                for c in range(len(labels)):
                    value = data[r, c]
                    text = f"{int(value):,}" if name == "Counts" else f"{value:.2f}"
                    color = "white" if shown_data[r, c] > 0.6 * limit else "#1d2733"
                    ax.text(c, r, text, ha="center", va="center", fontsize=6.5, color=color)
    fig.suptitle(title, fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    return _save(fig, path)


def chart_binary_curves(result: GroupResult, path: Path, kind: str) -> Optional[str]:
    key = "binary_roc" if kind == "roc" else "binary_pr"
    entries = [(n, result.models[n]) for n in list(SUPERVISED_MODELS) + list(REFERENCE_MODELS)
               if result.models.get(n) and result.models[n].curves.get(key)]
    if not entries:
        return None
    fig, ax = plt.subplots(figsize=(5.4, 4.3))
    for name, mr in entries:
        x, y = mr.curves[key]
        binary = mr.test.get("binary", {})
        value = binary.get("roc_auc") if kind == "roc" else binary.get("average_precision")
        label = f"{MODEL_TITLES.get(name, name)} ({'AUC' if kind == 'roc' else 'AP'} {fmt_num(value)})"
        ax.plot(x, y, color=MODEL_COLORS.get(name, "#888"), linewidth=1.6, label=label,
                linestyle="--" if name in REFERENCE_MODELS else "-")
    if kind == "roc":
        ax.plot([0, 1], [0, 1], color="#cfd4da", linewidth=1, linestyle=":")
        ax.set_xlabel("False-positive rate (benign traffic flagged)", fontsize=8)
        ax.set_ylabel("Detection rate (attacks caught)", fontsize=8)
        ax.set_title(f"ROC, benign vs. malicious: {result.group.gid}", fontsize=10, loc="left")
    else:
        ax.set_xlabel("Recall (attacks caught)", fontsize=8)
        ax.set_ylabel("Precision (alerts that are real attacks)", fontsize=8)
        ax.set_title(f"Precision-recall, benign vs. malicious: {result.group.gid}", fontsize=10, loc="left")
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.03)
    _style_axes(ax)
    ax.legend(fontsize=7, frameon=False, loc="lower right" if kind == "roc" else "lower left")
    return _save(fig, path)


def chart_importance(result: GroupResult, path: Path) -> Optional[str]:
    impurity = result.importances.get("impurity") or {}
    permutation = result.importances.get("permutation") or {}
    if not impurity:
        return None
    top = int(SETTINGS["top_features_in_chart"])
    panels = [("Impurity-based (final model)", impurity)]
    if permutation:
        panels.append(("Permutation, drop in macro-F1 (validation)", permutation))
    fig, axes = plt.subplots(1, len(panels), figsize=(5.0 * len(panels), 0.26 * top + 1.2))
    axes = np.atleast_1d(axes)
    for ax, (name, values) in zip(axes, panels):
        items = sorted(values.items(), key=lambda kv: -kv[1])[:top][::-1]
        ax.barh([chart_text(k, 34) for k, _ in items], [v for _, v in items], color=MODEL_COLORS["random_forest"])
        ax.set_title(name, fontsize=9, loc="left")
        ax.tick_params(labelsize=7)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.suptitle(f"Random Forest feature importance: {result.group.gid}", fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    return _save(fig, path)


def chart_learning_curve(result: GroupResult, path: Path) -> Optional[str]:
    if not result.learning_curve:
        return None
    rows = [p["rows"] for p in result.learning_curve]
    scores = [p["val_score"] for p in result.learning_curve]
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    ax.plot(rows, scores, marker="o", color=MODEL_COLORS["random_forest"], linewidth=1.8)
    for point in result.learning_curve:
        ax.annotate(f"{point['fraction']:.0%}", (point["rows"], point["val_score"]), textcoords="offset points",
                    xytext=(0, 7), ha="center", fontsize=7)
    chosen = next((p for p in result.learning_curve if abs(p["fraction"] - result.chosen_fraction) < 1e-9), None)
    if chosen:
        ax.scatter([chosen["rows"]], [chosen["val_score"]], s=90, facecolors="none",
                   edgecolors="#1d2733", linewidths=1.4, zorder=5, label="training size used")
    plateau = next((p for p in result.learning_curve
                    if result.plateau_fraction is not None and abs(p["fraction"] - result.plateau_fraction) < 1e-9), None)
    if plateau:
        ax.axvline(plateau["rows"], color="#9aa3ad", linewidth=0.9, linestyle="--", label="curve flattened")
    if chosen or plateau:
        ax.legend(fontsize=7, frameon=False, loc="lower right")
    ax.set_xlabel("Training rows", fontsize=8)
    ax.set_ylabel(f"Validation {metric_title()}", fontsize=8)
    ax.set_title(f"Random Forest learning curve: {result.group.gid} (stopped by: {result.stop_rule})",
                 fontsize=9.5, loc="left")
    _style_axes(ax)
    return _save(fig, path)


def chart_mlp_history(result: GroupResult, path: Path) -> Optional[str]:
    if not result.mlp_history:
        return None
    epochs = [h["epoch"] for h in result.mlp_history]
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    ax.plot(epochs, [h["val_score"] for h in result.mlp_history], color=MODEL_COLORS["mlp"],
            linewidth=1.8, label=f"Validation {metric_title()}")
    ax.set_xlabel("Epoch", fontsize=8)
    ax.set_ylabel("Validation score", fontsize=8)
    twin = ax.twinx()
    twin.plot(epochs, [h["loss"] for h in result.mlp_history], color="#9aa3ad", linewidth=1.2,
              linestyle="--", label="Training loss")
    twin.set_ylabel("Training loss", fontsize=8)
    twin.tick_params(labelsize=7)
    best = result.models["mlp"].extra.get("best_epoch")
    if best:
        ax.axvline(best, color="#1d2733", linewidth=0.8, linestyle=":")
    ax.set_title(f"Neural network training: {result.group.gid}", fontsize=10, loc="left")
    _style_axes(ax)
    lines = ax.get_lines()[:1] + twin.get_lines()
    ax.legend(lines, [ln.get_label() for ln in lines], fontsize=7, frameon=False, loc="lower right")
    return _save(fig, path)


def rf_threshold_for(rf: Optional[ModelResult], dataset: str) -> Optional[float]:
    """Random Forest's alert threshold for one dataset (its own, else the group default)."""
    if rf is None:
        return None
    return (rf.extra.get("thresholds") or {}).get(dataset, rf.extra.get("threshold"))


def chart_dataset_curves(result: GroupResult, dataset: str, path: Path, kind: str) -> Optional[str]:
    """ROC (or precision-recall) curves of every model on one dataset's own test rows.

    Random Forest's operating point (its alert threshold) is marked, so the
    chart shows where the reported detection and false-positive rates sit.
    """
    key = "binary_roc" if kind == "roc" else "binary_pr"
    entries = []
    for name in list(SUPERVISED_MODELS) + list(REFERENCE_MODELS):
        mr = result.models.get(name)
        curve = (((mr.curves or {}).get("by_dataset") or {}).get(dataset) or {}).get(key) if mr else None
        if curve:
            entries.append((name, mr, curve))
    if not entries:
        return None
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    for name, mr, (x, y) in entries:
        metrics = mr.test["by_dataset"][dataset]["binary"]
        value = metrics.get("roc_auc") if kind == "roc" else metrics.get("average_precision")
        ax.plot(x, y, color=MODEL_COLORS.get(name, "#888"), linewidth=1.9 if name == "random_forest" else 1.3,
                linestyle="--" if name in REFERENCE_MODELS else "-",
                label=f"{MODEL_TITLES.get(name, name)} ({'AUC' if kind == 'roc' else 'AP'} {fmt_num(value)})")
    rf = result.models.get("random_forest")
    if rf and rf.test and dataset in (rf.test.get("by_dataset") or {}):
        point = rf.test["by_dataset"][dataset]["binary"]
        operating = rf_threshold_for(rf, dataset)
        label = f"Random Forest at threshold {operating:.2f}" if operating is not None else "Random Forest"
        if kind == "roc" and point.get("false_positive_rate") is not None:
            ax.scatter([point["false_positive_rate"]], [point["detection_rate"]], s=60, color=MODEL_COLORS["random_forest"],
                       edgecolors="#1d2733", zorder=6, label=label)
        elif kind == "pr" and point.get("precision") is not None:
            ax.scatter([point["detection_rate"]], [point["precision"]], s=60, color=MODEL_COLORS["random_forest"],
                       edgecolors="#1d2733", zorder=6, label=label)
    if kind == "roc":
        ax.plot([0, 1], [0, 1], color="#cfd4da", linewidth=1, linestyle=":")
        ax.set_xlabel("False-positive rate (benign records flagged)", fontsize=8)
        ax.set_ylabel("Detection rate (attack records flagged)", fontsize=8)
        ax.set_title(f"ROC curves: {chart_text(dataset, 80)}", fontsize=10, loc="left")
    else:
        ax.set_xlabel("Recall (detection rate)", fontsize=8)
        ax.set_ylabel("Precision (alerts that are real attacks)", fontsize=8)
        ax.set_title(f"Precision-recall curves: {chart_text(dataset, 80)}", fontsize=10, loc="left")
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.03)
    _style_axes(ax)
    ax.legend(fontsize=6.5, frameon=False, loc="lower right" if kind == "roc" else "lower left")
    return _save(fig, path)


def chart_confusion_grid(result: GroupResult, dataset: str, path: Path) -> Optional[str]:
    """Small row-normalized confusion matrices of every model except Random Forest."""
    panels = []
    for name in list(SUPERVISED_MODELS) + list(REFERENCE_MODELS):
        mr = result.models.get(name)
        metrics = ((mr.test or {}).get("by_dataset") or {}).get(dataset) if mr else None
        if name != "random_forest" and metrics and metrics.get("matrix_labels"):
            panels.append((name, metrics))
    if not panels:
        return None
    cols = min(3, len(panels))
    rows = int(math.ceil(len(panels) / cols))
    size = max(2.6, 0.38 * max(len(m["matrix_labels"]) for _, m in panels) + 1.2)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * size + 0.6, rows * size), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (name, metrics) in zip(axes.ravel(), panels):
        ax.axis("on")
        labels = metrics["matrix_labels"]
        data = np.asarray(metrics["confusion_normalized"], dtype=float)
        ax.imshow(data, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=6)
        ax.set_yticklabels(labels, fontsize=6)
        ax.set_title(MODEL_TITLES.get(name, name), fontsize=8, loc="left")
        if len(labels) <= 8:
            for r in range(len(labels)):
                for c in range(len(labels)):
                    ax.text(c, r, f"{data[r, c]:.2f}", ha="center", va="center", fontsize=5.5,
                            color="white" if data[r, c] > 0.6 else "#1d2733")
    fig.suptitle(f"Other models, row-normalized confusion matrices: {chart_text(dataset, 80)}", fontsize=9.5,
                 x=0.01, ha="left")
    fig.tight_layout()
    return _save(fig, path)


# Line colors for the accuracy trend, one per dataset in order of first
# appearance, so a dataset keeps its color as runs and datasets are added.
# Checked with a colorblind-safety validator (adjacent pairs) against the
# white report background; three slots are below 3:1 contrast, so the chart
# also carries value labels and the appendix holds the same data as a table.
TREND_COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
TREND_INK, TREND_SECONDARY, TREND_MUTED = "#0b0b0b", "#52514e", "#898781"
TREND_GRID, TREND_AXIS = "#e1e0d9", "#c3c2b7"
_RUN_FOLDER_RE = re.compile(r"^run_(\d{8})_(\d{6})")


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _rate(value: Any) -> Optional[float]:
    """A saved rate, accepted only as a finite number between 0 and 1."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) and 0.0 <= value <= 1.0 else None


def trend_points(metrics: dict[str, Any]) -> list[tuple[str, float, float]]:
    """Random Forest's (dataset, accuracy, detection rate) from one run's metrics.json.

    Reads every format this tool has written: the headline rows (1.2.0 and
    later), per-dataset results (1.1.0), or a schema group with a single
    dataset (1.0.0). A group that pooled several datasets without
    per-dataset results cannot be split by dataset, so it is skipped.
    """
    found: list[tuple[str, Any, Any]] = []
    if isinstance(metrics.get("headline"), list):
        for row in metrics["headline"]:
            row = _as_dict(row)
            found.append((row.get("dataset"), row.get("accuracy"), row.get("detection_rate")))
    else:
        for group in _as_dict(metrics.get("groups")).values():
            group = _as_dict(group)
            test = _as_dict(_as_dict(_as_dict(group.get("models")).get("random_forest")).get("test"))
            by_dataset = _as_dict(test.get("by_dataset"))
            if by_dataset:
                for dataset, entry in by_dataset.items():
                    entry = _as_dict(entry)
                    binary = _as_dict(entry.get("binary"))
                    found.append((dataset, binary.get("accuracy", entry.get("binary_accuracy")),
                                  binary.get("detection_rate", entry.get("detection_rate"))))
            elif isinstance(group.get("datasets"), list) and len(group["datasets"]) == 1:
                binary = _as_dict(test.get("binary"))
                found.append((group["datasets"][0], binary.get("accuracy"), binary.get("detection_rate")))
    points = []
    for dataset, accuracy, detection in found:
        accuracy, detection = _rate(accuracy), _rate(detection)
        if isinstance(dataset, str) and 0 < len(dataset) <= 200 and accuracy is not None and detection is not None:
            points.append((dataset, accuracy, detection))
    return points


def collect_trend_runs(results_dir: Path) -> list[dict[str, Any]]:
    """Official-split training runs in the results folder, oldest first.

    Same-distribution runs are left out (their folders start with samedist_,
    and their metrics say so). Every metrics file is untrusted input: size
    capped, parsed with the json module, and checked before use; a bad file
    is skipped, never fatal.
    """
    runs: list[dict[str, Any]] = []
    root = Path(results_dir)
    if not root.is_dir():
        return runs
    # The newest 500 run folders by name, without holding a list of every
    # entry in memory (the folder is untrusted and could hold millions).
    with os.scandir(root) as entries:
        names = heapq.nlargest(500, (e.name for e in entries
                                     if e.name.startswith("run_") and e.is_dir(follow_symlinks=False)))
    for folder in [root / name for name in sorted(names)]:
        path = folder / "metrics.json"
        try:
            if (not path.is_file() or path.is_symlink()
                    or path.stat().st_size > SECURITY_LIMITS["max_trend_metrics_bytes"]):
                continue
            metrics = load_json_file(path, "metrics.json")
        except (OSError, IDSError):
            LOG.debug("trend: skipped unreadable %s", shown(folder.name))
            continue
        if not isinstance(metrics, dict):
            continue
        evaluation = metrics.get("evaluation")
        if isinstance(evaluation, str) and evaluation.lower().startswith("same-distribution"):
            continue
        points = trend_points(metrics)
        if not points:
            continue
        match = _RUN_FOLDER_RE.match(folder.name)
        started = metrics.get("started")
        if not (isinstance(started, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}T[\d:.]+", started)):
            started = (f"{match.group(1)[:4]}-{match.group(1)[4:6]}-{match.group(1)[6:]}T"
                       f"{match.group(2)[:2]}:{match.group(2)[2:4]}:{match.group(2)[4:]}") if match else ""
        version = metrics.get("tool_version")
        version = version if isinstance(version, str) and re.fullmatch(r"[0-9A-Za-z.+-]{1,20}", version) else "?"
        runs.append({"run": folder.name, "version": version, "started": started, "points": points})
    runs.sort(key=lambda r: (r["started"], r["run"]))
    return runs


def chart_text(text: Any, limit: int = 28) -> str:
    """Input-derived text for a chart: short, ASCII, and with dollar signs
    escaped so matplotlib never parses it as math (a leading underscore
    would hide a legend entry, so it gets a space in front)."""
    value = shown(text, limit).replace("$", r"\$")
    return " " + value if value.startswith("_") else value


def stack_positions(values: Sequence[float], gap: float, low: float, high: float) -> list[float]:
    """Label positions as close as possible to values, at least gap apart, within low..high.

    Labels that would overlap form a cluster centered on their values (in
    the same order); clusters that then overlap are merged in turn.
    """
    order = sorted(range(len(values)), key=lambda i: (-values[i], i))
    clusters = [[i] for i in order]

    def top(cluster: list[int]) -> float:
        span = gap * (len(cluster) - 1)
        center = sum(values[i] for i in cluster) / len(cluster)
        return max(min(center + span / 2, high), low + span)

    merged = True
    while merged:
        merged = False
        for k in range(len(clusters) - 1):
            upper, lower = clusters[k], clusters[k + 1]
            if top(upper) - gap * (len(upper) - 1) - top(lower) < gap - 1e-9:
                clusters[k:k + 2] = [upper + lower]
                merged = True
                break
    placed = [0.0] * len(values)
    for cluster in clusters:
        start = top(cluster)
        for j, i in enumerate(cluster):
            placed[i] = start - j * gap
    return placed


def _draw_trend(runs: list[dict[str, Any]], series: dict[str, list[tuple[int, float, float]]],
                names: dict[str, str], keys: list[str], chart_path: Path) -> str:
    """Two stacked panels (accuracy, detection rate) sharing one x-axis of runs."""
    fig, axes = plt.subplots(2, 1, figsize=(8.6, 5.8), sharex=True)
    low = min(100 * min(p[i] for p in series[k]) for k in keys for i in (1, 2))
    low, high = max(0.0, math.floor((low - 3) / 5) * 5), 100.5
    titles = {k: chart_text(names[k]) for k in keys}
    named = len(keys) <= 4  # up to four lines also carry their name at the end
    handles, ends = [], []
    for panel, (ax, which, label) in enumerate(zip(axes, (1, 2), ("Accuracy, benign vs. malicious",
                                                                   "Detection rate"))):
        panel_ends = []
        for color, key in zip(TREND_COLORS, keys):
            xs = [p[0] for p in series[key]]
            ys = [100 * p[which] for p in series[key]]
            line, = ax.plot(xs, ys, color=color, linewidth=1.6, solid_joinstyle="round", solid_capstyle="round",
                            marker="o", markersize=6.5, markeredgecolor="#ffffff", markeredgewidth=1.4,
                            label=titles[key], zorder=3)
            if panel == 0:
                handles.append(line)
            panel_ends.append((xs[-1], ys[-1], f"{titles[key]} {ys[-1]:.1f}%" if named else f"{ys[-1]:.1f}%"))
        ends.append(panel_ends)
        ax.set_ylim(low, high)
        ax.set_ylabel(f"{label} (%)", fontsize=8, color=TREND_SECONDARY)
        ax.grid(axis="y", color=TREND_GRID, linewidth=0.8, linestyle="-")
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(TREND_AXIS)
        ax.tick_params(colors=TREND_MUTED, labelsize=7.5, labelcolor=TREND_SECONDARY)
    axes[-1].set_xticks(range(len(runs)))
    axes[-1].set_xticklabels([f"{r['version']}\n{r['started'][5:10]}" for r in runs], fontsize=7.5)
    axes[-1].set_xlabel("Training run (tool version and date, oldest first)", fontsize=8, color=TREND_SECONDARY)
    fig.suptitle("Random Forest across versions, each dataset scored on its own test records", fontsize=10,
                 x=0.01, ha="left", color=TREND_INK)
    if len(keys) >= 2:
        fig.legend(handles, [titles[k] for k in keys], loc="upper left", bbox_to_anchor=(0.01, 0.955),
                   ncol=min(4, len(keys)), frameon=False, fontsize=8, labelcolor=TREND_INK, handlelength=1.8)
    axes[-1].set_xlim(-0.4, len(runs) - 0.6 + 0.55)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    # Room right of the last run for the end labels: widen the x-range once
    # the layout has fixed the panel width.
    font, pt = 7.5, 72.0 / fig.dpi
    width_pt = axes[-1].bbox.width * pt
    label_pt = min(0.45 * width_pt, 14 + 0.6 * font * max(len(text) for panel in ends for _, _, text in panel))
    extra = max(0.35, label_pt * (len(runs) - 0.6) / max(width_pt - label_pt, 1.0))
    axes[-1].set_xlim(-0.4, len(runs) - 1 + extra)
    # End-of-line labels, stacked where they would overlap, with a thin
    # leader line when a label sits away from its point.
    stroke = [patheffects.withStroke(linewidth=2.6, foreground="white")]
    for ax, panel_ends in zip(axes, ends):
        per_pt = (high - low) / max(ax.bbox.height * pt, 1.0)
        gap = 1.3 * font * per_pt
        for x in sorted({e[0] for e in panel_ends}):
            group = [e for e in panel_ends if e[0] == x]
            spots = stack_positions([e[1] for e in group], gap, low + gap / 2, high - gap / 4)
            for (_, y, text), spot in zip(group, spots):
                lift = (spot - y) / per_pt
                leader = (dict(arrowstyle="-", color=TREND_MUTED, linewidth=0.6, shrinkA=1, shrinkB=4,
                               relpos=(0, 0.5)) if abs(lift) > 2.5 else None)
                ax.annotate(text, (x, y), xytext=(9, lift), textcoords="offset points", va="center", ha="left",
                            fontsize=font, color=TREND_SECONDARY, annotation_clip=False, arrowprops=leader,
                            path_effects=stroke)
    return _save(fig, chart_path)


def accuracy_trend(results_dir: Path, chart_path: Path, same_distribution: bool) -> dict[str, Any]:
    """Random Forest's accuracy and detection rate across earlier runs, per dataset.

    One line per dataset and one point per official-split run that included
    that dataset, labeled with the tool version, so datasets added later
    start their own lines. Returns the chart path (or None), a one-line note,
    and the plotted values as table rows.
    """
    if same_distribution:
        return {"chart": None, "rows": [], "note": "Accuracy trend: not shown here, because it covers official-split "
                                                   "runs only and this is a same-distribution evaluation."}
    try:
        runs = collect_trend_runs(results_dir)
    except OSError as exc:
        LOG.debug("trend: results folder unreadable: %s", exc)
        runs = []
    cap = int(SETTINGS["trend_max_runs"])
    dropped_runs = max(0, len(runs) - cap)
    runs = runs[-cap:]
    series: dict[str, list[tuple[int, float, float]]] = {}
    names: dict[str, str] = {}
    rows: list[dict[str, Any]] = []
    for index, run in enumerate(runs):
        seen: set[str] = set()
        for dataset, accuracy, detection in run["points"]:
            key = dataset_key(dataset)  # "NSL-KDD", "nsl_kdd" and "NSLKDD" are one dataset
            if key in seen:
                continue
            seen.add(key)
            series.setdefault(key, []).append((index, accuracy, detection))
            names[key] = dataset  # the latest spelling wins
            rows.append({"run": run["run"], "version": run["version"], "started": run["started"],
                         "dataset_key": key, "accuracy": accuracy, "detection_rate": detection})
    for row in rows:
        row["dataset"] = names[row.pop("dataset_key")]
    if not any(len(points) >= 2 for points in series.values()):
        return {"chart": None, "rows": rows,
                "note": "Accuracy trend: skipped, because the results folder does not yet hold two official-split "
                        "runs that included the same dataset."}
    keys = sorted(series, key=lambda k: (series[k][0][0], names[k]))[:len(TREND_COLORS)]
    try:
        path = _draw_trend(runs, series, names, keys, chart_path)
    except Exception as exc:  # a chart must never stop the run
        plt.close("all")
        LOG.warning("Accuracy trend chart could not be drawn: %s", shown(exc, 120))
        return {"chart": None, "rows": rows,
                "note": f"Accuracy trend: the chart could not be drawn ({shown(type(exc).__name__)}); the appendix "
                        "lists the values."}
    note = ("Random Forest's accuracy and detection rate per dataset, one point per official-split training run in "
            "the results folder, labeled with the tool version; a dataset's line starts with the first run that "
            "included it. The appendix lists the values.")
    if dropped_runs:
        note += f" Only the latest {cap} runs are drawn."
    if len(series) > len(keys):
        note += f" Only the first {len(keys)} datasets are drawn."
    return {"chart": path, "rows": rows, "note": note}


def make_group_charts(result: GroupResult, chart_dir: Path) -> None:
    """The report's charts: per dataset, Random Forest's confusion matrix and
    one ROC chart with every model; in the appendix, precision-recall curves,
    the other models' confusion matrices, feature importance, the learning
    curve and the neural network's training curve. A failed chart never
    stops the run."""
    gid = result.group.gid
    jobs: list[tuple[str, Callable[[], Optional[str]]]] = [
        ("importance", lambda: chart_importance(result, chart_dir / f"{gid}_feature_importance.png")),
        ("learning_curve", lambda: chart_learning_curve(result, chart_dir / f"{gid}_learning_curve.png")),
        ("mlp_history", lambda: chart_mlp_history(result, chart_dir / f"{gid}_mlp_training.png")),
    ]
    rf = result.models.get("random_forest")
    for dataset in sorted((rf.test or {}).get("by_dataset", {}) if rf else {}):
        tag = f"{gid}_{sanitize_id(dataset, 30)}"
        metrics = rf.test["by_dataset"][dataset]
        jobs.append((f"{dataset}:confusion_rf", lambda m=metrics, d=dataset, t=tag: chart_confusion(
            m, f"Random Forest confusion matrix: {chart_text(d, 80)}", chart_dir / f"{t}_confusion_random_forest.png")))
        jobs.append((f"{dataset}:roc", lambda d=dataset, t=tag: chart_dataset_curves(
            result, d, chart_dir / f"{t}_roc.png", "roc")))
        jobs.append((f"{dataset}:pr", lambda d=dataset, t=tag: chart_dataset_curves(
            result, d, chart_dir / f"{t}_precision_recall.png", "pr")))
        jobs.append((f"{dataset}:confusion_others", lambda d=dataset, t=tag: chart_confusion_grid(
            result, d, chart_dir / f"{t}_confusion_other_models.png")))
    for name, job in jobs:
        try:
            produced = job()
            if produced:
                result.charts[name] = produced
        except Exception as exc:
            plt.close("all")
            LOG.warning("Chart %s for %s could not be drawn: %s", name, gid, shown(exc, 120))


# =============================================================================
# SECTION 11. REPORTING
# One self-contained HTML file (charts embedded, prints cleanly to PDF), plus
# JSON and CSV results. All input-derived text is HTML-escaped; every CSV
# goes through write_csv, which neutralizes spreadsheet formulas.
# =============================================================================

# Content-Security-Policy for the reports, as defense in depth behind the
# escaping: even if input-derived text ever slipped through unescaped, the
# browser would run no script, load nothing from the network and submit no
# form. The reports need only their own inline styles and data: images.
REPORT_CSP = ('<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; '
              'img-src data:; style-src \'unsafe-inline\'; form-action \'none\'; base-uri \'none\'">')

REPORT_CSS = """
:root { --ink:#1d2733; --muted:#5a6573; --rule:#d8dde3; --accent:#1f6f5c; --wash:#f3f5f7;
        --warn:#9a5b00; --bad:#b3352b; --good:#2f7d4f; }
* { box-sizing: border-box; }
html { background:#ffffff; }
body { margin:0; color:var(--ink); background:#ffffff;
       font-family: Charter, "Bitstream Charter", "Sitka Text", Cambria, Georgia, serif;
       font-size: 15px; line-height: 1.55; }
main { max-width: 980px; margin: 0 auto; padding: 32px 28px 64px; }
h1 { font-size: 30px; line-height: 1.15; margin: 0 0 6px; font-weight: 700; letter-spacing: -0.01em; }
h2 { font-size: 22px; margin: 44px 0 10px; padding-top: 14px; border-top: 2px solid var(--ink); }
h3 { font-size: 17px; margin: 28px 0 8px; }
h4 { font-size: 15px; margin: 18px 0 6px; color: var(--muted); }
p, li { max-width: 74ch; }
.meta { color: var(--muted); font-size: 14px; margin: 0 0 20px; }
.verdict { font-size: 21px; line-height: 1.4; margin: 18px 0 18px; max-width: 46ch; }
.verdict strong { color: var(--accent); }
.note { color: var(--muted); font-size: 14px; }
.warn { color: var(--warn); }
table { border-collapse: collapse; width: 100%; margin: 8px 0 14px; font-size: 12.5px;
        font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif; font-variant-numeric: tabular-nums; }
th, td { text-align: left; padding: 5px 8px; border-bottom: 1px solid var(--rule); vertical-align: top;
         overflow-wrap: break-word; }
table.wide { font-size: 11px; }
table.wide th, table.wide td { padding: 4px 5px; }
.sub { display: block; color: var(--muted); font-size: 10.5px; }
th { background: var(--wash); font-weight: 600; }
td.num, th.num { text-align: right; white-space: nowrap; }
tr.selected td { background: #eef6f3; }
.tablewrap { overflow-x: auto; }
figure { margin: 14px 0 22px; }
figure img { max-width: 100%; height: auto; border: 1px solid var(--rule); }
figcaption { color: var(--muted); font-size: 13px; margin-top: 4px; }
nav ul { list-style: none; padding: 0; font-size: 14px; }
nav li { display: inline-block; margin: 0 18px 4px 0; }
nav a, a { color: var(--accent); }
code { font-family: Consolas, "Courier New", monospace; font-size: 12.5px; background: var(--wash);
       padding: 0 3px; }
.pill { display: inline-block; padding: 0 6px; border-radius: 3px; font-size: 12px; white-space: nowrap;
        font-family: "Segoe UI", Arial, sans-serif; }
details { border: 1px solid var(--rule); border-radius: 4px; margin: 8px 0; padding: 4px 12px; }
details > summary { cursor: pointer; font-weight: 600; padding: 4px 0; }
.headline td.num { font-size: 13.5px; }
.headline th { white-space: normal; vertical-align: bottom; }
.headline th.num, .headline td.num { padding-left: 6px; padding-right: 6px; }
.cleaning th { white-space: normal; vertical-align: bottom; }
.cleaning th.num, .cleaning td.num { padding-left: 6px; padding-right: 6px; }
.nw { white-space: nowrap; }
th.group { text-align: center; border-bottom: 2px solid var(--rule); background: #ffffff; }
.sev-critical { background:#f6dcda; color:#7f1d16; } .sev-high { background:#fbe6cf; color:#7a4100; }
.sev-medium { background:#fdf3c8; color:#5f4b00; } .sev-low, .sev-none { background:#e2efe7; color:#1e5233; }
@media print {
  body { font-size: 11pt; }
  main { max-width: none; padding: 0; }
  h2.page { break-before: page; page-break-before: always; }
  figure, table, tr { break-inside: avoid; }
  h2, h3, h4 { break-after: avoid; page-break-after: avoid; }
  nav { display: none; }
  details:not([open]) > :not(summary) { display: none; }
  a { color: var(--ink); text-decoration: none; }
  .headline table { font-size: 8.5pt; }
  .headline td.num { font-size: 9pt; }
  .headline th, .headline td { padding-left: 4px; padding-right: 4px; }
  .cleaning table { font-size: 8.5pt; }
  .cleaning th, .cleaning td { padding-left: 4px; padding-right: 4px; }
}
@page { margin: 16mm 14mm; }
"""


class Html(str):
    """Marks a table cell that is already safe HTML (built from escaped parts)."""


def html_table(headers: Sequence[str], rows: Sequence[Sequence[Any]], numeric: Iterable[int] = (),
               highlight: Optional[int] = None, wide: bool = False,
               groups: Optional[Sequence[tuple[str, int]]] = None) -> str:
    """An HTML table; groups adds a first header row of (title, column span) pairs."""
    numeric = set(numeric)

    def cell(value: Any) -> str:
        return str(value) if isinstance(value, Html) else esc(value)

    def title(text: Any) -> str:
        # A header that wraps breaks at spaces only, never inside "False-positive".
        return re.sub(r"(\S+-\S+)", r'<span class="nw">\1</span>', esc(text))

    head = "".join(f'<th class="num">{title(h)}</th>' if i in numeric else f"<th>{title(h)}</th>"
                   for i, h in enumerate(headers))
    body = []
    for r, row in enumerate(rows):
        cells = "".join(f'<td class="num">{cell(v)}</td>' if i in numeric else f"<td>{cell(v)}</td>"
                        for i, v in enumerate(row))
        cls = ' class="selected"' if highlight is not None and r == highlight else ""
        body.append(f"<tr{cls}>{cells}</tr>")
    table_class = ' class="wide"' if wide else ""
    group_row = ""
    if groups:
        group_row = "<tr>" + "".join(
            f'<th class="group" colspan="{int(span)}">'
            + " + ".join(f'<span class="nw">{esc(part)}</span>' for part in str(name).split(" + ")) + "</th>"
            for name, span in groups) + "</tr>"
    return (f'<div class="tablewrap"><table{table_class}><thead>{group_row}<tr>{head}</tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table></div>')


def embed_image(path: Optional[str], caption: str) -> str:
    if not path or not Path(path).is_file():
        return ""
    data = base64.b64encode(Path(path).read_bytes()).decode("ascii")
    return (f'<figure><img src="data:image/png;base64,{data}" alt="{esc(caption)}">'
            f"<figcaption>{esc(caption)}</figcaption></figure>")


def severity_pill(category: str) -> str:
    severity = KNOWLEDGE_BASE.get(category, {}).get("severity", "medium")
    return f'<span class="pill sev-{esc(severity)}">{esc(severity)}</span>'


METRIC_TITLES = {"macro_f1": "macro-F1", "weighted_f1": "weighted F1", "accuracy": "accuracy"}


def metric_title() -> str:
    return METRIC_TITLES.get(str(SETTINGS["selection_metric"]), str(SETTINGS["selection_metric"]))


def _metric(mr: ModelResult, *keys: str) -> Any:
    node: Any = mr.test
    for key in keys:
        if not isinstance(node, dict):
            return None
        node = node.get(key)
    return node


def comparison_rows(result: GroupResult) -> list[dict[str, Any]]:
    """One row per model. Binary columns cover every model; multi-class
    columns are empty for the Isolation Forest, which only says benign or
    malicious. Multi-class scores average over the trained categories."""
    rows = []
    for name in list(SUPERVISED_MODELS) + list(REFERENCE_MODELS):
        mr = result.models.get(name)
        if mr is None:
            continue
        multiclass = bool(mr.test.get("multiclass")) if mr.test else False
        rows.append({
            "group": result.group.gid, "model": name, "model_title": MODEL_TITLES[name],
            "status": mr.status if mr.status != "ok" else ("selected" if name == result.selected else "ok"),
            "validation_" + str(SETTINGS["selection_metric"]): mr.val_score,
            "binary_accuracy": _metric(mr, "binary", "accuracy"),
            "binary_precision": _metric(mr, "binary", "precision"),
            "binary_recall_detection_rate": _metric(mr, "binary", "detection_rate"),
            "binary_f1": _metric(mr, "binary", "f1"),
            "false_positive_rate": _metric(mr, "binary", "false_positive_rate"),
            "binary_roc_auc": _metric(mr, "binary", "roc_auc"),
            "multiclass_accuracy": _metric(mr, "accuracy") if multiclass else None,
            "multiclass_macro_f1": _metric(mr, "macro_f1") if multiclass else None,
            "multiclass_weighted_f1": _metric(mr, "weighted_f1") if multiclass else None,
            "multiclass_macro_roc_auc": _metric(mr, "macro_roc_auc") if multiclass else None,
            "novel_attack_detection_rate": _metric(mr, "novel_attacks", "detection_rate"),
            "train_seconds": round(mr.train_seconds, 3), "train_rows": mr.train_rows,
            "throughput_rows_per_s": _metric(mr, "throughput_rps"),
            "note": mr.reason,
        })
    return rows


def test_set_comparison(result: GroupResult) -> str:
    """Which of Random Forest, the SVM and the neural network led on test-set
    detection, false-positive rate and ROC AUC. A model that flags no attacks
    is left out (it would "lead" accuracy and false-positive rate on mostly
    benign data). The Random Forest + Isolation Forest detector is reported
    separately."""
    contenders = [n for n in SUPERVISED_MODELS if result.models.get(n) and result.models[n].test
                  and (_metric(result.models[n], "binary", "detection_rate") or 0) > 0]
    skipped = [MODEL_TITLES[n] for n in SUPERVISED_MODELS if result.models.get(n) and result.models[n].test
               and n not in contenders]
    parts = []
    for title, keys, higher, style in (("detection rate", ("binary", "detection_rate"), True, "pct"),
                                       ("false-positive rate", ("binary", "false_positive_rate"), False, "pct2"),
                                       ("ROC AUC", ("binary", "roc_auc"), True, "num")):
        values = {n: _metric(result.models[n], *keys) for n in contenders}
        values = {n: float(v) for n, v in values.items() if isinstance(v, (int, float)) and math.isfinite(float(v))}
        if len(values) < 2:
            continue
        best = (max if higher else min)(values, key=lambda n: values[n])
        fmt = fmt_num if style == "num" else (lambda v, d=(2 if style == "pct2" else 1): fmt_pct(v, d))
        parts.append(f"{title}: {MODEL_TITLES[best]} ({', '.join(f'{MODEL_TITLES[n]} {fmt(v)}' for n, v in values.items())})")
    if not parts:
        return ""
    text = "Comparing Random Forest, the SVM and the neural network on the test set, the leaders were " + "; ".join(parts) + "."
    if skipped:
        text += f" Left out because they flagged no attacks: {', '.join(skipped)}."
    combo = result.models.get("rf_plus_iforest")
    if combo and combo.test:
        text += (f" Separately, Random Forest + Isolation Forest detected {fmt_pct(_metric(combo, 'binary', 'detection_rate'))} "
                 f"at a false-positive rate of {fmt_pct(_metric(combo, 'binary', 'false_positive_rate'), 2)}.")
    return text


def signal_note(result: GroupResult) -> str:
    """Plain-language warnings about what the metrics can and cannot show."""
    notes = []
    classes = result.group.classes
    if "benign" not in classes:
        notes.append("This group has no benign traffic, so detection rate and false-positive rate are not "
                     "meaningful here; compare the models by macro-F1 instead.")
    best = result.models.get(result.selected)
    if best and best.test and len(classes) >= 2:
        chance = 1.0 / len(classes)
        if best.test.get("macro_f1", 1.0) < chance + 0.05:
            notes.append(f"The best model's test macro-F1 ({best.test['macro_f1']:.3f}) is close to chance level "
                         f"({chance:.3f} for {len(classes)} classes): this dataset shows little or no learnable signal.")
    return " ".join(notes)


KNOWN_LIMITATIONS = [
    "Results come from recorded lab datasets, not live traffic; real networks will look different.",
    "Training classes are capped, so test sets without an official split are more balanced than real traffic; "
    "detection rate and false-positive rate are not affected, but precision and accuracy would be lower at "
    "real-world proportions.",
    "The alert threshold trades detection for false positives. It was chosen on training and validation data "
    "only, so test results can differ from the threshold-selection data; each dataset's section says where they "
    "do and why.",
    "The rule-based detector is a small hand-written stand-in for a signature IDS, not a tuned product.",
    "Prevention is simulated: the tool recommends alert or block actions and never changes a firewall.",
]


COMPARISON_ORDER = ("random_forest", "svm", "mlp", "rules", "isolation_forest", "rf_plus_iforest", "dummy")


def _dataset_metrics(result: GroupResult, name: str, dataset: str) -> Optional[dict[str, Any]]:
    mr = result.models.get(name)
    if not mr or not mr.test:
        return None
    return (mr.test.get("by_dataset") or {}).get(dataset)


def headline_rows(results: Sequence[GroupResult]) -> list[dict[str, Any]]:
    """One row per dataset: Random Forest on that dataset's own test records."""
    rows = []
    for r in results:
        rf = r.models.get("random_forest")
        if not r.selected or not rf or not rf.test:
            continue
        for dataset, m in sorted((rf.test.get("by_dataset") or {}).items()):
            b = m["binary"]
            combo = ((_dataset_metrics(r, "rf_plus_iforest", dataset) or {}).get("binary") or {})
            rows.append({"dataset": dataset, "group": r.group.gid, "rows": m["rows"], "accuracy": b["accuracy"],
                         "detection_rate": b["detection_rate"], "false_positive_rate": b["false_positive_rate"],
                         "precision": b["precision"], "f1": b["f1"], "threshold": rf_threshold_for(rf, dataset),
                         "rf_if_accuracy": combo.get("accuracy"), "rf_if_detection_rate": combo.get("detection_rate"),
                         "target": float(SETTINGS["detection_target"])})
    return rows


def default_threshold_note(results: Sequence[GroupResult]) -> str:
    """One sentence: the threshold predict uses when a file's dataset is unknown."""
    parts = []
    for r in results:
        rf = r.models.get("random_forest")
        t = r.threshold or {}
        if not r.selected or not rf or rf.extra.get("threshold") is None:
            continue
        datasets = sorted((t.get("datasets") or {}) or r.group.datasets)
        text = f"{rf.extra['threshold']:.2f} for {r.group.gid} ({', '.join(datasets)}"
        if len(datasets) > 1 and t.get("source"):
            text += f"; chosen on {t['source'].split(':')[0]}"
        parts.append(text + ")")
    if not parts:
        return ""
    joined = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]
    return ("When the predict command cannot tell which dataset a file comes from, it uses each schema group's "
            f"default threshold: {joined}. Add --dataset NAME to use one dataset's own threshold.")


def selection_fpr(result: GroupResult, dataset: str) -> Optional[float]:
    """False-positive rate at the chosen threshold on a dataset's own threshold-selection data."""
    entry = ((result.threshold or {}).get("datasets") or {}).get(dataset) or {}
    value = (entry.get("selection") or {}).get("false_positive_rate")
    return float(value) if isinstance(value, (int, float)) and math.isfinite(value) else None


def over_cap_clause(fpr: Optional[float], selection: Optional[float]) -> str:
    """', with a ... false-positive rate, above the cap' when a test rate passed the cap; else ''."""
    cap = float(SETTINGS["fpr_cap"])
    if fpr is None or not math.isfinite(fpr) or fpr <= cap:
        return ""
    text = f", with a {fmt_pct(fpr, 2)} false-positive rate, above the {cap:.0%} cap"
    if selection is not None and selection <= cap:
        text += " that held on its threshold-selection data"
    return text


def novel_sentence(items: Sequence[tuple[str, float, float]]) -> str:
    """The takeaway on never-seen attack types: (dataset, combined detector, Random Forest alone).

    The combined detector flags a record when either model does, using
    Random Forest's own thresholds, so it never detects less than Random
    Forest alone; a gain too small to show at one decimal is no visible gain.
    """
    parts, gains = [], 0
    for dataset, combined, alone in items:
        shown_combined, shown_alone = fmt_pct(combined), fmt_pct(alone)
        if shown_combined != shown_alone:
            gains += 1
            parts.append(f"{dataset} {shown_combined} versus {shown_alone}")
        else:
            parts.append(f"{dataset} {shown_combined} either way")
    if not parts:
        return ""
    if gains == len(parts):
        verb = "raised detection of attack types never seen in training"
    elif gains:
        verb = "raised detection of attack types never seen in training on some datasets but not all"
    else:
        verb = "made no visible difference to detection of attack types never seen in training"
    return f"Adding the Isolation Forest (Random Forest + Isolation Forest) {verb}: " + "; ".join(parts) + "."


def takeaways(results: Sequence[GroupResult], rows: Sequence[dict[str, Any]]) -> list[str]:
    """At most three plain sentences about the headline numbers."""
    out: list[str] = []
    target = float(SETTINGS["detection_target"])
    reached = [r for r in rows if r["detection_rate"] is not None and r["detection_rate"] >= target]
    missed = [r for r in rows if r not in reached]
    by_gid = {r.group.gid: r for r in results}

    def _detection(row: dict[str, Any], wrap: bool) -> str:
        clause = over_cap_clause(row.get("false_positive_rate"),
                                 selection_fpr(by_gid[row["group"]], row["dataset"]) if row["group"] in by_gid
                                 else None)
        return fmt_pct(row["detection_rate"]) + clause if not wrap else f"({fmt_pct(row['detection_rate'])}{clause})"

    text = f"Random Forest reached the {target:.0%} detection target on {len(reached)} of {len(rows)} datasets"
    if reached:
        listed = [f"{r['dataset']} {_detection(r, False)}" for r in reached]
        text += " (" + ("; " if any("," in item for item in listed) else ", ").join(listed) + ")"
    if missed:
        text += "; it fell short on " + ", ".join(f"{r['dataset']} {_detection(r, True)}" for r in missed)
        text += ", where the evidence in that dataset's section shows why"
    out.append(text + ".")
    lead, compared = 0, 0
    for r in results:
        for dataset in sorted(((r.models.get("random_forest").test or {}).get("by_dataset") or {})
                              if r.models.get("random_forest") else []):
            values = {n: (_dataset_metrics(r, n, dataset) or {}).get("binary", {}).get("detection_rate")
                      for n in SUPERVISED_MODELS}
            values = {n: v for n, v in values.items() if v}
            if len(values) >= 2 and "random_forest" in values:
                compared += 1
                lead += values["random_forest"] >= max(values.values())
    if compared:
        out.append(f"Among Random Forest, the SVM and the neural network (models that flagged no attacks left out), "
                   f"Random Forest had the highest detection rate on {lead} of {compared} datasets.")
    novel = []
    for r in results:
        for dataset in sorted(((r.models.get("random_forest").test or {}).get("by_dataset") or {})
                              if r.models.get("random_forest") else []):
            rf_n = ((_dataset_metrics(r, "random_forest", dataset) or {}).get("novel_attacks") or {})
            combo_n = ((_dataset_metrics(r, "rf_plus_iforest", dataset) or {}).get("novel_attacks") or {})
            if describes_novel(r, dataset) and combo_n.get("detection_rate") is not None:
                novel.append((dataset, combo_n["detection_rate"], rf_n["detection_rate"]))
    if novel:
        out.append(novel_sentence(novel))
    return out[:3]


def novel_rows(result: GroupResult, dataset: str, name: str = "random_forest") -> int:
    """Test attack records of never-seen types on one dataset (0 when unknown)."""
    novel = (_dataset_metrics(result, name, dataset) or {}).get("novel_attacks") or {}
    return int(novel.get("rows") or 0)


def describes_novel(result: GroupResult, dataset: str, name: str = "random_forest") -> bool:
    """True when a dataset's test file has enough never-seen attack records to describe."""
    return novel_rows(result, dataset, name) >= int(SETTINGS["novel_min_rows"])


def training_size_sentence(results: Sequence[GroupResult]) -> str:
    """Which rule set Random Forest's training size, per group."""
    rules: dict[str, list[str]] = {}
    for r in results:
        if r.selected and r.stop_rule:
            rules.setdefault(r.stop_rule, []).append(r.group.gid)
    if not rules:
        return ""
    if set(rules) <= {"row caps", "all available data"}:
        text = ("Random Forest trained on all of its training rows after the row caps in every group; its learning "
                "curve (appendix) is a report-only check.")
    else:
        text = ("Random Forest trained on all of its training rows after the row caps, except where the time budget "
                f"would have run out ({', '.join(rules.get('time budget', []))}); its learning curve (appendix) is a "
                "report-only check.")
    return text


def how_tested(run: dict[str, Any], results: Sequence[GroupResult]) -> str:
    """One paragraph: datasets, splits, preprocessing, threshold choice."""
    datasets = sorted({d for r in results if r.selected for d in r.group.datasets})
    official = sorted({d for r in results if r.selected for d, v in r.group.official.items() if v})
    pooled = [d for d in datasets if d not in official]
    by_dataset = {d: r for r in results if r.selected for d in r.group.datasets}
    parts = [f"Datasets: {', '.join(datasets)}; each is scored on its own test records."]
    if run.get("same_distribution"):
        parts.append("This is a same-distribution evaluation: official train/test files were ignored and every "
                     "dataset was split 80/20 at random into training and test records, stratified by class, so the "
                     "test attacks are the same types seen in training.")
    else:
        if official:
            text = (f"{', '.join(official)} "
                    + ("use their official test files" if len(official) > 1 else "uses its official test file")
                    + "; validation rows come from the official training data.")
            with_novel = [d for d in official if d in by_dataset and describes_novel(by_dataset[d], d)]
            without = [d for d in official if d not in with_novel]
            if with_novel:
                text += " " + "; ".join(
                    f"{d}'s test file includes attack types never seen in training "
                    f"({fmt_int(novel_rows(by_dataset[d], d))} records)" for d in with_novel) + "."
            if without:
                text += (f" {', '.join(without)} {'has' if len(without) == 1 else 'have'} no attack types in "
                         "the test file that training lacks (or too few records to describe).")
            parts.append(text)
        if pooled:
            parts.append(f"{', '.join(pooled)} {'was' if len(pooled) == 1 else 'were'} split 80/20 at random into "
                         "training and test records, stratified by class.")
    parts.append(f"In every dataset, {float(SETTINGS['split_validation_share']):.1%} of the training records were set "
                 "aside as validation data; every choice was made on the rest of the training records (the training "
                 "split) and on that validation data.")
    parts.append(f"The split happens before the per-class training caps (Random Forest "
                 f"{fmt_int(SETTINGS['rf_max_rows_per_class'])}, the SVM {fmt_int(SETTINGS['max_rows_per_class'])} and "
                 f"the neural network {fmt_int(MODEL_SETTINGS['mlp']['class_cap'])} rows per class), so for a large "
                 "class such as benign the training split can hold fewer rows than validation.")
    size = training_size_sentence(results)
    if size:
        parts.append(size)
    parts.append("Preprocessing removed exact duplicates from the training data (official test files stay whole, "
                 "as published), gave identical feature vectors with conflicting labels the label they carry most "
                 "often, dropped training records that repeat another dataset's test records, kept identifiers (IP "
                 "addresses, raw source-port numbers, timestamps) and label proxies out of the features, imputed "
                 "missing and infinite values with training medians, and one-hot encoded categories; the table below "
                 "gives the counts.")
    text = (f"Random Forest flags a record when its total attack probability reaches an alert threshold chosen "
            f"separately for each dataset: it starts at 0.5; if the false-positive rate there is already above "
            f"the {SETTINGS['fpr_cap']:.0%} cap, it is raised until the rate meets the cap, and otherwise it is "
            f"lowered only as far as needed to reach {SETTINGS['detection_target']:.0%} detection without passing "
            "the cap.")
    if official and not run.get("same_distribution"):
        text += (" Datasets with an official test file use their own held-out attack types (cross-validation folds "
                 "that hold out whole attack types, with each type weighted equally so a few very large types cannot "
                 "dominate) and count each benign training record as often as it occurred, as the test file does; "
                 "the others use their own validation data.")
    else:
        text += " Each dataset's threshold is chosen on its own validation data."
    parts.append(text)
    parts.append(final_models_sentence(results, official_split=bool(official) and not run.get("same_distribution")))
    return " ".join(p for p in parts if p)


def final_models_sentence(results: Sequence[GroupResult], official_split: bool) -> str:
    """What the final models were trained on, and when the test records were scored."""
    retrained: list[str] = []
    kept: list[str] = []
    for r in results:
        if not r.selected:
            continue
        for name in (r.final_training or {}).get("retrained", []):
            if name != "dummy" and name not in retrained:
                retrained.append(name)
        for name in (r.final_training or {}).get("kept_from_selection", []):
            if name != "dummy" and name not in kept:
                kept.append(name)
    if not retrained:
        return "The test records were scored once, at the end."
    names = {"random_forest": "Random Forest", "isolation_forest": "the Isolation Forest",
             "mlp": "the neural network", "svm": "the linear SVM"}
    order = [n for n in COMPARISON_ORDER if n in retrained]
    text = (f"Once every choice was made, {_join_and([names.get(n, MODEL_TITLES[n]) for n in order])} "
            f"{'was' if len(order) == 1 else 'were'} retrained on training plus validation data"
            + (" (for a dataset with an official test file, its whole official training file after the row caps)"
               if official_split else "")
            + ", keeping the features, settings, alert thresholds and stopping points chosen before; then the test "
              "records were scored once.")
    if kept:
        held = [names.get(n, MODEL_TITLES[n]) for n in COMPARISON_ORDER if n in kept]
        verb = "keeps" if len(held) == 1 else "keep"
        text += (f" {_join_and(held)[0].upper() + _join_and(held)[1:]} {verb} the model fit during selection, on the "
                 "training split only: fitting it a second time would push a full run past the time budget.")
    return text


STANDARDIZATION_NOTE = (
    "Column names are standardized by trimming, lowercasing and turning punctuation into underscores, then mapping "
    "known aliases to one name (Destination Port, Dst Port and dport all become dst_port), so every dataset reaches "
    "the models in the same format; numeric features become numbers with infinite values treated as missing and "
    "filled with the training median, categorical features are one-hot encoded (with missing values as their own "
    "category), and the SVM and neural network also get a signed log transform and standard scaling (Random Forest "
    "needs no scaling).")


def cleaning_table(results: Sequence[GroupResult]) -> str:
    """The report's data-cleaning table: one row per dataset."""
    rows = []
    for r in results:
        group = r.group
        dataset_of = {spec.source.display: spec.dataset for spec in group.specs}
        # Original columns only: derived features that cross-validation turned
        # down were never columns of the dataset (the appendix lists them).
        shared = {c.strip() for d in group.training_drops for c in str(d["column"]).split(",")
                  if c.strip() and not derived_parts(c.strip())[0]}
        for dataset in group.datasets:
            tally = group.cleaning.get(str(dataset), Counter())
            if not tally.get("rows"):
                continue
            dropped = set(shared)
            for spec in group.specs:
                if spec.dataset == dataset:
                    dropped |= {d["column"] for d in spec.dropped}
            labels = [x for x in group.label_table if any(dataset_of.get(f) == dataset for f in x["files"])]
            categories = {x["category"] for x in labels}
            rows.append([dataset, fmt_int(tally["rows"]), fmt_int(tally["duplicates"]),
                         fmt_int(tally["records"]) + (f" ({fmt_int(tally['ties'])} tied)" if tally.get("ties") else ""),
                         fmt_int(tally["leakage"]), fmt_int(tally["missing"]), fmt_int(len(dropped)),
                         f"{len(labels)} to {len(categories)} {'category' if len(categories) == 1 else 'categories'}"])
    if not rows:
        return ""
    return '<div class="cleaning">' + html_table(
        ["Dataset", "Rows read", "Exact duplicates removed", "Conflicting records resolved",
         "Removed by the leakage guard", "Missing or infinite values filled", "Columns dropped",
         "Raw labels mapped"], rows, numeric=set(range(1, 7)), wide=True) + "</div>"


OFFICIAL_TEST_NOTE = (
    "Both are kept on purpose. Official test files are scored as published, so results stay comparable with other "
    "work, and a repeated test record is scored each time it occurs. Training rows whose model features match a "
    "record of the dataset's own test file are part of that published benchmark and stay in its training data; "
    "training rows that match another dataset's test records are removed by the leakage guard. Percentages are of "
    "the test file's records and of the dataset's training rows (training plus validation data, after cleaning).")


def official_test_table(results: Sequence[GroupResult]) -> str:
    """What each official test file keeps as published (shown under the data-cleaning table)."""
    rows = []
    for r in results:
        for dataset in r.group.datasets:
            tally = r.group.cleaning.get(str(dataset), Counter())
            if not r.group.official.get(dataset) or not tally.get("test_rows"):
                continue
            tests, repeats = int(tally["test_rows"]), int(tally["test_repeats"])
            trains, overlap = int(tally["training_rows"]), int(tally["training_rows_in_own_test"])
            share = f" ({overlap / trains:.1%})" if trains else ""
            rows.append([dataset, fmt_int(tests), f"{fmt_int(repeats)} ({repeats / tests:.1%})", fmt_int(trains),
                         fmt_int(overlap) + share])
    if not rows:
        return ""
    return html_table(["Dataset", "Test records", "Repeated records within the test file", "Training rows",
                       "Training rows that also appear in the test file"], rows, numeric={1, 2, 3, 4})


def _comparison_table(r: GroupResult, dataset: str) -> str:
    rows, highlight = [], None
    for name in COMPARISON_ORDER:
        m = _dataset_metrics(r, name, dataset)
        if m is None:
            continue
        b = m["binary"]
        if name == "random_forest":
            highlight = len(rows)
        operating = rf_threshold_for(r.models.get(name), dataset) if name == "random_forest" else None
        title = MODEL_TITLES[name] + (f" (threshold {operating:.2f})" if operating is not None else "")
        rows.append([title, fmt_num(b["accuracy"]), fmt_num(b["precision"]), fmt_pct(b["detection_rate"]),
                     fmt_num(b["f1"]), fmt_pct(b["false_positive_rate"], 2), fmt_num(b["roc_auc"])])
    return html_table(["Model", "Accuracy", "Precision", "Detection rate", "F1-score", "False-positive rate",
                       "ROC AUC"], rows, numeric=set(range(1, 7)), highlight=highlight)


def _report_table(m: dict[str, Any]) -> str:
    rows = []
    for label in m.get("labels", []) + ["macro avg", "weighted avg"]:
        entry = (m.get("classification_report") or {}).get(label)
        if isinstance(entry, dict):
            rows.append([label, fmt_num(entry["precision"]), fmt_num(entry["recall"]), fmt_num(entry["f1-score"]),
                         fmt_int(entry["support"])])
    return html_table(["Class", "Precision", "Recall", "F1-score", "Support"], rows, numeric={1, 2, 3, 4})


def _dataset_notes(r: GroupResult, dataset: str) -> str:
    """A few sentences: never-seen attack types, why a missed target was missed, and a test
    false-positive rate above the cap."""
    rf = _dataset_metrics(r, "random_forest", dataset) or {}
    combo = _dataset_metrics(r, "rf_plus_iforest", dataset) or {}
    binary = rf.get("binary") or {}
    attacks = (binary.get("tp") or 0) + (binary.get("fn") or 0)
    target, cap = float(SETTINGS["detection_target"]), float(SETTINGS["fpr_cap"])
    notes = []
    novel, combo_novel = rf.get("novel_attacks") or {}, combo.get("novel_attacks") or {}
    enough_novel = describes_novel(r, dataset)
    if enough_novel and attacks:
        detected_novel = sum(v["detected"] for v in novel["labels"].values())
        known_rows = attacks - novel["rows"]
        known = (binary["tp"] - detected_novel) / known_rows if known_rows else None
        text = (f"{novel['rows'] / attacks:.1%} of these test attacks ({fmt_int(novel['rows'])} records) belong to "
                f"attack types never seen in training; Random Forest detected {fmt_pct(novel['detection_rate'])} of them")
        if combo_novel.get("detection_rate") is not None:
            text += f" (Random Forest + Isolation Forest {fmt_pct(combo_novel['detection_rate'])})"
        if known is not None:
            text += f", against {fmt_pct(known)} of attacks of known types"
        notes.append(text + ".")
    detection = binary.get("detection_rate")
    t = ((r.threshold or {}).get("datasets") or {}).get(dataset) or r.threshold or {}
    official = bool(r.group.official.get(dataset))
    if detection is not None and detection < target and t:
        evidence = (r.threshold or {}).get("cv_evidence") or {}
        if not official and evidence.get("roc_auc") is not None:
            notes.append(f"The {target:.0%} target was not reached: cross-validated on the training split, Random "
                         f"Forest's ROC AUC is {evidence['roc_auc']:.3f} and {target:.0%} detection would require "
                         f"flagging {fmt_pct(evidence.get('fpr_needed'))} of benign records, so the threshold stopped "
                         f"at the {cap:.0%} false-positive cap.")
        elif enough_novel and t.get("target_reached"):
            notes.append(f"That gap is why the {target:.0%} target was not reached here although the threshold reached "
                         f"it on this dataset's own held-out attack types (each type weighted equally); the appendix "
                         f"shows the full threshold trade-off.")
        elif enough_novel and t.get("fpr_needed_for_target") is not None:
            notes.append(f"The {target:.0%} target was not reachable on this dataset's own held-out attack types "
                         f"either: there, {target:.0%} detection (each type weighted equally) would require flagging "
                         f"{fmt_pct(t['fpr_needed_for_target'])} of benign records, so the threshold stopped at the "
                         f"{cap:.0%} false-positive cap.")
        else:
            notes.append(f"The {target:.0%} target was not reached; the appendix shows the threshold trade-off.")
    notes = notes[:2]
    raised = t.get("raised") if isinstance(t, dict) else None
    if raised:
        notes.append(f"The threshold was raised above 0.5 because the false-positive rate on the threshold-selection "
                     f"data was {fmt_pct(raised['from']['false_positive_rate'], 2)} there, above the {cap:.0%} cap; "
                     f"at {t['threshold']:.2f} it is {fmt_pct(t['selection']['false_positive_rate'], 2)}, which cost "
                     f"{100 * raised['detection_cost']:.1f} points of detection on that data "
                     f"({fmt_pct(raised['from']['detection_rate'])} to {fmt_pct(t['selection']['detection_rate'])}).")
    fpr, selection = binary.get("false_positive_rate"), selection_fpr(r, dataset)
    if over_cap_clause(fpr, selection):
        text = f"The false-positive rate on these test records is {fmt_pct(fpr, 2)}, above the {cap:.0%} cap"
        if selection is not None and selection <= cap:
            text += f"; on the threshold-selection data the same threshold flagged {fmt_pct(selection, 2)} of benign records"
            if official:
                text += (", so the official test file's benign records look more attack-like to the model than the "
                         "training file's did")
        elif selection is not None:
            text += f" (it was {fmt_pct(selection, 2)} on the threshold-selection data too)"
        notes.append(text + ".")
    return " ".join(notes)


def fp_sources_note(result: GroupResult, dataset: str) -> str:
    """Where a dataset's false positives come from, in a few sentences (see false_positive_sources)."""
    e = (result.fp_sources or {}).get(dataset)
    if not e or not e.get("false_positives"):
        return ""
    n = e["false_positives"]

    def part(key: str) -> str:
        return f"{fmt_int(e[key])} ({e[key] / n:.1%})"

    text = (f"Where the {fmt_int(n)} false positives on the test file come from: {part('match_training_record')} "
            f"exactly match a record of the training file ({fmt_int(e['attack_label_in_training'])} of them carry "
            "an attack label there)")
    if e.get("match_guard_removed"):
        text += f", {part('match_guard_removed')} match a training record the leakage guard removed"
    text += (f", {part('repeat_in_test')} repeat within the test file, and {part('neither')} do neither: benign "
             "records unlike any in the training file.")
    auc = e.get("shift_roc_auc")
    if auc is not None and auc >= 0.7:
        text += (f" A classifier tells the training file's benign records from the test file's with ROC AUC "
                 f"{auc:.2f} (0.5 would mean they look alike), so this test file's normal traffic differs from the "
                 "training file's, which no check on the training data alone can warn about.")
    elif auc is not None:
        text += (f" The training and test files' benign records look much alike to a classifier (ROC AUC {auc:.2f}; "
                 "0.5 would mean they look identical).")
    return text


def _details(title: str, body: str) -> str:
    return f"<details><summary>{esc(title)}</summary>{body}</details>" if body else ""


def write_train_report(run: dict[str, Any], results: Sequence[GroupResult], path: Path) -> Path:
    """The main HTML report, built around the results the project requires."""
    same = bool(run.get("same_distribution"))
    trained = [r for r in results if r.selected]
    title = "Machine-learning intrusion detection: results" + (" (same-distribution evaluation)" if same else "")
    parts: list[str] = [f"<h1>{esc(title)}</h1>",
                        f'<p class="meta">Run {esc(run["run_id"])}, {esc(run["started"])}. Tool version '
                        f"{esc(__version__)}. Random seed {RANDOM_SEED}.</p>"]

    # a. Headline results.
    parts.append('<h2 class="first">Headline results</h2>')
    if same:
        parts.append('<p class="warn">Same-distribution evaluation: official train/test files were ignored and each '
                     "dataset was split at random, so test attacks are the same types seen in training. Keep these "
                     "results separate from official-split results.</p>")
    rows = headline_rows(results)
    parts.append("<p>Random Forest, alone and combined with the Isolation Forest, scored on each dataset's own test "
                 "records (benign versus malicious). Each dataset has its own alert threshold.</p>")
    parts.append('<div class="headline">' + html_table(
        ["Dataset", "Test records", "Accuracy", "Detection rate", "False-positive rate", "Precision", "F1-score",
         "Alert threshold", "Accuracy", "Detection rate"],
        [[x["dataset"], fmt_int(x["rows"]), fmt_num(x["accuracy"]), fmt_pct(x["detection_rate"]),
          fmt_pct(x["false_positive_rate"], 2), fmt_num(x["precision"]), fmt_num(x["f1"]),
          fmt_num(x["threshold"], 2) if x["threshold"] is not None else "n/a",
          fmt_num(x.get("rf_if_accuracy")), fmt_pct(x.get("rf_if_detection_rate"))] for x in rows],
        numeric=set(range(1, 10)), groups=[("", 2), ("Random Forest", 6), ("Random Forest + Isolation Forest", 2)])
        + "</div>")
    parts.append('<p class="note">Detection rate is the share of attack records the model flags (recall); the '
                 "false-positive rate is the share of benign records it flags. Random Forest + Isolation Forest flags "
                 "a record when either one does.</p>")
    note = default_threshold_note(results)
    if note:
        parts.append(f'<p class="note">{esc(note)}</p>')
    for sentence in takeaways(results, rows):
        parts.append(f"<p>{esc(sentence)}</p>")
    trend = run.get("trend") or {}
    if trend.get("chart"):
        parts.append(embed_image(trend["chart"], trend.get("note", "")))
    elif trend.get("note"):
        parts.append(f'<p class="note">{esc(trend["note"])}</p>')
    for r in results:
        if r.group.skip_reason:
            parts.append(f'<p class="warn">{esc(", ".join(r.group.datasets))}: not trained ({esc(r.group.skip_reason)}).</p>')
        if r.warnings:
            parts.append(f'<p class="warn">Training warnings ({esc(r.group.gid)}): {esc(" ".join(r.warnings))}</p>')

    # b. How it was tested.
    parts.append("<h2>How it was tested</h2>")
    parts.append(f"<p>{esc(how_tested(run, results))}</p>")
    table = cleaning_table(results)
    if table:
        parts.append("<h3>Data cleaning and standardization</h3>" + table)
        kept = official_test_table(results)
        if kept:
            parts.append("<p>What the official test files keep, as published:</p>" + kept)
            parts.append(f'<p class="note">{esc(OFFICIAL_TEST_NOTE)}</p>')
        parts.append(f'<p class="note">{esc(STANDARDIZATION_NOTE)} The appendix lists every dropped column and every '
                     "label mapping.</p>")

    # c. One section per dataset.
    for r in trained:
        rf = r.models.get("random_forest")
        for dataset in sorted((rf.test.get("by_dataset") or {}) if rf and rf.test else []):
            m = rf.test["by_dataset"][dataset]
            benign = m["binary"]["tn"] + m["binary"]["fp"]
            attacks = m["binary"]["tp"] + m["binary"]["fn"]
            parts.append(f'<h2 class="page" id="d-{esc(sanitize_id(dataset))}">{esc(dataset)}</h2>')
            parts.append(f"<p>{fmt_int(m['rows'])} test records ({fmt_int(benign)} benign, {fmt_int(attacks)} attacks) "
                         f"from {esc(', '.join(m['files']))}.</p>")
            parts.append(_comparison_table(r, dataset))
            parts.append(embed_image(r.charts.get(f"{dataset}:confusion_rf"),
                                     "Random Forest confusion matrix: counts (left, color on a log scale) and row-normalized (right)."))
            parts.append("<h3>Random Forest classification report</h3>")
            parts.append(_report_table(m))
            parts.append(embed_image(r.charts.get(f"{dataset}:roc"),
                                     "ROC curves for every model on this dataset; the dot is Random Forest at its alert threshold."))
            notes = _dataset_notes(r, dataset)
            if notes:
                parts.append(f'<p class="note">{esc(notes)}</p>')
            sources = fp_sources_note(r, dataset)
            if sources:
                parts.append(f'<p class="note">{esc(sources)}</p>')
            if not r.rules_used:
                parts.append('<p class="note">Rule-based detector: none of the tool\'s signature rules can run on this '
                             "dataset, because it lacks the columns they use, so the table has no rule-based row.</p>")

    # d. Recommended responses (once).
    categories = [c for c in list(CATEGORIES) + [BINARY_MALICIOUS]
                  if any(c in r.group.classes for r in trained) and c in KNOWLEDGE_BASE]
    parts.append('<h2 class="page">Recommended responses</h2>')
    kb_rows = "".join(f"<tr><td>{esc(c)}</td><td>{severity_pill(c)}</td><td>{esc(KNOWLEDGE_BASE[c]['description'])}</td>"
                      f"<td>{esc(KNOWLEDGE_BASE[c]['response'])}</td></tr>" for c in categories)
    parts.append('<div class="tablewrap"><table><thead><tr><th>Category</th><th>Severity</th><th>What it is</th>'
                 f"<th>Recommended response</th></tr></thead><tbody>{kb_rows}</tbody></table></div>")

    # e. Known limitations.
    parts.append("<h2>Known limitations</h2><ul>" + "".join(f"<li>{esc(x)}</li>" for x in KNOWN_LIMITATIONS) + "</ul>")

    # f. Appendix: everything else, collapsed (and closed when printed).
    parts.append('<h2 class="page">Appendix</h2>')
    parts.append('<p class="note">Each section below is collapsed; click a title to open it. Closed sections stay '
                 "closed when printed.</p>")
    for r in trained:
        rf = r.models.get("random_forest")
        datasets = sorted((rf.test.get("by_dataset") or {}) if rf and rf.test else [])
        for dataset in datasets:
            body = embed_image(r.charts.get(f"{dataset}:confusion_others"), "Row-normalized confusion matrices.")
            for name in COMPARISON_ORDER[1:]:
                m = _dataset_metrics(r, name, dataset)
                if m and m.get("classification_report"):
                    kind = "attack categories" if m.get("multiclass") else "benign versus malicious"
                    body += f"<h4>{esc(MODEL_TITLES[name])} ({kind})</h4>" + _report_table(m)
            parts.append(_details(f"{dataset}: other models' confusion matrices and classification reports", body))
            parts.append(_details(f"{dataset}: precision-recall curves",
                                  embed_image(r.charts.get(f"{dataset}:pr"), "Precision-recall curves; the dot is Random Forest at its alert threshold.")))
            m = _dataset_metrics(r, "random_forest", dataset) or {}
            entry = ((r.threshold or {}).get("datasets") or {}).get(dataset) or r.threshold
            if m.get("threshold_table") and entry:
                operating = m.get("threshold", entry["threshold"])
                selection = {round(x["threshold"], 2): x for x in entry.get("table", [])}
                trows, highlight = [], None
                for i, x in enumerate(m["threshold_table"]):
                    sel = selection.get(round(x["threshold"], 2), {})
                    if abs(x["threshold"] - operating) < 1e-9:
                        highlight = i
                    trows.append([f"{x['threshold']:.2f}" + (" (operating)" if abs(x["threshold"] - operating) < 1e-9 else ""),
                                  fmt_pct(sel.get("detection_rate")), fmt_pct(sel.get("false_positive_rate"), 2),
                                  fmt_num(sel.get("accuracy")), fmt_pct(x["detection_rate"]),
                                  fmt_pct(x["false_positive_rate"], 2), fmt_num(x["accuracy"])])
                weighting = (" Selection detection weights each attack type equally; selection accuracy counts "
                             "records." if entry.get("weighting") == "each attack type weighted equally" else "")
                if entry.get("benign_weighting"):
                    weighting += (" The selection false-positive rate and accuracy count each benign record as often "
                                  "as it occurred in the training file, the way the test file counts its repeated "
                                  "records.")
                body = (f"<p>Threshold {operating:.2f}: {esc(entry['reason'])}. Chosen on "
                        f"{esc(entry['source'])}.{esc(weighting)} The test columns are shown for reference only; they "
                        "were not used to choose the threshold.</p>")
                body += html_table(["Threshold", "Selection: detection", "Selection: false-positive rate",
                                    "Selection: accuracy", "Test: detection", "Test: false-positive rate",
                                    "Test: accuracy"], trows, numeric=set(range(1, 7)), highlight=highlight, wide=True)
                parts.append(_details(f"{dataset}: Random Forest threshold trade-off", body))
        gid = r.group.gid
        body = embed_image(r.charts.get("importance"), "Impurity-based importance of the final Random Forest, and "
                           "permutation importance measured on validation rows with the model fit during selection, "
                           "before the final retraining.")
        impurity = r.importances.get("impurity") or {}
        permutation = r.importances.get("permutation") or {}
        top = sorted(impurity.items(), key=lambda kv: -kv[1])[:10]
        if top:
            body += html_table(["Feature", "Impurity importance", "Permutation importance"],
                               [[k, fmt_num(v, 4), fmt_num(permutation.get(k), 4)] for k, v in top], numeric={1, 2})
        parts.append(_details(f"Feature importance ({gid})", body))
        body = (f"<p>Training data was settled by <strong>{esc(r.stop_rule)}</strong>: {esc(r.stop_detail)}.</p>"
                "<p>How each model's training rows were chosen:</p><ul>"
                + "".join(f"<li>{esc(MODEL_TITLES[n])}: {esc(v)}.</li>" for n, v in r.training_rows.items()) + "</ul>")
        if r.learning_curve:
            body += html_table(["Fraction", "Rows", f"Validation {metric_title()}", "Seconds"],
                               [[f"{x['fraction']:.0%}", fmt_int(x["rows"]), fmt_num(x["val_score"], 4),
                                 f"{x['seconds']:.1f}"] for x in r.learning_curve], numeric={1, 2, 3})
        body += embed_image(r.charts.get("learning_curve"), "Random Forest learning curve.")
        if r.mlp_stop:
            body += f"<p>Neural network: {esc(r.mlp_stop)}.</p>"
        body += embed_image(r.charts.get("mlp_history"), "Neural network validation score and training loss per epoch.")
        parts.append(_details(f"Learning curve, stopping rule and training rows ({gid})", body))
        if r.group.family_selection:
            body = ("<p>Derived feature families were kept only if they raised the cross-validated ROC AUC on the "
                    f"training split by at least {SETTINGS['family_min_gain']}.</p>")
            body += html_table(["Feature family", "ROC AUC without", "ROC AUC with", "Kept"],
                               [[x["family"], fmt_num(x["auc_without"]), fmt_num(x["auc_with"]),
                                 "yes" if x["kept"] else "no"] for x in r.group.family_selection], numeric={1, 2})
            parts.append(_details(f"Derived feature selection ({gid})", body))
        if r.cross_dataset:
            parts.append(_details(f"Cross-dataset results ({gid})", html_table(
                ["Trained on", "Tested on", "Train rows", "Test rows", "Macro-F1", "Accuracy", "Detection rate",
                 "False-positive rate"],
                [[c["train_dataset"], c["test_dataset"], fmt_int(c["train_rows"]), fmt_int(c["test_rows"]),
                  fmt_num(c["macro_f1"]), fmt_num(c["accuracy"]), fmt_pct(c["detection_rate"]),
                  fmt_pct(c["false_positive_rate"], 2)] for c in r.cross_dataset], numeric=set(range(2, 8)), wide=True)))
        parts.append(_details(f"Label mapping ({gid})", html_table(
            ["Raw label", "Normalized", "Category", "Mapped by", "Rows"],
            [[x["example"], x["label"], x["category"], x["how"], fmt_int(x["rows"])] for x in r.group.label_table[:80]],
            numeric={4})))
        drops = [[d["column"], d["reason"], "training data"] for d in r.training_drops]
        seen: set[tuple[str, str]] = set()
        for spec in r.group.specs:
            for d in spec.dropped:
                if (d["column"], d["reason"]) not in seen:
                    seen.add((d["column"], d["reason"]))
                    drops.append([d["column"], d["reason"], "ingestion"])
        for file_name, extra in r.group.not_shared.items():
            for column in extra:
                drops.append([column, "not present in every file of this group", file_name])
        parts.append(_details(f"Dropped columns ({gid})", html_table(["Column", "Reason", "Where decided"], drops)))
    file_rows = [[Html(f'{esc(f["file"])}<span class="sub">dataset: {esc(f["dataset"])}</span>'),
                  " / ".join(x for x in (f.get("role", ""), f.get("group", "")) if x),
                  fmt_int(f.get("rows")) if f.get("rows") is not None else "",
                  Html(esc(f.get("status", "")) + (f'<span class="sub">{esc(f["reason"])}</span>' if f.get("reason") else ""))]
                 for f in run["files"]]
    parts.append(_details("Files used and not used", html_table(["File", "Role / group", "Rows read", "Status"],
                                                                 file_rows, numeric={2}, wide=True)
                          + (html_table(["File", "Reason"], [[x["file"], x["reason"]] for x in run["skipped"]])
                             if run["skipped"] else "")))
    if trend.get("rows"):
        parts.append(_details("Accuracy trend data (Random Forest, official-split runs)", html_table(
            ["Run", "Version", "Started", "Dataset", "Accuracy", "Detection rate"],
            [[x["run"], x["version"], x["started"].replace("T", " "), x["dataset"], fmt_pct(x["accuracy"]),
              fmt_pct(x["detection_rate"])] for x in trend["rows"]], numeric={4, 5}, wide=True)))
    settings_rows = [[k, json.dumps(to_jsonable(v))] for k, v in SETTINGS.items()]
    parts.append(_details("Settings and versions", f"<p>Command: <code>{esc(run['command'])}</code></p>"
                          + html_table(["Library", "Version"], [[k, v] for k, v in run["versions"].items()])
                          + html_table(["Setting", "Value"], settings_rows)
                          + '<p class="note">The full settings, schema mappings, label taxonomy and detection rules '
                            "are saved in run_config.json next to this report.</p>"))
    document = (f'<!doctype html><html lang="en"><head><meta charset="utf-8">{REPORT_CSP}'
                f'<meta name="viewport" content="width=device-width, initial-scale=1">'
                f"<title>{esc(title)}</title><style>{REPORT_CSS}</style></head><body><main>"
                + "\n".join(p for p in parts if p) + "</main></body></html>\n")
    return safe_write_text(path, document)


def metrics_payload(results: Sequence[GroupResult]) -> dict[str, Any]:
    """Everything numeric from a run, without the bulky curve points."""
    groups: dict[str, Any] = {}
    for r in results:
        group = r.group
        entry: dict[str, Any] = {
            "datasets": group.datasets, "label_mode": group.label_mode, "classes": group.classes,
            "skip_reason": group.skip_reason, "official_split": group.official,
            "rare_classes": group.rare, "leakage": group.leakage, "split_sizes": group.split_sizes,
            "duplicates_across_files": group.duplicates_across_files,
            "cleaning": {d: dict(t) for d, t in group.cleaning.items()},
        }
        if r.selected:
            entry.update({
                "features": r.features, "selected_model": r.selected, "random_forest_won": r.rf_won,
                "random_forest_margin": r.rf_margin, "runner_up": r.runner_up,
                "stop_rule": r.stop_rule, "stop_detail": r.stop_detail, "chosen_fraction": r.chosen_fraction,
                "learning_curve": r.learning_curve, "mlp_stop": r.mlp_stop, "mlp_history": r.mlp_history,
                "importances": r.importances, "cross_dataset": r.cross_dataset,
                "split_counts": r.split_counts.to_dict(orient="records") if r.split_counts is not None else [],
                "dropped_columns_training": r.training_drops,
                "unmapped_labels": [row for row in group.label_table if row["how"] == "unmapped"],
                "label_table": group.label_table, "rules_used": r.rules_used, "budget_events": r.budget_events,
                "alert_threshold": r.threshold, "training_rows": r.training_rows, "final_training": r.final_training,
                "feature_family_selection": group.family_selection, "false_positive_sources": r.fp_sources,
                "models": {name: {"status": mr.status, "note": mr.reason, "params": mr.params,
                                  "validation_score": mr.val_score, "train_seconds": mr.train_seconds,
                                  "train_rows": mr.train_rows, "tuning": mr.tuning, "extra": mr.extra,
                                  "test": mr.test} for name, mr in r.models.items()},
            })
        groups[group.gid] = entry
    return groups


def metrics_long_rows(results: Sequence[GroupResult]) -> pd.DataFrame:
    rows = []
    for r in results:
        for name, mr in r.models.items():
            if not mr.test:
                continue
            flat = {"accuracy": mr.test.get("accuracy"), "macro_f1": mr.test.get("macro_f1"),
                    "weighted_f1": mr.test.get("weighted_f1"), "macro_precision": mr.test.get("macro_precision"),
                    "macro_recall": mr.test.get("macro_recall"), "macro_roc_auc": mr.test.get("macro_roc_auc"),
                    "throughput_rows_per_s": mr.test.get("throughput_rps")}
            for key, value in (mr.test.get("binary") or {}).items():
                flat[f"binary_{key}"] = value
            for label in mr.test.get("labels", []):
                entry = mr.test["classification_report"].get(label, {})
                for stat in ("precision", "recall", "f1-score", "support"):
                    flat[f"{label}_{stat.replace('-score', '')}"] = entry.get(stat)
            for metric_name, value in flat.items():
                rows.append({"group": r.group.gid, "model": name, "split": "test", "metric": metric_name,
                             "value": to_jsonable(value)})
            rows.append({"group": r.group.gid, "model": name, "split": "validation",
                         "metric": str(SETTINGS["selection_metric"]), "value": to_jsonable(mr.val_score)})
    return pd.DataFrame(rows, columns=["group", "model", "split", "metric", "value"])


# =============================================================================
# SECTION 12. SAVING AND LOADING MODELS SAFELY
# Loading a pickle or joblib file can run arbitrary code. Models are saved
# with skops instead, which rebuilds only types on an allowlist. On top of
# that, every model file's SHA-256 is recorded at save time and checked before
# loading, and models load only from this tool's own models folder.
# =============================================================================

_MODEL_FILE_RE = re.compile(r"^[a-z_]{1,40}\.skops$")
_SHA_RE = re.compile(r"^[0-9a-f]{64}$")


def _skops() -> Any:
    try:
        import skops
        import skops.io as sio
    except ImportError:
        raise IDSError("The skops package is needed to save and load models safely.",
                       "Install it with: pip install skops==0.16.0 (the notebook's setup cell does this).")
    version = getattr(skops, "__version__", "0")
    if not version_at_least(version, MIN_SAFE_VERSIONS["skops"]):
        raise SecurityLimitError(
            f"skops {shown(version, 20)} has known flaws that let a crafted model file run code "
            "(CVE-2025-54412, CVE-2025-54413, CVE-2025-54886); models are saved and loaded only with skops "
            f"{MIN_SAFE_VERSIONS['skops']} or newer.",
            "Install the tested version with: pip install skops==0.16.0")
    return sio


def check_model_archive(data: bytes, name: str) -> None:
    """Size checks on a .skops file (a zip archive) before skops opens it.

    skops reads a model's arrays and its schema.json out of the zip, so a
    small file whose members claim gigabytes (or whose compression ratio is
    extreme) would fill memory while loading. This tool saves models
    uncompressed, so real model files pass with a wide margin.
    """
    limits = SECURITY_LIMITS
    buffer = io.BytesIO(data)
    check_zip_directory(buffer, name, limits["max_model_members"])
    with zipfile.ZipFile(buffer) as archive:
        infos = archive.infolist()
        if len(infos) > limits["max_model_members"]:
            raise SecurityLimitError(f"Model file {shown(name)} has {len(infos)} members.")
        declared = sum(max(0, info.file_size) for info in infos)
        if declared > limits["max_model_bytes"]:
            raise SecurityLimitError(f"Model file {shown(name)} would expand to {declared / 1024 ** 3:.1f} GB "
                                     f"(limit {limits['max_model_bytes'] / 1024 ** 3:.0f} GB).")
        for info in infos:
            if (info.file_size > limits["ratio_check_after_bytes"]
                    and info.file_size > limits["max_compression_ratio"] * max(1, info.compress_size)):
                raise SecurityLimitError(f"Model file {shown(name)} has a member with a compression ratio above "
                                         f"{limits['max_compression_ratio']}:1 (possible decompression bomb).")


def check_model_types(data: bytes) -> list[str]:
    """Return the types skops would need; refuse anything off the allowlist."""
    sio = _skops()
    needed = [str(t) for t in sio.get_untrusted_types(data=data)]
    unexpected = sorted(set(needed) - set(TRUSTED_MODEL_TYPES))
    if unexpected:
        raise SecurityLimitError(
            "Model file needs types outside the trusted list: " + ", ".join(shown(u, 80) for u in unexpected[:5]),
            "Only add a type to TRUSTED_MODEL_TYPES after confirming it comes from scikit-learn or NumPy.")
    return needed


def save_group_models(result: GroupResult, models_dir: Path, run_id: str) -> Path:
    """Save every trained model of a group plus a manifest describing them.

    The manifest records Random Forest's alert threshold, which evaluate and
    predict apply exactly as the training run did."""
    """Save every trained model of a group plus a manifest describing them."""
    sio = _skops()
    group = result.group
    folder = safe_mkdir(models_dir / sanitize_id(group.gid))
    manifest: dict[str, Any] = {
        "evaluation": "same-distribution" if SETTINGS.get("same_distribution") else "official split",
        "tool": TOOL_NAME, "tool_version": __version__, "format": 1, "run_id": run_id,
        "created": _dt.datetime.now().isoformat(timespec="seconds"), "group": group.gid,
        "datasets": group.datasets, "features": result.features, "all_features": group.features,
        "types": {f: group.types[f] for f in group.features}, "label_mode": group.label_mode,
        "classes": group.classes, "selected_model": result.selected,
        "selection_metric": SETTINGS["selection_metric"], "train_raw_labels": result.train_raw_labels,
        "rules": result.rules_used, "models": {}, "versions": library_versions(),
        "final_training": result.final_training,
    }
    for name, mr in result.models.items():
        if name == "rf_plus_iforest" and mr.status == "ok":
            manifest["models"][name] = {"saved": False, "built_from": ["random_forest", "isolation_forest"]}
            continue
        if name == "rules" or mr.model is None or mr.status != "ok":
            continue
        try:
            data = sio.dumps(mr.model)
            check_model_types(data)
        except SecurityLimitError as exc:
            LOG.warning("Model %s for %s was not saved: %s", name, group.gid, exc.message)
            manifest["models"][name] = {"saved": False, "reason": exc.message}
            continue
        if len(data) > SECURITY_LIMITS["max_model_bytes"]:
            LOG.warning("Model %s for %s is too large to save.", name, group.gid)
            continue
        file_name = f"{name}.skops"
        safe_write_bytes(folder / file_name, data)
        manifest["models"][name] = {"saved": True, "file": file_name, "sha256": sha256_bytes(data),
                                    "bytes": len(data), "validation_score": mr.val_score,
                                    "trained_on": str(mr.extra.get("trained_on", "")), "train_rows": mr.train_rows,
                                    "extra": {k: v for k, v in mr.extra.items()
                                              if k in ("threshold", "thresholds", "target_fpr")}}
    write_json(folder / "manifest.json", manifest)
    return folder


def _valid_extra(extra: dict[str, Any]) -> bool:
    """Saved model settings: numbers, plus Random Forest's per-dataset thresholds."""
    for key, value in extra.items():
        if key == "thresholds":
            if not isinstance(value, dict) or len(value) > 1000:
                return False
            for name, threshold in value.items():
                if not isinstance(name, str) or len(name) > 200 or isinstance(threshold, bool):
                    return False
                if not isinstance(threshold, (int, float)) or not 0.0 < float(threshold) <= 1.0:
                    return False
        elif not isinstance(value, (int, float)):
            return False
    return True


def alert_threshold_for(manifest: dict[str, Any], dataset: Optional[str], gid: str) -> tuple[Optional[float], str]:
    """Random Forest's alert threshold for scoring a new file, and why.

    A new file's dataset is unknown, so the group default is used: it was
    chosen by the same rule on all of the group's held-out attack types (or
    its validation data when no dataset has an official test file). With
    --dataset NAME naming one of the group's training datasets, that
    dataset's own threshold is used instead.
    """
    extra = (manifest.get("models", {}).get("random_forest") or {}).get("extra", {})
    default, per = extra.get("threshold"), extra.get("thresholds") or {}
    if dataset:
        wanted = dataset_key(dataset)
        match = next((name for name in sorted(per) if dataset_key(name) == wanted), None)
        if match is not None:
            return float(per[match]), f"dataset {match}'s own threshold (--dataset)"
        LOG.warning("Group %s has no training dataset named %s (it has: %s); using the group's default threshold.",
                    gid, shown(dataset, 40), ", ".join(shown(n, 40) for n in sorted(per)) or "none")
    if default is None:
        return None, "no alert threshold was saved with these models, so the most likely class decides"
    return float(default), f"group {gid}'s default threshold, used because the file's dataset is unknown"


def _validate_manifest(data: Any, gid: str) -> list[str]:
    problems: list[str] = []
    if not isinstance(data, dict):
        return ["manifest must be a JSON object"]
    if data.get("tool") != TOOL_NAME or data.get("format") != 1:
        problems.append("not a manifest written by this tool")
    if data.get("group") != gid:
        problems.append("group name does not match its folder")
    for key in ("features", "all_features", "classes", "train_raw_labels", "rules", "datasets"):
        value = data.get(key)
        if not isinstance(value, list) or not all(isinstance(v, str) and len(v) <= 200 for v in value):
            problems.append(f"{key} must be a list of short strings")
        elif len(value) > SECURITY_LIMITS["max_columns"] * 10:
            problems.append(f"{key} is too long")
    types = data.get("types")
    if not isinstance(types, dict) or not all(v in ("numeric", "categorical") for v in types.values()):
        problems.append("types must map features to numeric or categorical")
    if data.get("label_mode") not in ("category", "binary"):
        problems.append("label_mode must be category or binary")
    if data.get("selected_model") not in SUPERVISED_MODELS:
        problems.append("selected_model is not a supervised model")
    models = data.get("models")
    if not isinstance(models, dict):
        problems.append("models must be an object")
    else:
        for name, entry in models.items():
            if name not in SUPERVISED_MODELS + REFERENCE_MODELS or not isinstance(entry, dict):
                problems.append(f"unknown model entry {shown(name, 30)}")
                continue
            if entry.get("saved"):
                if not isinstance(entry.get("file"), str) or not _MODEL_FILE_RE.match(entry["file"]):
                    problems.append(f"{name}: invalid file name")
                if not isinstance(entry.get("sha256"), str) or not _SHA_RE.match(entry["sha256"]):
                    problems.append(f"{name}: invalid SHA-256")
                extra = entry.get("extra", {})
                if not isinstance(extra, dict) or not _valid_extra(extra):
                    problems.append(f"{name}: invalid extra values")
    return problems


def load_manifests(models_dir: Path) -> dict[str, dict[str, Any]]:
    """Read and validate every group manifest in the models folder."""
    manifests: dict[str, dict[str, Any]] = {}
    root = Path(models_dir)
    if not root.is_dir():
        return manifests
    for folder in sorted(p for p in root.iterdir() if p.is_dir() and not p.is_symlink()):
        path = folder / "manifest.json"
        if not path.is_file() or path.is_symlink():
            continue
        if path.stat().st_size > SECURITY_LIMITS["max_manifest_bytes"]:
            LOG.warning("Ignoring oversized manifest in %s.", shown(folder.name))
            continue
        try:
            data = load_json_file(path, "manifest")
        except IDSError:
            LOG.warning("Ignoring unreadable manifest in %s.", shown(folder.name))
            continue
        problems = _validate_manifest(data, folder.name)
        if problems:
            LOG.warning("Ignoring manifest in %s: %s", shown(folder.name), "; ".join(problems[:3]))
            continue
        manifests[folder.name] = data
    return manifests


def load_model(models_dir: Path, gid: str, name: str, manifest: dict[str, Any]) -> Any:
    """Load one model after path, size, hash and type checks."""
    sio = _skops()
    entry = manifest.get("models", {}).get(name)
    if not entry or not entry.get("saved"):
        raise IDSError(f"Model {name} was not saved for group {gid}.",
                       "Run train again, or choose another --model.")
    root = Path(models_dir).resolve()
    folder = (root / gid).resolve()
    path = (folder / entry["file"]).resolve()
    if folder.parent != root or path.parent != folder or path.is_symlink() or not path.is_file():
        raise SecurityLimitError(f"Refusing to load {shown(entry['file'])}: models load only from the tool's models folder.")
    if path.stat().st_size > SECURITY_LIMITS["max_model_bytes"]:
        raise SecurityLimitError(f"Model file {shown(path.name)} is larger than the size limit.")
    data = path.read_bytes()
    if sha256_bytes(data) != entry["sha256"]:
        raise SecurityLimitError(f"Model file {shown(path.name)} failed its SHA-256 check (changed since it was saved).",
                                 "Re-run train to rebuild the model.")
    try:
        check_model_archive(data, path.name)
        needed = check_model_types(data)
        return sio.loads(data, trusted=needed)
    except IDSError:
        raise
    except Exception as exc:  # a malformed file (bad zip, nested JSON, missing keys) is refused, not a crash
        raise SecurityLimitError(f"Model file {shown(path.name)} could not be read safely ({type(exc).__name__}).",
                                 "Re-run train to rebuild the model.")


# =============================================================================
# SECTION 13. COMMANDS: inspect, train, evaluate, predict
# =============================================================================

@dataclass
class Project:
    root: Path
    data: Path
    results: Path
    models: Path
    proposals: Path
    temp: Path


def resolve_project_dir(value: Optional[str]) -> Path:
    if value:
        return Path(value).expanduser()
    if is_colab() and Path("/content/drive/MyDrive").is_dir():
        return Path(COLAB_PROJECT_DIR)
    return Path(LOCAL_PROJECT_DIR)


def open_project(value: Optional[str]) -> Project:
    """Create the project folders and register the only places the tool may write."""
    root = resolve_project_dir(value).resolve()
    if root == Path(root.anchor):
        raise IDSError("The project folder cannot be the root of a drive.", "Pass --project-dir with a real folder.")
    if root.exists() and not root.is_dir():
        raise IDSError(f"Project path {shown(root)} exists and is not a folder.")
    reset_write_roots()
    allow_writes_under(root)
    for name in PROJECT_SUBDIRS:
        (root / name).mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix="ml_ids_"))
    allow_writes_under(temp)
    return Project(root, root / "data", root / "results", root / "models", root / "proposals", temp)


def close_project(project: Optional[Project]) -> None:
    if project is not None:
        shutil.rmtree(project.temp, ignore_errors=True)


def start_run(project: Project, prefix: str, debug: bool, command: str = "") -> tuple[str, Path]:
    run_id = f"{prefix}_{now_stamp()}"
    run_dir = project.results / run_id
    n = 2
    while os.path.lexists(run_dir):  # lexists: a planted link (even a broken one) counts as taken
        run_dir = project.results / f"{run_id}_{n}"
        n += 1
    safe_mkdir(run_dir)
    setup_logging(debug, run_dir / "run.log")
    LOG.info("ml_ids.py version %s, Python %s, command: %s", __version__, platform.python_version(),
             command or prefix)
    LOG.info("Project folder: %s", shown(display_path(project.root), 200))
    LOG.info("Run ID: %s", run_dir.name)  # the notebook finds this run's folder by this line
    return run_dir.name, run_dir


def _uncertain_message(specs: Sequence[FileSpec]) -> str:
    lines = [f"The label could not be confirmed for {len(specs)} file(s):"]
    for spec in specs[:12]:
        lines.append(f"  - {shown(spec.source.display, 100)}: {shown(spec.reason, 220)}")
        if spec.proposal_file:
            lines.append(f"    proposal: proposals/{spec.proposal_file}")
    example = next((s.candidates[0]["column"] for s in specs if s.candidates), "NAME")
    lines.append(f"Confirm a label with --label-column NAME (for example --label-column {example}), or edit the "
                 "proposal file: set label_column (and benign_values for 0/1 labels), then \"confirmed\": true. "
                 "Use --skip-uncertain to leave these files out instead.")
    return "\n".join(lines)


def ingest_and_group(project: Project, data_path: Path, overrides: Overrides) -> tuple[list[FileSpec], list[Group], list[dict[str, str]]]:
    LOG.info("Scanning %s ...", shown(display_path(data_path), 200))
    discovery = discover_sources(data_path, project.temp)
    if not discovery.sources:
        raise IDSError(f"No data files found in {shown(data_path, 200)}.",
                       "Download the Kaggle datasets and put each one in its own subfolder of <project>/data.")
    LOG.info("Found %d candidate data file(s); %d other file(s) skipped.", len(discovery.sources), len(discovery.skipped))
    specs, _ = sniff_all(discovery.sources, overrides)
    for spec in specs:
        status = spec.status if spec.status != "ok" else f"label={spec.label} ({spec.label_confidence})"
        LOG.info("  %-60s %-9s %s", shown(spec.source.display, 60), spec.layout or spec.fmt or "-", shown(status, 90))
    groups = form_groups(specs)
    for group in groups:
        assign_roles(group)
    return specs, groups, discovery.skipped


def read_group_files(group: Group, keep_sample: bool, collected: dict[str, FileData]) -> None:
    for spec in group.specs:
        is_test = spec.role == "test"
        # Official test files are read whole (up to their own cap) and keep
        # their duplicates; training files are deduplicated and capped.
        file_cap = int(SETTINGS["max_test_rows_per_file"] if is_test else SETTINGS["max_rows_per_file"])
        class_cap = file_cap if is_test else max(int(SETTINGS["rf_max_rows_per_class"]),
                                                 int(SETTINGS["max_rows_per_class"]))
        t0 = time.perf_counter()
        try:
            data = collect_file(spec, group.features, group.types, class_cap, file_cap, keep_sample,
                                keep_duplicates=is_test)
        except SecurityLimitError as exc:
            spec.status, spec.reason = "skipped", "security limit: " + exc.message
            LOG.warning("Skipped %s: %s", shown(spec.source.display), exc.message)
            continue
        except IDSError as exc:
            spec.status, spec.reason = "error", exc.message
            LOG.warning("Problem reading %s: %s", shown(spec.source.display), exc.message)
            continue
        collected[spec.source.display] = data
        group.files.append(data)
        kept = 0 if data.sample is None else len(data.sample)
        LOG.info("  [%s] %s: %s rows (%s distinct)%s in %.1fs", group.gid, shown(spec.source.display, 70),
                 fmt_int(data.stats["rows"]), fmt_int(data.distinct_rows),
                 f", {fmt_int(kept)} sampled" if keep_sample else "", time.perf_counter() - t0)
    drop_duplicate_files(group)
    map_group_labels(group)
    # Samples of excluded files (duplicate copies, leaky or unusable files) are
    # freed at once; only their counts are kept for the report.
    used = {id(fd) for fd in group.files}
    for data in collected.values():
        if id(data) not in used and data.spec.group == group.gid:
            data.sample = None


def file_rows(specs: Sequence[FileSpec], groups: Sequence[Group], collected: dict[str, FileData]) -> list[dict[str, Any]]:
    excluded = {e["file"]: e["reason"] for g in groups for e in g.excluded}
    used = {fd.spec.source.display for g in groups for fd in g.files}
    rows = []
    for spec in specs:
        display = spec.source.display
        data = collected.get(display)
        if display in excluded:
            status, reason = "excluded", excluded[display]
        elif display in used:
            status, reason = "used", ""
        elif spec.status == "unlabeled":
            status, reason = "unlabeled", "no label column: left out of training"
        else:
            status, reason = spec.status, spec.reason
        rows.append({
            "dataset": spec.dataset, "file": display, "format": spec.fmt, "encoding": spec.encoding_note,
            "header": spec.has_header, "layout": spec.layout, "rows": data.stats["rows"] if data else None,
            "distinct": data.distinct_rows if data else None,
            "kept": (len(data.sample) if data and data.sample is not None and status == "used" else (0 if data else None)),
            "role": spec.role, "group": spec.group, "status": status, "reason": reason,
            "label": spec.label, "label_confidence": spec.label_confidence,
        })
    return rows


def schema_mappings(specs: Sequence[FileSpec]) -> list[dict[str, Any]]:
    return [{"file": s.source.display, "dataset": s.dataset, "status": s.status, "layout": s.layout,
             "fingerprint": s.fingerprint, "has_header": s.has_header, "header_note": s.header_note,
             "encoding": s.encoding_note, "delimiter": s.delimiter, "label": s.label,
             "label_confidence": s.label_confidence, "label_source": s.label_how, "binary_label": s.binary_col,
             "benign_values": s.benign_values, "benign_source": s.benign_how, "features": s.features,
             "dropped": s.dropped, "context_columns": s.context, "group": s.group, "role": s.role,
             "proposal": s.proposal_file, "proposal_status": s.proposal_status, "columns": s.column_map()}
            for s in specs]


def run_config(command: str, specs: Sequence[FileSpec], groups: Sequence[Group]) -> dict[str, Any]:
    return {
        "tool": TOOL_NAME, "tool_version": __version__, "random_seed": RANDOM_SEED, "command": command,
        "settings": SETTINGS, "security_limits": SECURITY_LIMITS, "trusted_model_types": TRUSTED_MODEL_TYPES,
        "model_settings": MODEL_SETTINGS, "versions": library_versions(),
        "test_file_patterns": TEST_FILE_PATTERNS,
        "label_taxonomy": {"categories": CATEGORIES, "benign_labels": sorted(BENIGN_LABELS),
                           "generic_malicious_labels": sorted(GENERIC_MALICIOUS_LABELS), "label_map": LABEL_MAP,
                           "keyword_rules": LABEL_KEYWORD_RULES},
        "detection_rules": DETECTION_RULES,
        "schema_groups": {g.gid: {"features": g.features, "types": g.types, "datasets": g.datasets,
                                  "files": [s.source.display for s in g.specs], "official_split": g.official}
                          for g in groups},
        "schema_mappings": schema_mappings(specs),
    }


def apply_cli_settings(args: argparse.Namespace) -> None:
    """Command-line overrides for the values marked CLI in the settings block."""
    global RANDOM_SEED
    if getattr(args, "seed", None) is not None:
        RANDOM_SEED = int(args.seed)
    mapping = {"max_rows_per_file": "max_rows_per_file", "max_rows_per_class": "max_rows_per_class",
               "rf_max_rows_per_class": "rf_max_rows_per_class", "detection_target": "detection_target",
               "fpr_cap": "fpr_cap", "time_budget": "time_budget_minutes", "min_class_rows": "min_class_rows",
               "select_metric": "selection_metric", "n_jobs": "n_jobs", "block_threshold": "block_threshold"}
    for arg_name, key in mapping.items():
        value = getattr(args, arg_name, None)
        if value is not None:
            SETTINGS[key] = value
    if getattr(args, "skip_uncertain", False):
        SETTINGS["on_uncertain_label"] = "skip"
    if getattr(args, "same_distribution", False):
        SETTINGS["same_distribution"] = True
    if not 0.0 < float(SETTINGS["detection_target"]) <= 1.0:
        raise IDSError("The detection target must be between 0 and 1 (for example 0.9).")
    if not 0.0 <= float(SETTINGS["fpr_cap"]) <= 1.0:
        raise IDSError("The false-positive cap must be between 0 and 1 (for example 0.1).")
    for key in ("max_rows_per_file", "max_rows_per_class", "rf_max_rows_per_class", "min_class_rows"):
        if int(SETTINGS[key]) < 1:
            raise IDSError(f"{key} must be at least 1.")
    if float(SETTINGS["time_budget_minutes"]) <= 0:
        raise IDSError("The time budget must be positive.")
    if not 0.0 < float(SETTINGS["block_threshold"]) <= 1.0:
        raise IDSError("The block threshold must be between 0 and 1.")


def cmd_inspect(args: argparse.Namespace) -> int:
    """Ingestion only: confirm formats, columns and labels before training."""
    project = open_project(args.project_dir)
    try:
        run_id, run_dir = start_run(project, "inspect", args.debug)
        data_path = Path(args.data) if args.data else project.data
        overrides = Overrides(args.label_column, args.benign_value, project.proposals)
        specs, groups, skipped = ingest_and_group(project, data_path, overrides)
        collected: dict[str, FileData] = {}
        LOG.info("Reading every labeled file to count rows and labels (no training) ...")
        for group in groups:
            read_group_files(group, keep_sample=False, collected=collected)
        for spec in specs:
            if spec.status in ("unlabeled",) and spec.fmt:
                with contextlib.suppress(IDSError):
                    stats = _new_stats()
                    for _ in iter_raw_chunks(spec, stats):
                        pass
                    collected[spec.source.display] = FileData(spec, None, np.zeros(0, dtype=np.uint64), stats,
                                                              Counter(), {}, 0, "none")
        rows = file_rows(specs, groups, collected)
        LOG.info("")
        LOG.info("=" * 78)
        for index, spec in enumerate(specs, start=1):
            data = collected.get(spec.source.display)
            row = rows[index - 1]
            LOG.info("[%d/%d] %s", index, len(specs), shown(spec.source.display, 100))
            if not spec.fmt:
                LOG.info("    status: %s (%s)", spec.status, shown(spec.reason, 140))
                continue
            delim = {",": "comma", "\t": "tab", ";": "semicolon", "|": "pipe"}.get(spec.delimiter, spec.delimiter)
            LOG.info("    format: %s (%s), encoding: %s", spec.fmt, delim, spec.encoding_note)
            LOG.info("    header: %s (%s); layout: %s", "yes" if spec.has_header else "no", spec.header_note, spec.layout)
            if data:
                st = data.stats
                distinct = fmt_int(data.distinct_rows) if spec.status != "unlabeled" else "n/a (unlabeled)"
                LOG.info("    rows: %s (distinct %s; removed: %s blank, %s repeated headers, %s malformed, %s without label)",
                         fmt_int(st["rows"]), distinct, fmt_int(st["blank_rows"]),
                         fmt_int(st["header_rows"]), fmt_int(st["bad_lines"]), fmt_int(st["no_label"]))
                if st["inf_values"]:
                    LOG.info("    infinite values found (will become missing, then imputed): %s", fmt_int(st["inf_values"]))
            renamed = [f"{shown(r, 30)} -> {c}" for r, n, c in zip(spec.raw_names, spec.norm_names, spec.canon_names)
                       if n != c or r.strip().lower() != c]
            LOG.info("    columns: %d in file -> %d features, %d dropped", len(spec.canon_names), len(spec.features), len(spec.dropped))
            if renamed:
                LOG.info("    column mapping (sample): %s", "; ".join(renamed[:8]) + (" ..." if len(renamed) > 8 else ""))
            for drop in spec.dropped[:8]:
                LOG.info("      dropped %s: %s", drop["column"], drop["reason"])
            if spec.label:
                LOG.info("    label column: %s (confidence %s, from %s)", spec.label, spec.label_confidence, spec.label_how)
            if spec.binary_col:
                LOG.info("    secondary 0/1 label: %s (benign value %s; %s)", spec.binary_col,
                         ", ".join(spec.benign_values) or "?", spec.benign_how)
            elif spec.label_is_binary:
                LOG.info("    0/1 label: benign value %s (%s)", ", ".join(spec.benign_values) or "unconfirmed", spec.benign_how)
            if spec.status == "uncertain":
                LOG.warning("    %s", shown(spec.reason, 300))
                for cand in spec.candidates[:4]:
                    LOG.info("      candidate %s: score %s (%s)", cand["column"], cand["score"], "; ".join(cand["reasons"]))
            if data and data.label_counts:
                parts = []
                for label, count in data.label_counts.most_common(10):
                    category = classify_label(label)[0]
                    parts.append(f"{shown(data.label_examples.get(label, label), 30)}={fmt_int(count)} ({category})")
                LOG.info("    labels: %s%s", ", ".join(parts), " ..." if len(data.label_counts) > 10 else "")
            LOG.info("    group: %s, role: %s, status: %s%s", spec.group or "-", spec.role or "-", row["status"],
                     f" ({shown(row['reason'], 160)})" if row["reason"] else "")
            if spec.proposal_file:
                LOG.info("    proposal: proposals/%s (%s)", spec.proposal_file, spec.proposal_status)
        LOG.info("=" * 78)
        for group in groups:
            LOG.info("Schema group %s: %d features, datasets %s, label mode %s, official split %s", group.gid,
                     len(group.features), ", ".join(group.datasets), group.label_mode or "-",
                     ", ".join(f"{k}={'yes' if v else 'no'}" for k, v in group.official.items()))
        uncertain = [s for s in specs if s.status == "uncertain"]
        if uncertain:
            LOG.warning(_uncertain_message(uncertain))
        payload = {"tool_version": __version__, "run_id": run_id, "data_path": display_path(data_path), "files": rows,
                   "skipped": skipped, "schema_mappings": schema_mappings(specs),
                   "label_counts": {d: {"counts": dict(fd.label_counts), "examples": fd.label_examples}
                                    for d, fd in collected.items()},
                   "profiles": {s.source.display: shareable_profile(s.profile) for s in specs},
                   "groups": {g.gid: {"features": g.features, "datasets": g.datasets, "label_mode": g.label_mode,
                                      "excluded": g.excluded, "official_split": g.official} for g in groups}}
        write_json(run_dir / "inspect_summary.json", payload)
        LOG.info("Inspection summary saved to %s", shown(display_path(run_dir / "inspect_summary.json"), 200))
        return 0
    finally:
        close_project(project)


def cmd_train(args: argparse.Namespace) -> int:
    """Ingest, train, evaluate, save models and write the report."""
    project = open_project(args.project_dir)
    try:
        same = bool(SETTINGS.get("same_distribution"))
        run_id, run_dir = start_run(project, "samedist" if same else "run", args.debug, command="train")
        # Same-distribution runs keep their models apart, so evaluate and
        # predict (which read the models folder) only use official-split models.
        models_dir = project.root / "models_same_distribution" if same else project.models
        if same:
            LOG.warning("Same-distribution evaluation: official train/test files are ignored and every dataset is "
                        "split 80/20 at random. Results are labeled and models saved under %s.",
                        shown(models_dir, 120))
        charts_dir = safe_mkdir(run_dir / "charts")
        budget = Budget(float(SETTINGS["time_budget_minutes"]))
        started = _dt.datetime.now().isoformat(timespec="seconds")
        data_path = Path(args.data) if args.data else project.data
        overrides = Overrides(args.label_column, args.benign_value, project.proposals)
        specs, groups, skipped = ingest_and_group(project, data_path, overrides)
        uncertain = [s for s in specs if s.status == "uncertain"]
        if uncertain:
            if SETTINGS["on_uncertain_label"] == "stop":
                raise LabelUncertainError(_uncertain_message(uncertain))
            LOG.warning("Leaving out %d file(s) with an uncertain label (--skip-uncertain).", len(uncertain))
        if not groups:
            raise IDSError("No labeled data files could be used for training.",
                           "Run inspect to see why each file was skipped.")
        collected: dict[str, FileData] = {}
        LOG.info("Reading files (stratified sampling, duplicate removal) ...")
        for group in groups:
            read_group_files(group, keep_sample=True, collected=collected)
            assemble_group(group)
            if group.skip_reason:
                LOG.warning("Group %s will not be trained: %s", group.gid, group.skip_reason)
        LOG.info("Ingestion finished after %.0fs of the %.0f-minute budget.", budget.elapsed(), budget.total / 60)
        results: list[GroupResult] = []
        trainable = [g for g in groups if not g.skip_reason]
        for index, group in enumerate(trainable):
            LOG.info("Training group %s (%d of %d) ...", group.gid, index + 1, len(trainable))
            remaining_cost = sum(training_cost(g) for g in trainable[index:])
            try:
                result = train_group(group, budget, training_cost(group) / max(1.0, remaining_cost))
                fit_final_models(result)
                evaluate_group(result, budget)
                make_group_charts(result, charts_dir)
                folder = save_group_models(result, models_dir, run_id)
                LOG.info("  Models saved to %s", shown(display_path(folder), 200))
            except IDSError as exc:
                group.skip_reason = f"training failed: {exc.message}"
                LOG.error("Group %s failed: %s", group.gid, exc.message)
                result = GroupResult(group=group)
            except Exception as exc:
                group.skip_reason = f"training failed ({type(exc).__name__})"
                LOG.error("Group %s failed unexpectedly (%s). Re-run with --debug for details.", group.gid, type(exc).__name__)
                if args.debug:
                    LOG.error(traceback.format_exc())
                result = GroupResult(group=group)
            results.append(result)
            group.train = group.val = group.final = None  # free memory before the next group
        results.extend(GroupResult(group=g) for g in groups if g.skip_reason and all(r.group is not g for r in results))
        rows = file_rows(specs, groups, collected)
        command = "ml_ids.py " + " ".join(shown(display_path(a), 200) for a in sys.argv[1:])
        run = {"run_id": run_id, "started": started, "data_path": display_path(data_path), "files": rows,
               "same_distribution": same,
               "skipped": skipped + [{"file": s.source.display, "reason": s.reason} for s in specs
                                     if s.status in ("skipped", "error")],
               "versions": library_versions(), "command": command}
        payload = {"tool": TOOL_NAME, "tool_version": __version__, "run_id": run_id, "started": started,
                   "evaluation": "same-distribution (random 80/20 split of every dataset)" if same else "official split",
                   "headline": headline_rows(results),
                   "finished": _dt.datetime.now().isoformat(timespec="seconds"),
                   "elapsed_seconds": round(budget.elapsed(), 1),
                   "time_budget_minutes": SETTINGS["time_budget_minutes"], "random_seed": RANDOM_SEED,
                   "budget_events": budget.events, "files": rows, "skipped": run["skipped"],
                   "groups": metrics_payload(results)}
        write_json(run_dir / "metrics.json", payload)
        write_csv(metrics_long_rows(results), run_dir / "metrics.csv")
        comparison = [row for r in results if r.selected for row in comparison_rows(r)]
        write_csv(pd.DataFrame(comparison), run_dir / "model_comparison.csv")
        write_json(run_dir / "run_config.json", run_config(command, specs, groups))
        run["trend"] = accuracy_trend(project.results, charts_dir / "accuracy_trend.png", same)
        report = write_train_report(run, results, run_dir / "report.html")
        LOG.info("")
        LOG.info("=" * 78)
        LOG.info("Run %s finished in %.1f minutes.", run_id, budget.elapsed() / 60)
        for r in results:
            if not r.selected:
                LOG.info("Group %s: not trained (%s)", r.group.gid, r.group.skip_reason)
                continue
            rf = r.models.get("random_forest")
            margin = r.rf_margin or 0.0
            verdict = "tied for best" if abs(margin) < 5e-5 else ("won" if r.rf_won else "did not win")
            LOG.info("Group %s: selected %s; on validation Random Forest %s (%+.2f points); RF test detection rate %s, "
                     "false-positive rate %s; training ended by: %s", r.group.gid, MODEL_TITLES[r.selected],
                     verdict, 100 * margin,
                     fmt_pct(_metric(rf, "binary", "detection_rate")) if rf else "n/a",
                     fmt_pct(_metric(rf, "binary", "false_positive_rate"), 2) if rf else "n/a", r.stop_rule)
            comparison = test_set_comparison(r)
            if comparison:
                LOG.info("  %s", comparison)
            if signal_note(r):
                LOG.warning("Group %s: %s", r.group.gid, signal_note(r))
        LOG.info("Report: %s", shown(display_path(report), 200))
        LOG.info("Results folder: %s", shown(display_path(run_dir), 200))
        return 0 if any(r.selected for r in results) else 1
    finally:
        close_project(project)


def choose_group(spec: FileSpec, manifests: dict[str, dict[str, Any]], forced: Optional[str]) -> tuple[str, dict[str, Any], float]:
    """Pick the trained group whose features this file covers best."""
    if not manifests:
        raise IDSError("No trained models were found.", "Run the train command first.")
    present = set(spec.canon_names)
    coverage = {gid: len(present & set(m["features"])) / max(1, len(m["features"])) for gid, m in manifests.items()}
    if forced:
        if forced not in manifests:
            raise IDSError(f"No trained group named {shown(forced)}.", "Available: " + ", ".join(sorted(manifests)))
        gid = forced
    else:
        gid = max(coverage, key=lambda g: coverage[g])
    minimum = float(SETTINGS["eval_min_feature_coverage"])
    if coverage[gid] < minimum:
        raise IDSError(f"{shown(spec.source.display)} has only {coverage[gid]:.0%} of the features of group {gid} "
                       f"(at least {minimum:.0%} needed).",
                       "Check the file with inspect; its columns may not match any trained schema group.")
    missing = [f for f in manifests[gid]["features"] if f not in present]
    if missing:
        LOG.warning("%s lacks %d model feature(s) (%s); they will be imputed.", shown(spec.source.display),
                    len(missing), ", ".join(missing[:6]))
    return gid, manifests[gid], coverage[gid]


def _model_names(choice: Optional[str], manifest: dict[str, Any], allowed: Sequence[str]) -> list[str]:
    saved = [n for n, e in manifest["models"].items() if e.get("saved")]
    if all(n in saved for n in ("random_forest", "isolation_forest")) and \
            "threshold" in manifest["models"]["random_forest"].get("extra", {}):
        saved.append("rf_plus_iforest")
    if not choice or choice == "selected":
        return [manifest["selected_model"]]
    if choice == "all":
        return [n for n in allowed if n in saved] + (["rules"] if "rules" in allowed and manifest.get("rules") else [])
    if choice not in allowed:
        raise IDSError(f"Unknown model {shown(choice)}.", "Choose one of: " + ", ".join(allowed))
    return [choice]


def cmd_evaluate(args: argparse.Namespace) -> int:
    """Score saved models on a new labeled file with the same metrics as train."""
    project = open_project(args.project_dir)
    try:
        run_id, run_dir = start_run(project, "evaluate", args.debug)
        charts_dir = safe_mkdir(run_dir / "charts")
        manifests = load_manifests(project.models)
        overrides = Overrides(args.label_column, args.benign_value, project.proposals)
        discovery = discover_sources(Path(args.file), project.temp)
        specs, _ = sniff_all(discovery.sources, overrides)
        labeled = [s for s in specs if s.status == "ok"]
        for spec in specs:
            if spec.status != "ok":
                LOG.warning("%s cannot be evaluated: %s", shown(spec.source.display), shown(spec.reason or spec.status, 200))
        if not labeled:
            raise IDSError("No labeled file to evaluate.", "evaluate needs a label column; use predict for unlabeled data.")
        evaluations: list[dict[str, Any]] = []
        cap = int(args.max_rows or SETTINGS["max_rows_per_file"])
        for spec in labeled:
            gid, manifest, coverage = choose_group(spec, manifests, args.group)
            spec.group, spec.role = gid, "evaluate"
            data = collect_file(spec, manifest["all_features"], manifest["types"], cap, cap, keep_sample=True)
            frame = data.sample if data.sample is not None else pd.DataFrame()
            if frame.empty:
                LOG.warning("%s has no labeled rows.", shown(spec.source.display))
                continue
            mode = manifest["label_mode"]
            frame["__raw__"] = frame["__label__"].astype(object)
            frame["__target__"] = frame["__raw__"].map(lambda v: _target_for(v, mode)).astype(object)
            multiclass_ok = not (mode == "category" and data.label_kind == "binary")
            alert, basis = alert_threshold_for(manifest, args.dataset, gid)
            if alert is not None:
                LOG.info("%s: Random Forest alert threshold %.2f (%s).", shown(spec.source.display, 60), alert, basis)
            for name in _model_names(args.model, manifest, list(SUPERVISED_MODELS) +
                                     ["isolation_forest", "rf_plus_iforest", "dummy", "rules"]):
                mr = ModelResult(name)
                if name == "rules":
                    mr.extra = {"rules": [{"name": r} for r in manifest.get("rules", [])]}
                elif name == "rf_plus_iforest":
                    mr.model = {"rf": load_model(project.models, gid, "random_forest", manifest),
                                "iso": load_model(project.models, gid, "isolation_forest", manifest)}
                    mr.extra = {"rf_threshold": alert,
                                "iso_threshold": manifest["models"]["isolation_forest"]["extra"]["threshold"]}
                else:
                    mr.model = load_model(project.models, gid, name, manifest)
                    mr.extra = dict(manifest["models"][name].get("extra", {}))
                    if name == "random_forest":
                        mr.extra = {"threshold": alert}
                pred, proba, classes, score, seconds = run_model(name, mr, frame, manifest["features"], mode)
                multiclass = multiclass_ok and name not in BINARY_ONLY_MODELS
                metrics, curves = evaluate_predictions(frame["__target__"].to_numpy(), pred, proba, classes, score,
                                                       multiclass, trained_classes=manifest["classes"])
                metrics["predict_seconds"] = seconds
                metrics["throughput_rps"] = len(frame) / seconds if seconds > 0 else None
                metrics["novel_attacks"] = novel_attack_check(frame["__raw__"].to_numpy(), pred,
                                                              set(manifest["train_raw_labels"]))
                mr.test, mr.curves = metrics, curves
                tag = sanitize_id(f"{Path(spec.source.display).name}_{name}")
                charts = {"confusion": chart_confusion(metrics, f"Confusion matrix: {MODEL_TITLES[name]} on "
                                                       f"{shown(spec.source.display, 50)}", charts_dir / f"{tag}_confusion.png")}
                fake = GroupResult(group=Group(gid=gid, family="", specs=[], features=[], types={}), models={name: mr})
                charts["roc"] = chart_binary_curves(fake, charts_dir / f"{tag}_roc.png", "roc")
                charts["pr"] = chart_binary_curves(fake, charts_dir / f"{tag}_pr.png", "pr")
                evaluations.append({"file": spec.source.display, "group": gid, "coverage": coverage, "model": name,
                                    "rows": len(frame), "multiclass": multiclass, "metrics": metrics, "charts": charts,
                                    "alert_threshold": alert if name in ("random_forest", "rf_plus_iforest") else None,
                                    "threshold_basis": basis if name in ("random_forest", "rf_plus_iforest") else None})
                b = metrics["binary"]
                LOG.info("%s | %s | %s: accuracy %s, macro-F1 %s, detection rate %s, false-positive rate %s",
                         shown(spec.source.display, 50), gid, MODEL_TITLES[name], fmt_num(metrics["accuracy"]),
                         fmt_num(metrics["macro_f1"]), fmt_pct(b["detection_rate"]), fmt_pct(b["false_positive_rate"], 2))
        write_json(run_dir / "metrics.json", {"tool_version": __version__, "run_id": run_id, "evaluations": [
            {k: v for k, v in e.items() if k != "charts"} for e in evaluations]})
        rows = []
        for e in evaluations:
            m = e["metrics"]
            rows.append({"file": e["file"], "group": e["group"], "model": e["model"], "rows": e["rows"],
                         "accuracy": m["accuracy"], "macro_f1": m["macro_f1"], "weighted_f1": m["weighted_f1"],
                         "detection_rate": m["binary"]["detection_rate"],
                         "false_positive_rate": m["binary"]["false_positive_rate"],
                         "roc_auc": m["binary"]["roc_auc"], "novel_attack_rows": m["novel_attacks"]["rows"],
                         "novel_attack_detection_rate": m["novel_attacks"]["detection_rate"]})
        write_csv(pd.DataFrame(rows), run_dir / "metrics.csv")
        report = write_evaluation_report(run_id, evaluations, run_dir / "report.html")
        LOG.info("Evaluation report: %s", shown(display_path(report), 200))
        return 0 if evaluations else 1
    finally:
        close_project(project)


def write_evaluation_report(run_id: str, evaluations: Sequence[dict[str, Any]], path: Path) -> Path:
    parts = ["<h1>Model evaluation on new data</h1>",
             f'<p class="meta">Run {esc(run_id)}. Tool version {esc(__version__)}. Saved models were scored on '
             "labeled data they were not trained on.</p>"]
    rows = [[e["file"], e["group"], MODEL_TITLES[e["model"]], fmt_int(e["rows"]), fmt_num(e["metrics"]["accuracy"]),
             fmt_num(e["metrics"]["macro_f1"]), fmt_pct(e["metrics"]["binary"]["detection_rate"]),
             fmt_pct(e["metrics"]["binary"]["false_positive_rate"], 2), fmt_num(e["metrics"]["binary"]["roc_auc"])]
            for e in evaluations]
    parts.append('<h2 class="first">Summary</h2>')
    parts.append(html_table(["File", "Group", "Model", "Rows", "Accuracy", "Macro-F1", "Detection rate",
                             "False-positive rate", "ROC AUC"], rows, numeric={3, 4, 5, 6, 7, 8}))
    for e in evaluations:
        m = e["metrics"]
        parts.append(f"<h2>{esc(MODEL_TITLES[e['model']])} on {esc(e['file'])}</h2>")
        note = "" if e["multiclass"] else " (benign versus malicious only)"
        parts.append(f"<p>Group {esc(e['group'])}; the file has {e['coverage']:.0%} of the model's features{esc(note)}.</p>")
        report_rows = []
        for label in m["labels"] + ["macro avg", "weighted avg"]:
            entry = m["classification_report"].get(label)
            if isinstance(entry, dict):
                report_rows.append([label, fmt_num(entry["precision"]), fmt_num(entry["recall"]),
                                    fmt_num(entry["f1-score"]), fmt_int(entry["support"])])
        parts.append(html_table(["Class", "Precision", "Recall", "F1", "Support"], report_rows, numeric={1, 2, 3, 4}))
        novel = m.get("novel_attacks", {})
        if (novel.get("rows") or 0) >= int(SETTINGS["novel_min_rows"]):
            parts.append(f"<p>Attack types never seen in training: {fmt_int(novel['rows'])} rows, "
                         f"{fmt_pct(novel['detection_rate'])} flagged as malicious.</p>")
        for key, caption in (("confusion", "Confusion matrix: counts and row-normalized."),
                             ("roc", "ROC curve, benign versus malicious."),
                             ("pr", "Precision-recall curve, benign versus malicious.")):
            parts.append(embed_image(e["charts"].get(key), caption))
    document = (f'<!doctype html><html lang="en"><head><meta charset="utf-8">{REPORT_CSP}<meta name="viewport" '
                f'content="width=device-width, initial-scale=1"><title>Model evaluation</title><style>{REPORT_CSS}'
                f"</style></head><body><main>{''.join(p for p in parts if p)}</main></body></html>\n")
    return safe_write_text(path, document)


def cmd_predict(args: argparse.Namespace) -> int:
    """Score records and write alerts. Prevention is simulated: nothing is blocked."""
    project = open_project(args.project_dir)
    try:
        run_id, run_dir = start_run(project, "predict", args.debug)
        manifests = load_manifests(project.models)
        overrides = Overrides(args.label_column, args.benign_value, project.proposals)
        discovery = discover_sources(Path(args.file), project.temp)
        specs, _ = sniff_all(discovery.sources, overrides)
        usable = [s for s in specs if s.fmt and s.status in ("ok", "unlabeled", "uncertain")]
        if not usable:
            raise IDSError("No readable data file to score.", "Run inspect on the file to see what was detected.")
        threshold = float(SETTINGS["block_threshold"])
        alerts_path = run_dir / "alerts.csv"
        summary: dict[str, Any] = {"tool_version": __version__, "run_id": run_id, "block_threshold": threshold,
                                   "files": [], "note": "Prevention is simulated; no firewall or network setting was changed."}
        for spec in usable:
            gid, manifest, coverage = choose_group(spec, manifests, args.group)
            names = _model_names(args.model, manifest, list(SUPERVISED_MODELS))
            name = names[0]
            model = load_model(project.models, gid, name, manifest)
            LOG.info("Scoring %s with %s from group %s (feature coverage %.0f%%) ...",
                     shown(spec.source.display, 80), MODEL_TITLES[name], gid, 100 * coverage)
            alert, basis = (alert_threshold_for(manifest, args.dataset, gid) if name == "random_forest"
                            else (None, "not Random Forest: the most likely class decides"))
            if alert is not None:
                LOG.info("  Random Forest flags records whose attack probability is at least %.2f (%s).", alert, basis)
            info = stream_predictions(spec, manifest, model, threshold, alerts_path, int(args.max_rows or 0), alert)
            info.update({"group": gid, "model": name, "feature_coverage": coverage, "alert_threshold": alert,
                         "threshold_basis": basis})
            summary["files"].append(info)
            LOG.info("  %s records scored, %s flagged (%s block, %s alert). Top categories: %s",
                     fmt_int(info["records"]), fmt_int(info["flagged"]), fmt_int(info["actions"].get("block", 0)),
                     fmt_int(info["actions"].get("alert", 0)),
                     ", ".join(f"{k}={fmt_int(v)}" for k, v in Counter(info["predicted"]).most_common(6)))
        if not checked_output_path(alerts_path).exists():
            write_csv(pd.DataFrame(columns=ALERT_COLUMNS), alerts_path)
        write_json(run_dir / "predict_summary.json", summary)
        LOG.info("Alerts: %s", shown(display_path(alerts_path), 200))
        LOG.info("Prevention is simulated: the tool recommends actions and never changes firewall rules.")
        return 0
    finally:
        close_project(project)


ALERT_COLUMNS = (["source_file", "record_number", "predicted_category", "confidence", "severity",
                  "recommended_action", "response"] + list(CONTEXT_COLUMNS) + ["label_in_file"])


def _append_csv_file(part: Path, target: Path) -> None:
    """Append one CSV (already sanitized by write_csv) to another, header once."""
    destination = checked_output_path(target)
    if not destination.exists():
        os.replace(checked_output_path(part), destination)
        return
    with open(checked_output_path(part), "r", encoding="utf-8", newline="") as src, \
            open(destination, "a", encoding="utf-8", newline="") as dst:
        src.readline()
        shutil.copyfileobj(src, dst)
    checked_output_path(part).unlink()


def stream_predictions(spec: FileSpec, manifest: dict[str, Any], model: Any, threshold: float,
                       alerts_path: Path, max_rows: int, alert_threshold: Optional[float] = None) -> dict[str, Any]:
    """Score every record in chunks and write flagged ones to the alerts CSV.

    Alerts for one file go to a partial CSV first. If the file has to be
    re-read with a fallback encoding, the partial file is discarded, so no
    alert is ever written twice. Identifier columns are copied into each
    alert for context but are never used as model features.
    """
    features, types = manifest["features"], manifest["types"]
    context = [c for c in CONTEXT_COLUMNS if c in spec.canon_names]
    part_path = alerts_path.with_name(f"alerts_part_{sanitize_id(spec.source.display, 30)}.csv")
    for _attempt in range(len(ENCODING_FALLBACKS) + 1):
        stats = _new_stats()
        predicted: Counter = Counter()
        actions: Counter = Counter()
        record, flagged_total, wrote = 0, 0, False
        if checked_output_path(part_path).exists():
            checked_output_path(part_path).unlink()
        try:
            for raw in iter_raw_chunks(spec, stats):
                if max_rows and record >= max_rows:
                    break
                if max_rows:
                    raw = raw.iloc[: max_rows - record]
                X = coerce_features(raw, features, types)
                with quiet_warnings():
                    proba = model.predict_proba(X)
                classes = np.asarray([str(c) for c in model.classes_], dtype=object)
                if alert_threshold is not None:
                    # Random Forest: flagged by total attack probability; the
                    # confidence shown is that attack probability.
                    labels, confidence = flagged_predictions(proba, classes, alert_threshold)
                    confidence = np.where(labels == "benign", 1.0 - confidence, confidence)
                else:
                    best = np.argmax(proba, axis=1)
                    labels = classes[best]
                    confidence = proba[np.arange(len(best)), best]
                numbers = np.arange(record + 1, record + len(raw) + 1)
                record += len(raw)
                predicted.update(labels.tolist())
                flagged = labels != "benign"
                if not flagged.any():
                    continue
                flagged_total += int(flagged.sum())
                action = np.where(confidence[flagged] >= threshold, "block", "alert")
                actions.update(action.tolist())
                out = pd.DataFrame({
                    "source_file": spec.source.display, "record_number": numbers[flagged],
                    "predicted_category": labels[flagged], "confidence": np.round(confidence[flagged], 4),
                    "severity": [KNOWLEDGE_BASE.get(c, {}).get("severity", "medium") for c in labels[flagged]],
                    "recommended_action": action,
                    "response": [KNOWLEDGE_BASE.get(c, {}).get("response", "") for c in labels[flagged]],
                })
                for column in CONTEXT_COLUMNS:
                    out[column] = as_object_text(raw[column]).to_numpy()[flagged] if column in context else ""
                if spec.label and spec.label in raw.columns:
                    out["label_in_file"] = as_object_text(raw[spec.label]).to_numpy()[flagged]
                else:
                    out["label_in_file"] = ""
                write_csv(out[ALERT_COLUMNS], part_path, append=wrote)
                wrote = True
            break
        except EncodingRetry as retry:
            LOG.info("  %s: switching encoding to %s and re-reading.", shown(spec.source.display), retry.encoding)
            spec.encoding = retry.encoding
            continue
    else:
        raise IDSError(f"{shown(spec.source.display)} could not be decoded.")
    if wrote:
        _append_csv_file(part_path, alerts_path)
    return {"file": spec.source.display, "records": record, "flagged": flagged_total,
            "predicted": dict(predicted), "actions": dict(actions),
            "removed_rows": {k: stats[k] for k in ("blank_rows", "header_rows", "bad_lines")}}


# =============================================================================
# SECTION 14. SELF-TEST
# Runs offline in a temporary folder on synthetic data, so the tool can be
# verified before any Kaggle file is added. The generators reproduce the
# quirks of the real datasets; each check prints PASS or FAIL.
# =============================================================================

_CONSOLE_LEVEL_OVERRIDE: Optional[int] = None

_ST_KDD: dict[str, dict[str, Any]] = {
    "normal": {"proto": ["tcp"] * 8 + ["udp", "icmp"], "service": ["http", "smtp", "ftp_data", "domain_u", "private", "telnet"],
               "flag": ["SF"] * 9 + ["REJ"], "src": (6.0, 1.5), "dst": (7.0, 2.0), "count": (1, 25), "srv": (1, 25),
               "serror": 0.0, "rerror": 0.02, "same": 0.95, "diff": 0.03, "hdiff": 0.05, "logged": 1, "hot": (0, 1)},
    "neptune": {"proto": ["tcp"], "service": ["private", "other", "http", "ftp", "telnet"], "flag": ["S0"],
                "src": 0, "dst": 0, "count": (120, 511), "srv": (1, 25), "serror": 1.0, "rerror": 0.0, "same": 0.05,
                "diff": 0.07, "hdiff": 0.07, "logged": 0},
    "smurf": {"proto": ["icmp"], "service": ["ecr_i"], "flag": ["SF"], "src": [520, 1032], "dst": 0,
              "count": (510, 512), "srv": (510, 512), "serror": 0.0, "rerror": 0.0, "same": 1.0, "diff": 0.0,
              "hdiff": 0.0, "logged": 0, "fixed": True},
    "back": {"proto": ["tcp"], "service": ["http"], "flag": ["SF", "RSTR"], "src": 54540, "dst": (8.8, 0.2),
             "count": (1, 20), "srv": (1, 20), "serror": 0.0, "rerror": 0.0, "same": 1.0, "diff": 0.0, "hdiff": 0.0,
             "logged": 1, "hot": (2, 3)},
    "portsweep": {"proto": ["tcp"], "service": ["private", "other"], "flag": ["REJ", "RSTR", "RSTOS0"], "src": 0,
                  "dst": 0, "count": (1, 5), "srv": (1, 5), "serror": 0.0, "rerror": 0.95, "same": 0.2, "diff": 0.6,
                  "hdiff": 0.9, "logged": 0},
    "satan": {"proto": ["tcp", "udp"], "service": ["private", "other", "telnet", "ftp"], "flag": ["REJ", "S0", "SF"],
              "src": (1.0, 1.0), "dst": 0, "count": (1, 40), "srv": (1, 5), "serror": 0.1, "rerror": 0.85,
              "same": 0.1, "diff": 0.7, "hdiff": 0.8, "logged": 0},
    "ipsweep": {"proto": ["icmp"], "service": ["eco_i"], "flag": ["SF"], "src": (2.0, 0.5), "dst": 0,
                "count": (1, 3), "srv": (1, 40), "serror": 0.0, "rerror": 0.0, "same": 1.0, "diff": 0.0,
                "hdiff": 0.6, "logged": 0},
    "guess_passwd": {"proto": ["tcp"], "service": ["telnet", "ftp"], "flag": ["SF", "RSTO"], "src": (4.5, 0.3),
                     "dst": (4.5, 0.5), "count": (1, 3), "srv": (1, 3), "serror": 0.0, "rerror": 0.1, "same": 1.0,
                     "diff": 0.0, "hdiff": 0.0, "logged": 0, "failed": (1, 5)},
    "buffer_overflow": {"proto": ["tcp"], "service": ["telnet", "ftp_data"], "flag": ["SF"], "src": (7.5, 1.0),
                        "dst": (8.0, 1.0), "count": (1, 3), "srv": (1, 3), "serror": 0.0, "rerror": 0.0, "same": 1.0,
                        "diff": 0.0, "hdiff": 0.0, "logged": 1, "hot": (1, 6), "root": 1},
    "warezclient": {"proto": ["tcp"], "service": ["ftp_data", "ftp"], "flag": ["SF"], "src": (5.5, 1.0),
                    "dst": (9.5, 1.0), "count": (1, 5), "srv": (1, 5), "serror": 0.0, "rerror": 0.0, "same": 1.0,
                    "diff": 0.0, "hdiff": 0.0, "logged": 1, "hot": (2, 10)},
    "mscan": {"proto": ["tcp"], "service": ["private", "other", "http", "smtp"], "flag": ["REJ", "S0"], "src": 0,
              "dst": 0, "count": (5, 60), "srv": (1, 10), "serror": 0.3, "rerror": 0.6, "same": 0.1, "diff": 0.8,
              "hdiff": 0.95, "logged": 0},
    "apache2": {"proto": ["tcp"], "service": ["http"], "flag": ["SF", "RSTO"], "src": (5.0, 0.4), "dst": 0,
                "count": (50, 200), "srv": (50, 200), "serror": 0.1, "rerror": 0.0, "same": 1.0, "diff": 0.0,
                "hdiff": 0.0, "logged": 0},
}


def _draw(rng: np.random.Generator, spec: Any, n: int) -> np.ndarray:
    if spec is None or spec == 0:
        return np.zeros(n)
    if isinstance(spec, list):
        return rng.choice(spec, n).astype(float)
    if isinstance(spec, tuple) and isinstance(spec[0], float):
        return np.round(rng.lognormal(spec[0], spec[1], n))
    if isinstance(spec, tuple):
        return rng.integers(spec[0], spec[1], n).astype(float)
    return np.full(n, float(spec))


def st_kdd_frame(rng: np.random.Generator, counts: dict[str, int]) -> pd.DataFrame:
    """KDD-format records with a learnable pattern per attack type."""
    frames = []
    for label, n in counts.items():
        p = _ST_KDD.get(label, _ST_KDD["normal"])
        fixed = bool(p.get("fixed"))
        cols: dict[str, Any] = {name: np.zeros(n) for name in KDD_FEATURES}
        cols["protocol_type"] = rng.choice(p["proto"], n)
        cols["service"] = rng.choice(p["service"], n)
        cols["flag"] = rng.choice(p["flag"], n)
        cols["duration"] = np.zeros(n) if fixed else rng.integers(0, 3, n).astype(float)
        cols["src_bytes"] = _draw(rng, p["src"], n)
        cols["dst_bytes"] = _draw(rng, p["dst"], n)
        cols["count"] = _draw(rng, p["count"], n)
        cols["srv_count"] = _draw(rng, p["srv"], n)

        def jitter(base: float) -> np.ndarray:
            if fixed:
                return np.full(n, base)
            return np.clip(np.round(base + rng.normal(0, 0.03, n), 2), 0, 1)

        for name in ("serror_rate", "srv_serror_rate", "dst_host_serror_rate", "dst_host_srv_serror_rate"):
            cols[name] = jitter(p["serror"])
        for name in ("rerror_rate", "srv_rerror_rate", "dst_host_rerror_rate", "dst_host_srv_rerror_rate"):
            cols[name] = jitter(p["rerror"])
        cols["same_srv_rate"] = jitter(p["same"])
        cols["dst_host_same_srv_rate"] = jitter(p["same"])
        cols["diff_srv_rate"] = jitter(p["diff"])
        cols["dst_host_diff_srv_rate"] = jitter(p["hdiff"])
        cols["dst_host_count"] = np.full(n, 255.0) if fixed else rng.integers(1, 256, n).astype(float)
        cols["dst_host_srv_count"] = np.full(n, 255.0) if fixed else rng.integers(1, 256, n).astype(float)
        cols["logged_in"] = np.full(n, float(p.get("logged", 0)))
        cols["hot"] = _draw(rng, p.get("hot", 0), n)
        cols["num_failed_logins"] = _draw(rng, p.get("failed", 0), n)
        cols["root_shell"] = np.full(n, float(p.get("root", 0)))
        frame = pd.DataFrame(cols)[KDD_FEATURES]
        frame["label"] = label
        frames.append(frame)
    return pd.concat(frames, ignore_index=True).sample(frac=1.0, random_state=int(rng.integers(1_000_000)))


def _kdd_text(frame: pd.DataFrame, period: bool, difficulty: Optional[np.ndarray] = None) -> str:
    lines = []
    for i, row in enumerate(frame.itertuples(index=False)):
        values = list(row)
        fields = []
        for name, value in zip(KDD_FEATURES, values[:41]):
            if isinstance(value, str):
                fields.append(value)
            elif "rate" in name:
                fields.append(f"{value:.2f}")
            else:
                fields.append(str(int(value)))
        fields.append(values[41] + ("." if period else ""))
        if difficulty is not None:
            fields.append(str(int(difficulty[i])))
        lines.append(",".join(fields))
    return "\n".join(lines) + "\n"


def _arff_text(frame: pd.DataFrame, relation: str) -> str:
    head = [f"@relation '{relation}'"]
    for name in KDD_FEATURES:
        if name in ("protocol_type", "service", "flag"):
            values = ",".join(f"'{v}'" for v in sorted(set(frame[name])))
            head.append(f"@attribute '{name}' {{{values}}}")
        else:
            head.append(f"@attribute '{name}' real")
    head.append("@attribute 'class' {'normal', 'anomaly'}")
    head.append("@data")
    binary = frame.assign(label=np.where(frame["label"] == "normal", "normal", "anomaly"))
    return "\n".join(head) + "\n" + _kdd_text(binary, period=False)


_ST_CIC_COLUMNS = [" Destination Port", " Flow Duration", " Total Fwd Packets", " Total Backward Packets",
                   "Total Length of Fwd Packets", " Total Length of Bwd Packets", " Fwd Packet Length Max",
                   "Bwd Packet Length Max", "Flow Bytes/s", " Flow Packets/s", " Flow IAT Mean",
                   " Fwd Header Length", " Bwd Header Length", " SYN Flag Count", " ACK Flag Count",
                   "Init_Win_bytes_forward", " Init_Win_bytes_backward", " Average Packet Size",
                   " Fwd Header Length", " Label"]
_ST_CIC = {
    "BENIGN": {"port": [80, 443, 53, 22, 8080, 123], "dur": (11.0, 2.5), "fwd": (1, 40), "bwd": (0, 40),
               "flen": (40, 600), "syn": 0.1, "win": [8192, 29200, 65535, -1]},
    "DoS Hulk": {"port": [80], "dur": (13.0, 1.0), "fwd": (3, 8), "bwd": (1, 6), "flen": (300, 400), "syn": 0.0,
                 "win": [29200]},
    "DDoS": {"port": [80], "dur": (14.0, 1.5), "fwd": (2, 6), "bwd": (0, 6), "flen": (0, 20), "syn": 0.0,
             "win": [8192, 256]},
    "PortScan": {"port": "random", "dur": (3.0, 1.0), "fwd": (1, 2), "bwd": (1, 2), "flen": (0, 2), "syn": 1.0,
                 "win": [1024, 29200]},
    "Bot": {"port": [8080], "dur": (11.0, 1.0), "fwd": (2, 5), "bwd": (1, 4), "flen": (150, 250), "syn": 0.0,
            "win": [8192]},
    "FTP-Patator": {"port": [21], "dur": (12.0, 0.5), "fwd": (5, 12), "bwd": (8, 15), "flen": (10, 30), "syn": 0.0,
                    "win": [29200]},
    "SSH-Patator": {"port": [22], "dur": (13.0, 0.5), "fwd": (15, 30), "bwd": (15, 35), "flen": (40, 100),
                    "syn": 0.0, "win": [29200]},
    "Web Attack \u2013 Brute Force": {"port": [80], "dur": (12.5, 0.8), "fwd": (3, 6), "bwd": (1, 6),
                                       "flen": (100, 500), "syn": 0.0, "win": [8192]},
    "Web Attack \ufffd XSS": {"port": [80], "dur": (12.0, 0.8), "fwd": (3, 7), "bwd": (1, 6), "flen": (500, 900),
                              "syn": 0.0, "win": [8192]},
    "Infiltration": {"port": [444], "dur": (15.0, 1.0), "fwd": (20, 60), "bwd": (20, 60), "flen": (600, 1400),
                     "syn": 0.0, "win": [65535]},
    "Heartbleed": {"port": [444], "dur": (16.0, 0.3), "fwd": (900, 1200), "bwd": (1500, 2500),
                   "flen": (60, 80), "syn": 0.0, "win": [251]},
}


def st_cic_rows(rng: np.random.Generator, counts: dict[str, int]) -> list[list[str]]:
    """CICFlowMeter-style rows as text, including Infinity and NaN rates."""
    rows: list[list[str]] = []
    for label, n in counts.items():
        p = _ST_CIC[label]
        for _ in range(n):
            port = int(rng.integers(1, 65535)) if p["port"] == "random" else int(rng.choice(p["port"]))
            duration = 0 if rng.random() < 0.02 else int(rng.lognormal(*p["dur"]))
            fwd = int(rng.integers(*p["fwd"]))
            bwd = int(rng.integers(*p["bwd"]))
            flen = fwd * int(rng.integers(*p["flen"])) if p["flen"][1] > 0 else 0
            blen = bwd * int(rng.integers(40, 300))
            if duration == 0:
                rate_b, rate_p = "Infinity", "Infinity"
            elif rng.random() < 0.01:
                rate_b, rate_p = "NaN", "NaN"
            else:
                rate_b = f"{(flen + blen) / duration * 1e6:.4f}"
                rate_p = f"{(fwd + bwd) / duration * 1e6:.4f}"
            header = fwd * 20 + int(rng.integers(0, 40))
            rows.append([str(port), str(duration), str(fwd), str(bwd), str(flen), str(blen),
                         str(int(flen / max(1, fwd) * 1.3)), str(int(blen / max(1, bwd) * 1.3)), rate_b, rate_p,
                         f"{duration / max(1, fwd + bwd - 1):.2f}", str(header), str(bwd * 20),
                         "1" if rng.random() < p["syn"] else "0", "1" if rng.random() < 0.6 else "0",
                         str(int(rng.choice(p["win"]))), str(int(rng.choice([-1, 0, 235, 65535]))),
                         f"{(flen + blen) / max(1, fwd + bwd):.2f}", str(header), label])
    order = rng.permutation(len(rows))
    return [rows[i] for i in order]


def _write_cic(path: Path, rows: list[list[str]], encoding: str = "utf-8", blank_rows: int = 0,
               repeat_header_at: Optional[int] = None, header: Sequence[str] = _ST_CIC_COLUMNS) -> None:
    lines = [",".join(header)]
    for i, row in enumerate(rows):
        if repeat_header_at is not None and i == repeat_header_at:
            lines.append(",".join(header))
        if blank_rows and i in (len(rows) // 3, len(rows) // 2):
            lines.extend([","* (len(header) - 1)] * blank_rows)
        lines.append(",".join(row))
    lines.extend([","* (len(header) - 1)] * blank_rows)
    checked_output_path(path).parent.mkdir(parents=True, exist_ok=True)
    checked_output_path(path).write_bytes(("\n".join(lines) + "\n").encode(encoding))


_ST_UNSW = {
    "Normal": {"proto": ["tcp", "udp"], "service": ["-", "http", "dns"], "state": ["FIN", "CON"], "sttl": [31, 62],
               "spk": (2, 30), "bytes": (6.0, 1.5), "ct": (1, 10), "label": 0},
    "Exploits": {"proto": ["tcp"], "service": ["http", "-"], "state": ["FIN"], "sttl": [254], "spk": (8, 20),
                 "bytes": (8.0, 1.0), "ct": (1, 8), "label": 1},
    "Fuzzers": {"proto": ["tcp", "udp"], "service": ["-"], "state": ["FIN", "INT"], "sttl": [254], "spk": (1, 6),
                "bytes": (5.0, 1.0), "ct": (1, 6), "label": 1},
    "DoS": {"proto": ["tcp"], "service": ["http", "-"], "state": ["FIN"], "sttl": [254], "spk": (10, 40),
            "bytes": (7.0, 0.7), "ct": (30, 60), "label": 1},
    "Reconnaissance": {"proto": ["tcp", "icmp"], "service": ["-"], "state": ["INT", "REQ"], "sttl": [254],
                       "spk": (1, 3), "bytes": (4.0, 0.5), "ct": (5, 25), "label": 1},
    "Generic": {"proto": ["udp"], "service": ["dns"], "state": ["INT"], "sttl": [254], "spk": (2, 3),
                "bytes": (4.6, 0.1), "ct": (20, 50), "label": 1},
}


def st_unsw_frame(rng: np.random.Generator, counts: dict[str, int], start_id: int = 1) -> pd.DataFrame:
    frames = []
    for label, n in counts.items():
        p = _ST_UNSW[label]
        spk = rng.integers(*p["spk"], n)
        sbytes = np.round(rng.lognormal(p["bytes"][0], p["bytes"][1], n))
        dur = np.round(rng.exponential(1.0, n), 6)
        frames.append(pd.DataFrame({
            "dur": dur, "proto": rng.choice(p["proto"], n), "service": rng.choice(p["service"], n),
            "state": rng.choice(p["state"], n), "spkts": spk, "dpkts": rng.integers(0, 30, n), "sbytes": sbytes,
            "dbytes": np.round(rng.lognormal(6, 2, n)), "rate": np.round(spk / (dur + 1e-3), 3),
            "sttl": rng.choice(p["sttl"], n), "dttl": rng.choice([0, 29, 252], n),
            "sload": np.round(sbytes * 8 / (dur + 1e-3), 2), "dload": np.round(rng.lognormal(8, 2, n), 2),
            "ct_srv_src": rng.integers(*p["ct"], n), "ct_dst_src_ltm": rng.integers(*p["ct"], n),
            "is_ftp_login": rng.choice([0, 0, 0, 1], n), "attack_cat": label, "label": p["label"]}))
    frame = pd.concat(frames, ignore_index=True).sample(frac=1.0, random_state=int(rng.integers(1_000_000)))
    frame.insert(0, "id", np.arange(start_id, start_id + len(frame)))
    return frame


def parquet_support() -> tuple[bool, str]:
    """Whether this Python can write Parquet files and the tool will read them.

    pandas needs pyarrow to write Parquet, and the tool reads Parquet only
    with pyarrow 14.0.1 or newer. Without it the self-test skips its Parquet
    checks (and says why) and runs the rest.
    """
    try:
        import pyarrow
        import pyarrow.parquet  # noqa: F401
    except ImportError:
        return False, "pyarrow is not installed, so Parquet files can be neither written nor read"
    version = str(getattr(pyarrow, "__version__", "0"))
    if not version_at_least(version, MIN_SAFE_VERSIONS["pyarrow"]):
        return False, (f"pyarrow {shown(version, 20)} is older than {MIN_SAFE_VERSIONS['pyarrow']}, so the tool reads "
                       "no Parquet files")
    return True, ""


class _SkipCheck(Exception):
    """Raised by a self-test check that cannot run here (the reason is printed)."""


def build_selftest_data(root: Path, parquet: bool = True) -> dict[str, Path]:
    """Create the synthetic datasets in folders that mimic the Kaggle downloads.

    parquet=False (no usable pyarrow) leaves out the Parquet copy of NSL-KDD.
    """
    rng = np.random.default_rng(20261030)
    paths: dict[str, Path] = {}
    data = root / "data"
    # KDD Cup 1999: headerless, labels end with a period, a 10% subset, a .gz
    # copy of the same records, a labeled "corrected" test file with attack
    # types absent from training, and an unlabeled test file.
    kdd_train = st_kdd_frame(rng, dict(normal=1400, neptune=700, smurf=600, back=120, portsweep=220, satan=160,
                                       ipsweep=140, guess_passwd=70, buffer_overflow=40, warezclient=90))
    kdd_dir = data / "KDD99"
    safe_write_text(kdd_dir / "kddcup.data", _kdd_text(kdd_train, period=True))
    safe_write_bytes(kdd_dir / "kddcup.data.gz", gzip.compress(_kdd_text(kdd_train, period=True).encode()))
    safe_write_text(kdd_dir / "kddcup.data_10_percent", _kdd_text(kdd_train.iloc[: len(kdd_train) // 10], period=True))
    kdd_test = st_kdd_frame(rng, dict(normal=500, neptune=200, smurf=150, portsweep=60, satan=40, guess_passwd=40,
                                      mscan=50, apache2=30))
    kdd_test = pd.concat([kdd_test, kdd_train.iloc[:60]], ignore_index=True)  # shared records (leakage check)
    safe_write_text(kdd_dir / "corrected", _kdd_text(kdd_test, period=True))
    unlabeled = "\n".join(",".join(line.split(",")[:41]) for line in _kdd_text(kdd_test, period=True).splitlines())
    safe_write_text(kdd_dir / "kddcup.testdata.unlabeled", unlabeled + "\n")
    safe_write_text(kdd_dir / "kddcup.names", "back,buffer_overflow,ftp_write.\nduration: continuous.\n")
    # Training data whose names contain "corrected" (as in the real download),
    # and a test-named file that is really a copy of the training data.
    safe_write_text(kdd_dir / "kddcup.data.corrected", _kdd_text(kdd_train, period=True))
    safe_write_text(kdd_dir / "kddcup.data_10_percent_corrected",
                    _kdd_text(kdd_train.iloc[: len(kdd_train) // 10], period=True))
    safe_write_text(kdd_dir / "kddcup.testdata.labeled_copy", _kdd_text(kdd_train.iloc[:2000], period=True))
    paths["kdd_dir"] = kdd_dir
    # NSL-KDD inside a zip: .txt files with a difficulty column, .arff copies
    # with normal/anomaly only, and the 20Percent and -21 subsets. Its records
    # are drawn from the KDD Cup 1999 training data, as in the real dataset.
    nsl_train = kdd_train.sample(n=1500, random_state=3).reset_index(drop=True)
    nsl_test = pd.concat([st_kdd_frame(rng, dict(normal=300, neptune=120, portsweep=50, guess_passwd=30, mscan=40,
                                                 phf=10, httptunnel=12)), kdd_train.iloc[100:140]],
                         ignore_index=True)
    nsl_test = pd.concat([nsl_test, nsl_test.iloc[:25]], ignore_index=True)  # duplicates inside the test file
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("NSL-KDD/KDDTrain+.txt", _kdd_text(nsl_train, False, rng.integers(0, 22, len(nsl_train))))
        zf.writestr("NSL-KDD/KDDTest+.txt", _kdd_text(nsl_test, False, rng.integers(0, 22, len(nsl_test))))
        zf.writestr("NSL-KDD/KDDTrain+_20Percent.txt", _kdd_text(nsl_train.iloc[:300], False, rng.integers(0, 22, 300)))
        zf.writestr("NSL-KDD/KDDTest-21.txt", _kdd_text(nsl_test.iloc[:150], False, rng.integers(0, 22, 150)))
        zf.writestr("NSL-KDD/KDDTrain+.arff", _arff_text(nsl_train, "KDDTrain"))
        zf.writestr("NSL-KDD/KDDTest+.arff", _arff_text(nsl_test, "KDDTest"))
        zf.writestr("NSL-KDD/index.html", "<html></html>")
    safe_write_bytes(data / "nsl_kdd.zip", buffer.getvalue())
    # A Parquet copy of NSL-KDD with a header and an extra "classnum" column
    # (a numeric class code / difficulty score), as in some Kaggle copies.
    if parquet:
        parquet_dir = data / "NSL-KDD-parquet"
        safe_mkdir(parquet_dir)
        codes = {name: i for i, name in enumerate(sorted(set(nsl_train["label"]) | set(nsl_test["label"])))}
        for name, frame in (("KDDTrain.parquet", nsl_train.iloc[:900]), ("KDDTest.parquet", nsl_test.iloc[:300])):
            table = frame.rename(columns={"label": "class"}).copy()
            table["classnum"] = table["class"].map(codes).astype("int64")
            table.to_parquet(checked_output_path(parquet_dir / name), index=False)
    # CIC-IDS2017 style: leading spaces, a duplicated column, Infinity/NaN,
    # blank rows, a repeated header row and a CP1252 dash in a label that
    # first appears far into the file.
    cic_dir = data / "CIC-IDS2017"
    _write_cic(cic_dir / "Monday-WorkingHours.pcap_ISCX.csv", st_cic_rows(rng, {"BENIGN": 900}))
    _write_cic(cic_dir / "Wednesday-workingHours.pcap_ISCX.csv",
               st_cic_rows(rng, {"BENIGN": 600, "DoS Hulk": 300, "DDoS": 250, "Heartbleed": 12}), repeat_header_at=400)
    thursday = st_cic_rows(rng, {"BENIGN": 700, "FTP-Patator": 120, "SSH-Patator": 110, "Infiltration": 20})
    web = st_cic_rows(rng, {"Web Attack \u2013 Brute Force": 90})
    _write_cic(cic_dir / "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv", thursday + web,
               encoding="cp1252", blank_rows=25)
    _write_cic(cic_dir / "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
               st_cic_rows(rng, {"BENIGN": 500, "PortScan": 350, "Web Attack \ufffd XSS": 80}))
    paths["cic_dir"] = cic_dir
    # UNSW-NB15 style: a binary label and an attack-category column, with
    # official training-set and testing-set files.
    unsw_dir = data / "UNSW-NB15"
    counts = {"Normal": 900, "Exploits": 250, "Fuzzers": 200, "DoS": 150, "Reconnaissance": 150, "Generic": 200}
    unsw_train = st_unsw_frame(rng, counts)
    unsw_test = st_unsw_frame(rng, {k: v // 3 for k, v in counts.items()}, start_id=1)
    safe_mkdir(unsw_dir)
    unsw_train.to_csv(checked_output_path(unsw_dir / "UNSW_NB15_training-set.csv"), index=False)
    unsw_test.to_csv(checked_output_path(unsw_dir / "UNSW_NB15_testing-set.csv"), index=False)
    # An unfamiliar layout whose label is uncertain (a label-like "category"
    # column competes with the real "verdict" column).
    n = 1200
    verdict = rng.choice(["benign", "c2_beacon", "exfil", "<script>alert(1)</script>", "sqli"], n,
                         p=[0.55, 0.15, 0.15, 0.05, 0.10])
    attack = verdict != "benign"
    paths_pool = ["/index.html", "/login", "/search?q=shoes", "/api/v1/items?id=42", "/static/app.js"]
    url = np.array([paths_pool[i] for i in rng.integers(0, len(paths_pool), n)], dtype=object)
    sqli = verdict == "sqli"
    # Synthetic attack URLs for the SQL-injection feature; no query is ever built or run.
    sqli_urls = ("/search?q=1'%20OR%201=1--", "/item?id=1 UNION SELECT user,pass FROM users--")
    url[sqli] = [sqli_urls[k % 2 == 0] + str(k) for k in range(int(sqli.sum()))]
    agents = np.array(["Mozilla/5.0 (Windows NT 10.0; Win64; x64)", "Mozilla/5.0 (Macintosh)",
                       "Mozilla/5.0 (X11; Linux x86_64)"], dtype=object)[rng.integers(0, 3, n)]
    agents[sqli] = "sqlmap/1.7.2#stable (https://sqlmap.org)"
    threat = pd.DataFrame({
        "Event Time": pd.date_range("2026-01-05 08:00", periods=n, freq="37s").strftime("%Y-%m-%d %H:%M:%S"),
        "Src Address": [f"10.0.{int(a)}.{int(b)}" for a, b in rng.integers(0, 255, (n, 2))],
        "Src Port": np.where(attack & (np.random.default_rng(4242).random(n) < 0.5),
                             np.random.default_rng(4243).integers(1, 1024, n),
                             np.random.default_rng(4244).integers(1024, 65536, n)),
        "Dst Address": [f"172.16.{int(a)}.{int(b)}" for a, b in rng.integers(0, 255, (n, 2))],
        "Bytes Sent": np.where(attack, rng.lognormal(9, 1, n), rng.lognormal(6, 1, n)).round(),
        "Bytes Received": rng.lognormal(7, 1.5, n).round(),
        "Duration Ms": np.where(attack, rng.lognormal(8, 0.5, n), rng.lognormal(5, 1, n)).round(1),
        "Proto": rng.choice(["TCP", "UDP"], n),
        "url": url, "user_agent": agents,
        "category": rng.choice(["web", "mail", "dns"], n),
        "verdict": verdict})
    safe_mkdir(data / "ThreatLogs")
    threat.to_csv(checked_output_path(data / "ThreatLogs" / "threat_events.csv"), index=False)
    # A 0/1 label whose meaning is not clear from its name.
    n = 900
    cls = (rng.random(n) < 0.35).astype(int)
    flows = pd.DataFrame({"pkts": np.where(cls == 1, rng.integers(20, 400, n), rng.integers(1, 60, n)),
                          "bytes": np.where(cls == 1, rng.lognormal(9, 1.2, n), rng.lognormal(7.5, 1.2, n)).round(),
                          "dur": rng.exponential(2.0, n).round(3),
                          "rate": np.where(cls == 1, rng.lognormal(4.5, 0.8, n), rng.lognormal(3.5, 0.8, n)).round(2),
                          "class": cls})
    safe_mkdir(data / "Flows01")
    flows.to_csv(checked_output_path(data / "Flows01" / "flows.csv"), index=False)
    paths["data"] = data
    # Files outside the data folder for evaluate and predict.
    holdout = st_cic_rows(np.random.default_rng(99), {"BENIGN": 300, "DoS Hulk": 80, "DDoS": 60, "PortScan": 90,
                                                      "Bot": 30, "SSH-Patator": 40})
    _write_cic(root / "new" / "cic_holdout.csv", holdout)
    new_rows = st_cic_rows(np.random.default_rng(7), {"BENIGN": 250, "DDoS": 80, "PortScan": 60})
    ids = [["10.0.0.%d" % (i % 250), str(40000 + i), "192.168.1.%d" % (i % 9), "2026-07-04 10:%02d:00" % (i % 60)]
           for i in range(len(new_rows))]
    header = [" Source IP", " Source Port", " Destination IP", " Timestamp"] + _ST_CIC_COLUMNS
    for i, row in enumerate(new_rows):
        if i % 50 == 0:
            row[-1] = '"=SUM(1,2)"'  # properly quoted CSV field that looks like a formula
    _write_cic(root / "new" / "cic_traffic_to_score.csv", [a + b for a, b in zip(ids, new_rows)], header=header)
    paths["holdout"] = root / "new" / "cic_holdout.csv"
    paths["to_score"] = root / "new" / "cic_traffic_to_score.csv"
    return paths


@dataclass
class _SelfTest:
    root: Path
    paths: dict[str, Path] = field(default_factory=dict)
    project: Optional[Path] = None
    specs: list[FileSpec] = field(default_factory=list)
    groups: list[Group] = field(default_factory=list)
    parquet: bool = True        # pyarrow usable (see parquet_support)
    parquet_reason: str = ""    # why not, when it is not

    def require_parquet(self) -> None:
        if not self.parquet:
            raise _SkipCheck(self.parquet_reason)

    def parquet_note(self) -> str:
        return "" if self.parquet else " (Parquet parts skipped: " + self.parquet_reason + ")"


def _st_ingest(ctx: _SelfTest, path: Path, overrides: Optional[Overrides] = None) -> tuple[list[FileSpec], list[Group]]:
    proposals = ctx.root / "proposals_scratch"
    proposals.mkdir(exist_ok=True)
    temp = ctx.root / "tmp_extract"
    temp.mkdir(exist_ok=True)
    discovery = discover_sources(path, temp)
    specs, _ = sniff_all(discovery.sources, overrides or Overrides(proposals_dir=proposals))
    groups = form_groups(specs)
    for group in groups:
        assign_roles(group)
    return specs, groups


def _by_name(specs: Sequence[FileSpec], fragment: str) -> FileSpec:
    for spec in specs:
        if spec.source.display.endswith(fragment):
            return spec
    raise AssertionError(f"no file ending with {fragment}")


def _st_basics(ctx: _SelfTest) -> str:
    source = Path(__file__).read_text(encoding="utf-8") if Path(__file__).is_file() else ""
    if not (source):
        raise AssertionError("cannot read the script source")
    if not (all(ord(ch) < 128 for ch in source)):
        raise AssertionError("script contains non-ASCII characters")
    if not (not any(line != line.rstrip() for line in source.splitlines())):
        raise AssertionError("script has trailing whitespace")
    for category in set(LABEL_MAP.values()) | {c for _, c in LABEL_KEYWORD_RULES}:
        if not (category in CATEGORIES):
            raise AssertionError(f"label map uses unknown category {category}")
        if not (category in KNOWLEDGE_BASE):
            raise AssertionError(f"knowledge base lacks {category}")
    return "pure ASCII, no trailing whitespace, taxonomy consistent"


def _st_names(ctx: _SelfTest) -> str:
    if not (normalize_name(" Flow Bytes/s") == "flow_bytes_s"):
        raise AssertionError
    if not (unique_names(["fwd_header_length", "a", "fwd_header_length"]) == ["fwd_header_length", "a", "fwd_header_length_2"]):
        raise AssertionError
    canon = canonical_names([normalize_name(n) for n in ("Destination Port", "Dst Port", "dport")])
    if not (canon[0] == "dst_port"):
        raise AssertionError(canon)
    if not ([_ALIAS_LOOKUP[normalize_name(n)] for n in ("Destination Port", "Dst Port", "dport")] == ["dst_port"] * 3):
        raise AssertionError
    if not (canonical_names(["tot_fwd_pkts"]) == ["total_fwd_packets"]):
        raise AssertionError
    return "normalization, duplicates and aliases (Destination Port, Dst Port, dport -> dst_port)"


def _st_labels(ctx: _SelfTest) -> str:
    cases = {"normal.": ("benign", "benign"), "BENIGN": ("benign", "benign"), "smurf.": ("dos", "map"),
             "Web Attack \u2013 Brute Force": ("web_attack", "map"), "Web Attack \ufffd XSS": ("web_attack", "map"),
             "Web Attack \x96 Sql Injection": ("web_attack", "map"), "PortScan": ("probe", "map"),
             "Bot": ("malware", "map"), "guess_passwd": ("brute_force", "map"), "anomaly": ("malicious", "generic"),
             "SlowFlood-X": ("dos", "keyword"), "zz_mystery": ("unknown_attack", "unmapped"),
             "phf.": ("unauthorized_access", "map"), "worm": ("unauthorized_access", "map"),
             "httptunnel": ("unauthorized_access", "map"), "c2": ("malware", "map"),
             "C2-Beacon": ("malware", "keyword"), "Worms": ("malware", "map")}
    for raw, expected in cases.items():
        got = classify_label(normalize_label(raw))
        if not (got == expected):
            raise AssertionError(f"{raw!r} -> {got}, expected {expected}")
    if not (normalize_label(1.0) == "1" and normalize_label(float("nan")) is None):
        raise AssertionError
    if not (is_label_proxy_name("classnum") and is_label_proxy_name("label_id") and is_label_proxy_name("difficulty")):
        raise AssertionError
    if not (not is_label_proxy_name("num_failed_logins") and not is_label_proxy_name("service")):
        raise AssertionError
    return (f"{len(cases)} raw labels mapped (KDD periods, mis-encoded CIC dashes, R2L/U2R names, c2, keyword "
            "fallback, unmapped); class-code names recognized")


def _st_delimiters(ctx: _SelfTest) -> str:
    for delimiter, name in ((",", ","), ("\t", "\t"), (";", ";"), ("|", "|"), (" ", "whitespace")):
        lines = [delimiter.join(["a", "b", "c"]), delimiter.join(["1", "2", "3"]), delimiter.join(["4", "5", "6"])]
        found, _ = detect_delimiter(lines)
        if not (found == name):
            raise AssertionError(f"{name!r} detected as {found!r}")
    if not (detect_header([[" Destination Port", " Flow Duration", " Label"], ["80", "10", "BENIGN"]])[0]):
        raise AssertionError
    if not (not detect_header([["0", "tcp", "http", "SF", "181"], ["0", "tcp", "smtp", "SF", "239"]])[0]):
        raise AssertionError
    if not (detect_encoding("caf\u00e9".encode("utf-8"))[0] == "utf-8"):
        raise AssertionError
    if not (detect_encoding("x\u2013y".encode("cp1252"))[0] == "cp1252"):
        raise AssertionError
    if not (detect_encoding(codecs.BOM_UTF8 + b"a,b")[0] == "utf-8-sig"):
        raise AssertionError
    return "comma, tab, semicolon, pipe, whitespace; header vs headerless; UTF-8/BOM/CP1252"


def _st_kdd_layouts(ctx: _SelfTest) -> str:
    specs, groups = _st_ingest(ctx, ctx.paths["data"])
    ctx.specs, ctx.groups = specs, groups
    kdd = _by_name(specs, "kddcup.data")
    if not (kdd.layout == "kdd_labeled" and not kdd.has_header):
        raise AssertionError((kdd.layout, kdd.has_header))
    nsl = _by_name(specs, "KDDTrain+.txt")
    if not (nsl.layout == "nsl_kdd"):
        raise AssertionError(nsl.layout)
    if not (any(d["column"] == "difficulty" and "metadata" in d["reason"] for d in nsl.dropped)):
        raise AssertionError("difficulty kept")
    unlabeled = _by_name(specs, "kddcup.testdata.unlabeled")
    if not (unlabeled.layout == "kdd_unlabeled" and unlabeled.status == "unlabeled"):
        raise AssertionError(unlabeled.status)
    arff = _by_name(specs, "KDDTrain+.arff")
    if not (arff.fmt == "arff" and arff.status == "ok" and arff.label == "class"):
        raise AssertionError((arff.fmt, arff.status))
    names = _by_name(specs, "kddcup.data_10_percent")
    if not (names.status == "ok"):
        raise AssertionError
    kdd_group = next(g for g in groups if g.gid == "kdd")
    expected = {"KDD99", "nsl_kdd"} | ({"NSL-KDD-parquet"} if ctx.parquet else set())
    if not ({s.dataset for s in kdd_group.specs} >= expected):
        raise AssertionError
    roles = {name: _by_name(specs, name).role for name in
             ("KDD99/corrected", "kddcup.data.corrected", "kddcup.data_10_percent_corrected", "KDD99/kddcup.data")}
    if not (roles == {"KDD99/corrected": "test", "kddcup.data.corrected": "train",
                     "kddcup.data_10_percent_corrected": "train", "KDD99/kddcup.data": "train"}):
        raise AssertionError(roles)
    if not ctx.parquet:
        return ("KDD Cup 1999 (42 cols), NSL-KDD (43, difficulty dropped), unlabeled (41), ARFF parsed; only "
                "'corrected' is a test file" + ctx.parquet_note())
    parquet = _by_name(specs, "KDDTrain.parquet")
    if not (parquet.fmt == "parquet" and parquet.label == "class"):
        raise AssertionError((parquet.fmt, parquet.label))
    if not ("classnum" not in parquet.features):
        raise AssertionError("classnum must never be a feature")
    if not (any(d["column"] == "classnum" and "label proxy" in d["reason"] for d in parquet.dropped)):
        raise AssertionError(parquet.dropped)
    return ("KDD Cup 1999 (42 cols), NSL-KDD (43, difficulty dropped), unlabeled (41), ARFF parsed; only 'corrected' "
            "is a test file; Parquet NSL-KDD's classnum dropped as a label proxy")


def _st_duplicates(ctx: _SelfTest) -> str:
    group = next(g for g in ctx.groups if g.gid == "kdd")
    collected: dict[str, FileData] = {}
    read_group_files(group, keep_sample=True, collected=collected)
    excluded = {e["file"].split("/")[-1].split("!")[-1]: e["reason"] for e in group.excluded}
    for name in ("KDDTrain+_20Percent.txt", "KDDTest-21.txt", "KDDTrain+.arff", "KDDTest+.arff",
                 "kddcup.data_10_percent", "kddcup.data_10_percent_corrected"):
        if not (any(k.endswith(name) for k in excluded)):
            raise AssertionError(f"{name} was not skipped as a duplicate")
    full_copies = [k for k in excluded if k in ("kddcup.data", "kddcup.data.gz", "kddcup.data.corrected")]
    if not (len(full_copies) == 2):
        raise AssertionError(f"two of the three full KDD copies should be skipped: {full_copies}")
    leak = excluded.get("kddcup.testdata.labeled_copy", "")
    if not (leak.startswith("leakage")):
        raise AssertionError(f"a test-named copy of training data must be excluded as leakage: {leak!r}")
    if not (all(r.startswith(("duplicate", "leakage")) for r in excluded.values())):
        raise AssertionError(excluded)
    kept_arff = [fd for fd in group.files if fd.spec.fmt == "arff"]
    if not (not kept_arff):
        raise AssertionError("the .arff copy was preferred over the .txt with attack labels")
    smurf = sum(fd.label_counts.get("smurf", 0) for fd in group.files)
    kept = sum(int((fd.sample["__label__"] == "smurf").sum()) for fd in group.files if fd.sample is not None)
    if not (kept < smurf):
        raise AssertionError("duplicate smurf records were not removed")
    roles = {fd.spec.source.display.split("/")[-1].split("!")[-1]: fd.spec.role for fd in group.files}
    if not (roles.get("corrected") == "test" and roles.get("KDDTest+.txt") == "test"):
        raise AssertionError(roles)
    assemble_group(group)
    ctx.groups = [group]
    return (f"{len(excluded)} copies, subsets and leaky files skipped; official splits honored; "
            f"{smurf - kept} duplicate smurf rows dropped")


def _st_leakage(ctx: _SelfTest) -> str:
    group = ctx.groups[0]
    if not (group.train is not None and not group.skip_reason):
        raise AssertionError(group.skip_reason)
    train_h = group.train["__fhash__"].to_numpy(dtype=np.uint64)
    # No training record repeats another dataset's test records (KDD Cup 1999
    # and NSL-KDD share records); overlap with a dataset's own official test
    # file is part of that benchmark and stays.
    for dataset in pd.unique(group.train["__dataset__"]):
        mine = group.train.loc[group.train["__dataset__"] == dataset, "__fhash__"].to_numpy(dtype=np.uint64)
        others = group.test.loc[group.test["__dataset__"] != dataset, "__fhash__"].to_numpy(dtype=np.uint64)
        if not (np.intersect1d(mine, others).size == 0):
            raise AssertionError(f"{dataset} training rows repeat another dataset's test rows")
    if not (np.intersect1d(group.val["__fhash__"].to_numpy(dtype=np.uint64), train_h).size == 0):
        raise AssertionError("train/validation overlap")
    if not (group.leakage.get("train_rows_matching_test", 0) > 0):
        raise AssertionError("shared KDD/NSL records were not detected")
    if not ("train_rows_matching_own_test" in group.leakage):
        raise AssertionError(group.leakage)
    removed = sum(t.get("leakage", 0) for t in group.cleaning.values())
    if not (removed >= group.leakage["train_rows_matching_test"]):
        raise AssertionError((removed, group.leakage))
    check = feature_hash(group.test, group.model_features)
    if not (np.array_equal(check, group.test["__fhash__"].to_numpy(dtype=np.uint64))):
        raise AssertionError("hashes must use the model features")
    for banned in ("difficulty", "classnum", "label", "class", "__file__", "__dataset__"):
        if not (banned not in group.model_features):
            raise AssertionError(f"{banned} reached the model features")
    if not (group.train.duplicated(subset=["__dataset__", "__fhash__", "__raw__"]).sum() == 0):
        raise AssertionError("training duplicates")
    official = group.test[group.test["__file__"].str.endswith("KDDTest+.txt")]
    if not (len(official) == 627):
        raise AssertionError(f"the official NSL-KDD test file must stay whole (627 rows), got {len(official)}")
    novel = set(group.test["__raw__"]) - set(group.train["__raw__"])
    if not ({"mscan", "apache2", "phf", "httptunnel"} <= novel):
        raise AssertionError(novel)
    if not (not group.untrained_test_classes):
        raise AssertionError(f"every test category should have training rows: {group.untrained_test_classes}")
    # What the official test files keep, counted for the report: repeats
    # inside NSL-KDD's test file (25 planted copies, plus any the generator
    # made; the difficulty column is metadata, not part of a record) and the
    # KDD Cup 1999 training records its own test file repeats (60 planted).
    with zipfile.ZipFile(ctx.paths["data"] / "nsl_kdd.zip") as archive:
        published = pd.read_csv(io.BytesIO(archive.read("NSL-KDD/KDDTest+.txt")), header=None)
    expected_repeats = int(published.iloc[:, :-1].duplicated().sum())
    nsl, kdd = group.cleaning["nsl_kdd"], group.cleaning["KDD99"]
    if not (nsl["test_rows"] == 627 and nsl["test_repeats"] == expected_repeats and expected_repeats >= 25):
        raise AssertionError((dict(nsl), expected_repeats))
    if not (0 < kdd["training_rows_in_own_test"] <= 60 and kdd["training_rows"] > 0):
        raise AssertionError(dict(kdd))
    fit = pd.concat([group.train, group.val])
    if not (group.leakage["train_rows_matching_own_test"] == sum(
            group.cleaning[d].get("training_rows_in_own_test", 0) for d in group.official if group.official[d])):
        raise AssertionError(group.leakage)
    if not (np.isin(fit.loc[fit["__dataset__"] == "KDD99", "__fhash__"].to_numpy(dtype=np.uint64),
                    group.test.loc[group.test["__dataset__"] == "KDD99", "__fhash__"].to_numpy(dtype=np.uint64)).any()):
        raise AssertionError("the planted overlap with KDD Cup 1999's own test file should stay in its training data")
    return (f"{group.leakage['train_rows_matching_test']} records shared with the other dataset's test file dropped "
            f"from training; {group.leakage['train_rows_matching_own_test']} overlapping their own official test file "
            f"kept and counted ({kdd['training_rows_in_own_test']} for KDD Cup 1999); no train/validation overlap on "
            f"the model features; official test file kept whole (627 rows, {nsl['test_repeats']} repeats counted)")


def _st_cic(ctx: _SelfTest) -> str:
    old = SETTINGS["sniff_bytes"]
    SETTINGS["sniff_bytes"] = 4096  # force the CP1252 dash to appear after the sniffed head
    try:
        specs, groups = _st_ingest(ctx, ctx.paths["cic_dir"])
    finally:
        SETTINGS["sniff_bytes"] = old
    thursday = _by_name(specs, "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv")
    if not (thursday.encoding == "utf-8"):
        raise AssertionError("the sniffed head should look like UTF-8")
    if not ("fwd_header_length_2" in thursday.canon_names and "dst_port" in thursday.canon_names):
        raise AssertionError
    group = groups[0]
    if not (group.gid == "cic_flow"):
        raise AssertionError(group.gid)
    collected: dict[str, FileData] = {}
    read_group_files(group, keep_sample=True, collected=collected)
    data = collected[thursday.source.display]
    if not (thursday.encoding == "cp1252"):
        raise AssertionError("mid-file decode error did not switch to CP1252")
    if not (data.stats["blank_rows"] >= 50):
        raise AssertionError(data.stats)
    wednesday = next(fd for fd in group.files if "Wednesday" in fd.spec.source.display)
    if not (wednesday.stats["header_rows"] == 1):
        raise AssertionError(wednesday.stats)
    if not (any(fd.stats["inf_values"] > 0 for fd in group.files)):
        raise AssertionError("Infinity values were not counted")
    if not ("web_attack_brute_force" in data.label_counts):
        raise AssertionError(list(data.label_counts))
    assemble_group(group)
    if not (group.rare.get("action", "").startswith("merged")):
        raise AssertionError(group.rare)
    features, drops = group.model_features, group.training_drops
    if not (any(d["column"] == "fwd_header_length_2" and "identical" in d["reason"] for d in drops)):
        raise AssertionError(drops)
    numbers = group.train[[f for f in features if group.types[f] == "numeric"]].to_numpy(dtype=float)
    if not (not np.isinf(numbers).any()):
        raise AssertionError("infinite values reached the training data")
    return ("leading spaces, duplicate column dropped, Infinity -> missing, 50 blank rows and 1 repeated header "
            "removed, CP1252 restart, rare Infiltration/Heartbleed merged")


def _st_unsw(ctx: _SelfTest) -> str:
    specs, groups = _st_ingest(ctx, ctx.paths["data"] / "UNSW-NB15")
    spec = specs[0]
    if not (spec.label == "attack_cat" and spec.binary_col == "label"):
        raise AssertionError((spec.label, spec.binary_col))
    if not (spec.benign_values == ["0"]):
        raise AssertionError(spec.benign_values)
    if not ("label" not in spec.features and "id" not in spec.features):
        raise AssertionError
    if not (groups[0].official.get("UNSW-NB15")):
        raise AssertionError("training-set/testing-set split not honored")
    return "attack_cat used as label, 0/1 column dropped (benign=0 cross-checked), id dropped, official split"


def _st_uncertain(ctx: _SelfTest) -> str:
    proposals = ctx.root / "proposals_uncertain"
    proposals.mkdir(exist_ok=True)
    threat_dir = ctx.paths["data"] / "ThreatLogs"
    specs, _ = _st_ingest(ctx, threat_dir, Overrides(proposals_dir=proposals))
    spec = specs[0]
    if not (spec.status == "uncertain"):
        raise AssertionError((spec.status, spec.label, spec.label_confidence))
    if not ({c["column"] for c in spec.candidates[:3]} >= {"category", "verdict"}):
        raise AssertionError(spec.candidates)
    files = list(proposals.glob("layout_*.json"))
    if not (len(files) == 1 and not json.loads(files[0].read_text())["confirmed"]):
        raise AssertionError
    dropped = {d["column"] for d in spec.dropped}
    if not ({"src_address", "dst_address", "timestamp", "url"} <= dropped):
        raise AssertionError(dropped)
    if not ({"url__sql", "url__len", "url__special"} <= set(spec.features)):
        raise AssertionError(spec.features)
    confirmed, _ = _st_ingest(ctx, threat_dir, Overrides(label_column="verdict", proposals_dir=proposals))
    if not (confirmed[0].status == "ok" and confirmed[0].label == "verdict"):
        raise AssertionError
    if not ("category" not in confirmed[0].features):
        raise AssertionError("a second label-like column must not become a feature")
    saved = json.loads(files[0].read_text())
    if not (saved["confirmed"] and saved["label_column"] == "verdict"):
        raise AssertionError
    reused, _ = _st_ingest(ctx, threat_dir, Overrides(proposals_dir=proposals))
    if not (reused[0].status == "ok" and reused[0].proposal_status == "confirmed"):
        raise AssertionError(reused[0].proposal_status)
    flows, _ = _st_ingest(ctx, ctx.paths["data"] / "Flows01", Overrides(proposals_dir=proposals))
    if not (flows[0].status == "uncertain" and "benign-value" in flows[0].reason):
        raise AssertionError(flows[0].reason)
    fixed, _ = _st_ingest(ctx, ctx.paths["data"] / "Flows01", Overrides(benign_value="0", proposals_dir=proposals))
    if not (fixed[0].status == "ok" and fixed[0].benign_values == ["0"]):
        raise AssertionError
    return "uncertain label stops with candidates; --label-column confirms and saves; reused; 0/1 needs --benign-value"


def _st_proposal_validation(ctx: _SelfTest) -> str:
    proposals = ctx.root / "proposals_bad"
    proposals.mkdir(exist_ok=True)
    threat_dir = ctx.paths["data"] / "ThreatLogs"
    specs, _ = _st_ingest(ctx, threat_dir, Overrides(proposals_dir=proposals))
    path = next(proposals.glob("layout_*.json"))
    good = json.loads(path.read_text())
    attacks = {
        "label not a column": {**good, "confirmed": True, "label_column": "__import__('os')"},
        "unknown key": {**good, "confirmed": True, "exec": "rm -rf /"},
        "wrong type": {**good, "confirmed": "yes"},
        "feature not in file": {**good, "confirmed": True, "label_column": "verdict", "feature_columns": ["../../etc"]},
    }
    def sniff_one() -> FileSpec:
        return sniff_all([specs[0].source], Overrides(proposals_dir=proposals))[0][0]

    for name, content in attacks.items():
        path.write_text(json.dumps(content))
        spec = sniff_one()
        if not (spec.status == "error" and "validation" in spec.reason):
            raise AssertionError(f"{name}: accepted ({spec.status})")
    path.write_text("{ not json")
    if not (sniff_one().status == "error"):
        raise AssertionError("invalid JSON accepted")
    path.write_text(" " * (SECURITY_LIMITS["max_proposal_bytes"] + 1))
    if not (sniff_one().status in ("error", "skipped")):
        raise AssertionError("oversized proposal accepted")
    return "bad keys, types, column names, invalid JSON and oversized proposals rejected"


def _st_preprocessing(ctx: _SelfTest) -> str:
    train = pd.DataFrame({"a": np.array([1, 1, 1, np.nan, 1], dtype=np.float32),
                          "b": np.array([1.0, np.inf, 3.0, 4.0, -np.inf]),
                          "p": pd.Series(["tcp", "udp", "tcp", np.nan, "tcp"], dtype=object)})
    other = pd.DataFrame({"a": np.array([100, 100, np.nan], dtype=np.float32), "b": [5.0, np.nan, 7.0],
                          "p": pd.Series(["icmp", "gre", np.nan], dtype=object)})
    prep = build_preprocessor(["a", "b"], ["p"], scale=True)
    prep.fit(train)
    medians = prep.named_transformers_["num"].named_steps["impute"].statistics_
    if not (medians[0] == 1.0 and medians[1] == 3.0):
        raise AssertionError(medians)
    out = prep.transform(other)
    if not (np.isfinite(out).all()):
        raise AssertionError("unseen categories or missing values produced non-finite output")
    frame = pd.DataFrame({"k": [1.0] * 6, "x": [1, 2, 3, 4, 5, 6.0], "x2": [1, 2, 3, 4, 5, 6.0],
                          "leak": ["a", "a", "a", "b", "b", "b"],
                          "__target__": ["benign", "benign", "benign", "dos", "dos", "dos"]})
    kept, drops = fit_column_drops(frame, ["k", "x", "x2", "leak"])
    reasons = {d["column"]: d["reason"] for d in drops}
    if not (kept == ["x"] and "constant" in reasons["k"] and "identical" in reasons["x2"] and "mirrors" in reasons["leak"]):
        raise AssertionError
    rng = np.random.default_rng(3)
    target = rng.choice(["benign", "dos", "probe", "malware"], 600)
    code = pd.Series(target).map({"benign": 0, "dos": 1, "probe": 2, "malware": 3}).to_numpy()
    proxy_frame = pd.DataFrame({"hardness": (code * 5 + rng.random(600)).astype(np.float32),
                                "bytes": (rng.lognormal(5, 1, 600) * (1 + code)).astype(np.float32),
                                "__target__": target, "__key__": rng.random(600)})
    kept, drops = fit_column_drops(proxy_frame, ["hardness", "bytes"])
    if not ("hardness" not in kept and "bytes" in kept):
        raise AssertionError((kept, drops))
    if not (any("label proxy" in d["reason"] for d in drops)):
        raise AssertionError
    text = pd.DataFrame({"url": ["/a", "/s?q=1' OR 1=1--", "<script>alert(1)</script>", None]})
    derived = coerce_features(text, ["url__len", "url__sql", "url__xss"], {})
    if not (derived["url__len"].tolist() == [2.0, 16.0, 25.0, 0.0]):
        raise AssertionError(derived["url__len"].tolist())
    if not (derived["url__sql"].tolist()[1] >= 1):
        raise AssertionError(derived["url__sql"].tolist())
    if not (derived["url__xss"].tolist()[2] >= 1 and derived["url__xss"].tolist()[0] == 0):
        raise AssertionError
    from sklearn.exceptions import ConvergenceWarning

    sink: list[str] = []
    with quiet_warnings(sink, "Linear SVM"):
        warnings.warn("Liblinear failed to converge", ConvergenceWarning)
    if not (sink and "Linear SVM" in sink[0]):
        raise AssertionError(sink)
    return ("fit on training rows only; inf -> missing -> imputed; unseen categories handled; constant, duplicate, "
            "mirror and label-proxy columns dropped; URL features derived; convergence warnings surfaced")


def _st_archives(ctx: _SelfTest) -> str:
    base = ctx.root / "archives"
    base.mkdir(exist_ok=True)
    temp = ctx.root / "tmp_archives"
    temp.mkdir(exist_ok=True)
    payload = "a,b,label\n1,2,normal\n3,4,smurf\n"
    with zipfile.ZipFile(base / "traversal.zip", "w") as zf:
        zf.writestr("../../escape.csv", payload)
        zf.writestr("/abs/path.csv", payload)
        zf.writestr("ok/inside.csv", payload)
    result = discover_sources(base / "traversal.zip", temp)
    reasons = " ".join(s["reason"] for s in result.skipped)
    if not ("path traversal" in reasons and "absolute path" in reasons):
        raise AssertionError(reasons)
    if not (len(result.sources) == 1 and not (ctx.root / "escape.csv").exists()):
        raise AssertionError
    if not (all(Path(s.path).resolve().parent == temp.resolve() for s in result.sources)):
        raise AssertionError
    bomb = base / "bomb"
    bomb.mkdir(exist_ok=True)
    with zipfile.ZipFile(bomb / "bomb.zip", "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("zeros.csv", b"0" * (40 * 1024 * 1024))
    try:
        discover_sources(bomb / "bomb.zip", temp)
        raise AssertionError("zip bomb accepted")
    except SecurityLimitError:
        pass
    gz = base / "gzbomb"
    gz.mkdir(exist_ok=True)
    (gz / "zeros.csv.gz").write_bytes(gzip.compress(b"0" * (40 * 1024 * 1024)))
    source = discover_sources(gz / "zeros.csv.gz", temp).sources[0]
    try:
        with open_source_binary(source) as stream:
            while stream.read(1024 * 1024):
                pass
        raise AssertionError("gzip bomb accepted")
    except SecurityLimitError:
        pass
    many = base / "many"
    many.mkdir(exist_ok=True)
    old = SECURITY_LIMITS["max_archive_members"]
    SECURITY_LIMITS["max_archive_members"] = 5
    try:
        with zipfile.ZipFile(many / "many.zip", "w") as zf:
            for i in range(6):
                zf.writestr(f"f{i}.csv", payload)
        try:
            discover_sources(many / "many.zip", temp)
            raise AssertionError("member-count limit not enforced")
        except SecurityLimitError:
            pass
    finally:
        SECURITY_LIMITS["max_archive_members"] = old
    return "path traversal and absolute members skipped; zip bomb, gzip bomb and member-count limits enforced"


def _st_limits(ctx: _SelfTest) -> str:
    base = ctx.root / "limits"
    base.mkdir(exist_ok=True)
    wide = ",".join(f"c{i}" for i in range(SECURITY_LIMITS["max_columns"] + 5))
    (base / "wide.csv").write_text(wide + "\n" + ",".join("1" for _ in range(SECURITY_LIMITS["max_columns"] + 5)) + "\n")
    specs, _ = _st_ingest(ctx, base / "wide.csv")
    if not (specs[0].status == "skipped" and "columns" in specs[0].reason):
        raise AssertionError(specs[0].reason)
    (base / "rows.csv").write_text("x,y,label\n" + "".join(f"{i},{i % 7},normal\n" for i in range(500)))
    specs, _ = _st_ingest(ctx, base / "rows.csv")
    old = SECURITY_LIMITS["max_rows_per_file"]
    SECURITY_LIMITS["max_rows_per_file"] = 120
    try:
        stats = _new_stats()
        total = sum(len(chunk) for chunk in iter_raw_chunks(specs[0], stats))
    finally:
        SECURITY_LIMITS["max_rows_per_file"] = old
    if not (total == 120 and stats["truncated"] == 1):
        raise AssertionError((total, stats))
    old_size = SECURITY_LIMITS["max_input_file_bytes"]
    SECURITY_LIMITS["max_input_file_bytes"] = 100
    try:
        result = discover_sources(base / "rows.csv", ctx.root / "tmp_extract")
    finally:
        SECURITY_LIMITS["max_input_file_bytes"] = old_size
    if not (not result.sources and "limit" in result.skipped[0]["reason"]):
        raise AssertionError
    try:
        checked_output_path(ctx.root.parent / "outside_selftest.txt")
        raise AssertionError("write outside the allowed folders was not refused")
    except SecurityLimitError:
        pass
    return "column cap, row cap (stops at 120) and file-size cap enforced; writes outside the project refused"


def _st_outputs(ctx: _SelfTest) -> str:
    path = ctx.root / "csv_injection.csv"
    write_csv(pd.DataFrame({"label": ["=cmd|' /C calc'!A0", "+1+1", "-2+3", "@SUM(A1)", "normal"],
                            "value": [-1, 2, 3, 4, 5]}), path)
    back = pd.read_csv(path, dtype=str)
    if not (back["label"].tolist()[:4] == ["'=cmd|' /C calc'!A0", "'+1+1", "'-2+3", "'@SUM(A1)"]):
        raise AssertionError(back["label"].tolist())
    if not (back["value"].tolist()[0] == "-1"):
        raise AssertionError("numbers must stay numbers")
    escaped = esc('<script>alert("x")</script>')
    if not ("<script>" not in escaped and "&lt;script&gt;" in escaped):
        raise AssertionError
    data = ctx.root / "pickles"
    data.mkdir(exist_ok=True)
    marker = ctx.root / "PICKLE_WAS_LOADED"

    class _Payload:
        def __reduce__(self) -> tuple[Any, ...]:
            return (open, (str(marker), "w"))

    # Only to create test files that the tool must refuse to load.
    import pickle  # nosec B403

    (data / "model.pkl").write_bytes(pickle.dumps(_Payload()))
    (data / "weights.joblib").write_bytes(pickle.dumps(_Payload()))
    result = discover_sources(data, ctx.root / "tmp_extract")
    if not (not result.sources and len(result.skipped) == 2 and not marker.exists()):
        raise AssertionError
    return "formula prefixes neutralized (numbers untouched), HTML escaped, pickle files never loaded"


def _st_errors(ctx: _SelfTest) -> str:
    stream = io.StringIO()
    code = _run_main_capture(["inspect", "--project-dir", str(ctx.root / "proj_err"), "--data",
                              str(ctx.root / "does_not_exist")], stream)
    text = stream.getvalue()
    if not (code == 2 and "Data path not found" in text and "Traceback" not in text):
        raise AssertionError((code, text[-300:]))
    stream = io.StringIO()
    code = _run_main_capture(["inspect", "--debug", "--project-dir", str(ctx.root / "proj_err"), "--data",
                              str(ctx.root / "does_not_exist")], stream)
    if not (code == 2 and "Traceback" in stream.getvalue()):
        raise AssertionError("--debug should show the stack trace")
    return "clear message without a stack trace; --debug shows details"


def _run_main_capture(argv: list[str], stream: io.StringIO) -> int:
    """Run main() with console output captured (used by the self-test)."""
    global _CONSOLE_LEVEL_OVERRIDE
    original = sys.stdout
    previous = _CONSOLE_LEVEL_OVERRIDE
    try:
        sys.stdout = stream
        _CONSOLE_LEVEL_OVERRIDE = None
        code = main(argv)
    finally:
        sys.stdout = original
        _CONSOLE_LEVEL_OVERRIDE = previous
    return code


def _st_end_to_end(ctx: _SelfTest) -> str:
    project = ctx.root / "project"
    ctx.project = project
    stream = io.StringIO()
    code = _run_main_capture(["train", "--project-dir", str(project), "--data", str(ctx.paths["data"]),
                              "--label-column", "verdict", "--benign-value", "0", "--time-budget", "3",
                              "--max-rows-per-class", "300", "--rf-max-rows-per-class", "1500"], stream)
    log = stream.getvalue()
    if not (code == 0):
        raise AssertionError("train failed: " + log[-800:])
    if not ("command: train" in log):
        raise AssertionError("the run header must name the train command")
    runs = sorted((project / "results").glob("run_*"))
    if not (runs):
        raise AssertionError("no results folder")
    run = runs[-1]
    for name in ("report.html", "metrics.json", "metrics.csv", "model_comparison.csv", "run_config.json", "run.log"):
        if not ((run / name).is_file()):
            raise AssertionError(f"missing {name}")
    metrics = json.loads((run / "metrics.json").read_text())
    groups = metrics["groups"]
    for gid in ("kdd", "cic_flow", "unsw"):
        if not (groups.get(gid, {}).get("selected_model") in SUPERVISED_MODELS):
            raise AssertionError(f"{gid} not trained")
        models = groups[gid]["models"]
        for name in SUPERVISED_MODELS + ("isolation_forest", "dummy"):
            if not (models[name]["status"] == "ok"):
                raise AssertionError(f"{gid}/{name}: {models[name]['note']}")
        if not (groups[gid]["stop_rule"]):
            raise AssertionError("no stopping rule recorded")
        if not ((project / "models" / gid / "manifest.json").is_file()):
            raise AssertionError
    if not (groups["kdd"]["cross_dataset"]):
        raise AssertionError("cross-dataset results missing for KDD99 + NSL-KDD")
    kdd_rf = groups["kdd"]["models"]["random_forest"]["test"]
    if not ({"KDD99", "nsl_kdd"} <= set(kdd_rf["by_dataset"])):
        raise AssertionError("per-dataset test results missing")
    if not (groups["kdd"]["models"]["dummy"]["extra"].get("predicts") == "benign"):
        raise AssertionError("the baseline must predict the majority class of the uncapped training data")
    for gid in ("kdd", "cic_flow", "unsw"):
        if not (groups[gid]["chosen_fraction"] == 1.0):
            raise AssertionError(f"{gid}: cheap training should use all sampled rows")
        models = groups[gid]["models"]
        if not (models["random_forest"]["train_rows"] > models["svm"]["train_rows"]):
            raise AssertionError(f"{gid}: Random Forest should train on more rows than the SVM")
        threshold = groups[gid]["alert_threshold"]
        if not (0.0 < threshold["threshold"] <= 0.5 and threshold["reason"]):
            raise AssertionError(threshold)
        combo, rf_test = models["rf_plus_iforest"]["test"]["binary"], models["random_forest"]["test"]["binary"]
        if not (combo["detection_rate"] >= rf_test["detection_rate"] - 1e-12):
            raise AssertionError("the OR detector cannot detect less")
        if not (combo["false_positive_rate"] >= rf_test["false_positive_rate"] - 1e-12):
            raise AssertionError
    kdd_threshold = groups["kdd"]["alert_threshold"]
    if not (set(kdd_threshold["datasets"]) == {"KDD99", "nsl_kdd"} | ({"NSL-KDD-parquet"} if ctx.parquet else set())):
        raise AssertionError(list(kdd_threshold["datasets"]))
    for name, entry in kdd_threshold["datasets"].items():
        if not (entry["source"].startswith(f"{name}'s held-out attack types")):
            raise AssertionError(entry["source"])
        if not (entry["weighting"] == "each attack type weighted equally" and entry["selection_attack_types"] >= 2):
            raise AssertionError
        if not (0.0 < entry["threshold"] <= 0.5 and entry["selection"]["false_positive_rate"] <= 0.1 + 1e-9):
            raise AssertionError(entry)
    if not (kdd_threshold["source"].startswith("all of the group's held-out attack types") and kdd_threshold["role"]):
        raise AssertionError
    cic_threshold = groups["cic_flow"]["alert_threshold"]["datasets"]["CIC-IDS2017"]
    if not (cic_threshold["source"].startswith("CIC-IDS2017's validation data")):
        raise AssertionError(cic_threshold["source"])
    if not (cic_threshold["weighting"] == "each record weighted equally"):
        raise AssertionError
    for row in metrics["headline"]:
        group = groups[row["group"]]
        if not (row["threshold"] == group["alert_threshold"]["datasets"][row["dataset"]]["threshold"]):
            raise AssertionError(row)
        combo = group["models"]["rf_plus_iforest"]["test"]["by_dataset"][row["dataset"]]["binary"]
        if not ((row["rf_if_accuracy"], row["rf_if_detection_rate"]) == (combo["accuracy"], combo["detection_rate"])):
            raise AssertionError
    kdd_manifest = json.loads((project / "models" / "kdd" / "manifest.json").read_text())
    if not (kdd_manifest["models"]["random_forest"]["extra"]["thresholds"] == \
        {name: entry["threshold"] for name, entry in kdd_threshold["datasets"].items()}):
        raise AssertionError
    if not (metrics["evaluation"] == "official split" and {"KDD99", "nsl_kdd"} <= {h["dataset"] for h in metrics["headline"]}):
        raise AssertionError
    comparison = pd.read_csv(run / "model_comparison.csv")
    if not ({"binary_accuracy", "binary_f1", "multiclass_macro_f1"} <= set(comparison.columns)):
        raise AssertionError
    iso = comparison[(comparison["group"] == "kdd") & (comparison["model"] == "isolation_forest")]
    if not (iso["multiclass_macro_f1"].isna().all() and iso["binary_accuracy"].notna().all()):
        raise AssertionError
    if not (groups["kdd"]["models"]["rules"]["status"] == "ok"):
        raise AssertionError("rules should apply to KDD features")
    threat = next(g for g in groups.values() if "ThreatLogs" in g["datasets"])
    if not (threat["unmapped_labels"]):
        raise AssertionError("unmapped labels were not listed")
    if not ("source-port range of src_port" in {row["family"] for row in threat["feature_family_selection"]}):
        raise AssertionError("the source-port range must be derived and tested by cross-validation")
    if not ("src_port" not in threat["features"]):
        raise AssertionError("the raw source port must never be a feature")
    if not ("malware" in threat["classes"]):
        raise AssertionError(threat["classes"])
    if not (threat["feature_family_selection"]):
        raise AssertionError("derived feature families must be evaluated by cross-validation")
    flows = next(g for g in groups.values() if "Flows01" in g["datasets"])
    if not (flows["label_mode"] == "binary"):
        raise AssertionError(flows["label_mode"])
    report = (run / "report.html").read_text(encoding="utf-8")
    if not ("<script>alert(1)" not in report and "&lt;script&gt;alert(1)" in report):
        raise AssertionError("label text not escaped")
    if not ("Headline results" in report and "How it was tested" in report and "data:image/png;base64," in report):
        raise AssertionError
    if not ('colspan="2"><span class="nw">Random Forest</span> + <span class="nw">Isolation Forest</span></th>'
            in report):
        raise AssertionError("headline table lacks the combined detector")
    # The ten-column headline table must fit a printed page: its headers wrap
    # at spaces (never inside a hyphenated word) and print smaller.
    if not (".headline th { white-space: normal" in report and '<span class="nw">False-positive</span> rate' in report):
        raise AssertionError
    if not ("When the predict command cannot tell which dataset a file comes from" in report):
        raise AssertionError
    if not ("Accuracy trend: skipped" in report):
        raise AssertionError("one run cannot make a trend")
    if not (report.count("<details>") >= 8 and "Recommended responses" in report):
        raise AssertionError("appendix sections missing")
    for dataset in ("KDD99", "nsl_kdd", "CIC-IDS2017"):
        if not (f">{dataset}</h2>" in report):
            raise AssertionError(f"no section for {dataset}")
    if not ("overflow-wrap: anywhere" not in report and "overflow-wrap: break-word" in report):
        raise AssertionError
    if not ("white-space: nowrap" in report.split(".pill")[1][:200]):
        raise AssertionError(".pill must not wrap")
    plain = html.unescape(report)
    if not ("Data cleaning and standardization" in plain and "Conflicting records resolved" in plain):
        raise AssertionError("cleaning table")
    if not ('<div class="cleaning">' in report and ".cleaning th { white-space: normal" in report):
        raise AssertionError("must fit a page")
    if not ("Removed by the leakage guard" in plain and "Column names are standardized" in plain):
        raise AssertionError
    if not ("Random Forest trained on all of its training rows after the row caps in every group" in plain):
        raise AssertionError
    for gid in ("kdd", "cic_flow", "unsw"):
        if not (groups[gid]["stop_rule"] in ("row caps", "all available data")):
            raise AssertionError(groups[gid]["stop_rule"])
        for dataset in groups[gid]["datasets"]:
            if not (groups[gid]["cleaning"][dataset]["rows"] > 0):
                raise AssertionError((gid, dataset, groups[gid]["cleaning"]))
        if not ("false_positive_sources" in groups[gid]):
            raise AssertionError
    # Never-seen statements follow the counts, dataset by dataset.
    for row in metrics["headline"]:
        group = groups[row["group"]]
        if group["official_split"].get(row["dataset"]):
            found = (group["models"]["random_forest"]["test"]["by_dataset"][row["dataset"]].get("novel_attacks")
                     or {}).get("rows") or 0
            mention = f"{row['dataset']}'s test file includes attack types never seen in training"
            if not ((mention in plain) == (found >= int(SETTINGS["novel_min_rows"]))):
                raise AssertionError((row["dataset"], found))
    if not ("url_sql_injection" in threat["rules_used"] and threat["models"]["rules"]["status"] == "ok"):
        raise AssertionError("signature rules must run on the web request columns")
    charts = list((run / "charts").glob("*.png"))
    if not (len(charts) >= 15):
        raise AssertionError(f"only {len(charts)} charts")
    rf_kdd = groups["kdd"]["models"]["random_forest"]["test"]
    if not (rf_kdd["macro_f1"] > 0.5):
        raise AssertionError(f"Random Forest learned nothing on KDD (macro-F1 {rf_kdd['macro_f1']:.3f})")
    dummy = groups["cic_flow"]["models"]["dummy"]["test"]["macro_f1"]
    rf_cic = groups["cic_flow"]["models"]["random_forest"]["test"]["macro_f1"]
    if not (rf_cic > dummy):
        raise AssertionError("Random Forest should beat the majority-class baseline")
    # The final models: training plus validation data, saved and reported as such.
    for gid in ("kdd", "cic_flow", "unsw"):
        final = groups[gid]["final_training"]
        if not ({"random_forest", "isolation_forest", "mlp"} <= set(final["retrained"])
                and final["kept_from_selection"] == ["svm"]):
            raise AssertionError((gid, final))
        split = groups[gid]["split_counts"]
        rows = sum(c["final_training"] for c in split)
        if not (groups[gid]["models"]["random_forest"]["train_rows"] == rows == final["rows"]
                and rows > sum(c["train"] for c in split)):
            raise AssertionError((gid, rows, final["rows"]))
        saved = json.loads((project / "models" / gid / "manifest.json").read_text())["models"]
        if not (saved["random_forest"]["trained_on"] == FINAL_DATA and saved["svm"]["trained_on"] == SELECTION_DATA):
            raise AssertionError(gid)
    sizes = groups["cic_flow"]["split_sizes"]["CIC-IDS2017"]
    if not (abs(sizes["test"] / sum(sizes.values()) - 0.20) < 0.01):
        raise AssertionError(f"CIC-IDS2017 should be split 80/20: {sizes}")
    for gid, entry in groups.items():
        for name, model in (entry.get("models") or {}).items():
            for dataset, m in ((model.get("test") or {}).get("by_dataset") or {}).items():
                table = m.get("classification_report") or {}
                if not (all(table[c]["support"] > 0 for c in m.get("labels", []))):
                    raise AssertionError(f"{gid}/{name}/{dataset}: a class without test records was reported")
    if not ("split 80/20 at random into training and test records" in plain and "70/15/15" not in plain):
        raise AssertionError("the report must describe the 80/20 split")
    if not ("were retrained on training plus validation data" in plain
            and "The linear SVM keeps the model fit during selection" in plain):
        raise AssertionError("the report must say what the final models were trained on")
    nsl = groups["kdd"]["cleaning"]["nsl_kdd"]
    row = (f'<tr><td>nsl_kdd</td><td class="num">627</td><td class="num">{fmt_int(nsl["test_repeats"])} '
           f'({nsl["test_repeats"] / 627:.1%})</td>')
    if not ("What the official test files keep, as published" in plain and row in report):
        raise AssertionError("the official test files' repeats and training overlap must be shown")
    return (f"5 groups trained; KDD RF macro-F1 {rf_kdd['macro_f1']:.3f}; CIC RF {rf_cic:.3f} vs dummy {dummy:.3f}; "
            f"{len(charts)} charts; per-dataset results; true-majority baseline; final models on training plus "
            "validation data; report escaped")


def _st_evaluate_predict(ctx: _SelfTest) -> str:
    if not (ctx.project is not None):
        raise AssertionError("end-to-end training did not run")
    project = ctx.project
    stream = io.StringIO()
    code = _run_main_capture(["evaluate", "--project-dir", str(project), "--file", str(ctx.paths["holdout"]),
                              "--model", "all"], stream)
    if not (code == 0):
        raise AssertionError("evaluate failed: " + stream.getvalue()[-600:])
    run = sorted((project / "results").glob("evaluate_*"))[-1]
    evaluation = json.loads((run / "metrics.json").read_text())["evaluations"]
    if not ({e["model"] for e in evaluation} >= set(SUPERVISED_MODELS) | {"rf_plus_iforest"}):
        raise AssertionError([e["model"] for e in evaluation])
    if not (all(e["group"] == "cic_flow" for e in evaluation)):
        raise AssertionError
    stream = io.StringIO()
    code = _run_main_capture(["predict", "--project-dir", str(project), "--file", str(ctx.paths["to_score"]),
                              "--block-threshold", "0.8"], stream)
    if not (code == 0):
        raise AssertionError("predict failed: " + stream.getvalue()[-600:])
    run = sorted((project / "results").glob("predict_*"))[-1]
    alerts = pd.read_csv(run / "alerts.csv", dtype=str)
    if not (len(alerts) > 0):
        raise AssertionError("no alerts written")
    if not (set(alerts["recommended_action"]) <= {"alert", "block"} and "block" in set(alerts["recommended_action"])):
        raise AssertionError
    if not (alerts["src_ip"].notna().any()):
        raise AssertionError("identifier columns should appear in alerts for context")
    manifest_rf = json.loads((project / "models" / "cic_flow" / "manifest.json").read_text())["models"]["random_forest"]
    alert_threshold = manifest_rf["extra"]["threshold"]
    if not ((alerts["confidence"].astype(float) >= alert_threshold - 1e-6).all()):
        raise AssertionError("predict must flag by Random Forest's attack probability at the alert threshold")
    injected = alerts["label_in_file"].dropna()
    if not (not any(v.startswith("=") for v in injected)):
        raise AssertionError("formula injection in alerts.csv")
    used = json.loads((run / "predict_summary.json").read_text())["files"][0]
    if not (used["alert_threshold"] == alert_threshold and "unknown" in used["threshold_basis"]):
        raise AssertionError(used)
    rf_evaluation = next(e for e in evaluation if e["model"] == "random_forest")
    if not ("unknown" in rf_evaluation["threshold_basis"]):
        raise AssertionError(rf_evaluation["threshold_basis"])
    for dataset, expected in (("CIC-IDS2017", "CIC-IDS2017's own threshold"), ("no_such_dataset", "unknown")):
        stream = io.StringIO()
        code = _run_main_capture(["predict", "--project-dir", str(project), "--file", str(ctx.paths["to_score"]),
                                  "--dataset", dataset, "--max-rows", "40"], stream)
        if not (code == 0):
            raise AssertionError("predict --dataset failed: " + stream.getvalue()[-400:])
        latest_run = sorted((project / "results").glob("predict_*"), key=lambda p: p.stat().st_mtime)[-1]
        info = json.loads((latest_run / "predict_summary.json").read_text())["files"][0]
        if not (expected in info["threshold_basis"]):
            raise AssertionError((dataset, info["threshold_basis"]))
    model_dir = project / "models" / "cic_flow"
    manifest = json.loads((model_dir / "manifest.json").read_text())
    rf_file = model_dir / manifest["models"]["random_forest"]["file"]
    original = rf_file.read_bytes()
    try:
        rf_file.write_bytes(original + b"tamper")
        try:
            load_model(project / "models", "cic_flow", "random_forest", manifest)
            raise AssertionError("tampered model loaded")
        except SecurityLimitError:
            pass
    finally:
        rf_file.write_bytes(original)
    sio = _skops()
    evil = sio.dumps(FunctionTransformer(os.getcwd))
    evil_manifest = copy.deepcopy(manifest)
    evil_manifest["models"]["random_forest"] = {"saved": True, "file": "evil.skops", "sha256": sha256_bytes(evil)}
    (model_dir / "evil.skops").write_bytes(evil)
    try:
        load_model(project / "models", "cic_flow", "random_forest", evil_manifest)
        raise AssertionError("model with an untrusted type loaded")
    except SecurityLimitError:
        pass
    finally:
        (model_dir / "evil.skops").unlink()
    bad = copy.deepcopy(manifest)
    bad["models"]["random_forest"]["file"] = "../../outside.skops"
    if not (_validate_manifest(bad, "cic_flow")):
        raise AssertionError("manifest with a path outside the models folder accepted")
    model = load_model(project / "models", "cic_flow", "random_forest", manifest)
    if not (hasattr(model, "predict_proba")):
        raise AssertionError
    return (f"evaluate scored {len(evaluation)} models; predict wrote {len(alerts)} alerts (block and alert); "
            "tampered, untrusted-type and out-of-folder models refused")


def _st_threshold(ctx: _SelfTest) -> str:
    """The alert-threshold rule and flagging by total attack probability."""
    rng = np.random.default_rng(5)
    benign_low = rng.uniform(0.0, 0.05, 1000)
    easy = choose_threshold(rng.uniform(0.6, 1.0, 500), benign_low, 0.9, 0.1)
    if not (easy["threshold"] == 0.5 and easy["target_reached"]):
        raise AssertionError(easy)
    spread = np.r_[rng.uniform(0.55, 1.0, 400), rng.uniform(0.25, 0.45, 100)]
    lowered = choose_threshold(spread, benign_low, 0.9, 0.1)
    if not (lowered["threshold"] < 0.5 and lowered["target_reached"]):
        raise AssertionError(lowered)
    if not (lowered["at_threshold"]["detection_rate"] >= 0.9 and lowered["at_threshold"]["false_positive_rate"] <= 0.1):
        raise AssertionError
    if not (choose_threshold(spread, benign_low, 0.9, 0.1)["threshold"] >= 0.25):
        raise AssertionError("never lowered further than needed")
    noisy_benign = rng.uniform(0.0, 0.5, 1000)
    capped = choose_threshold(rng.uniform(0.0, 0.6, 500), noisy_benign, 0.9, 0.1)
    if not (not capped["target_reached"] and capped["at_threshold"]["false_positive_rate"] <= 0.1):
        raise AssertionError(capped)
    # The cap is already broken at 0.5: raise the threshold until it is met,
    # and say what that costs in detection on the selection data.
    attack_scores, noisy = rng.uniform(0.3, 1.0, 500), rng.uniform(0.0, 0.7, 1000)
    raised = choose_threshold(attack_scores, noisy, 0.9, 0.1)
    if not (raised["threshold"] > 0.5 and raised["at_threshold"]["false_positive_rate"] <= 0.1):
        raise AssertionError(raised)
    if not (raised["raised"]["cap_met"] and raised["raised"]["detection_cost"] > 0):
        raise AssertionError(raised)
    if not (raised["reason"].startswith("raised from 0.5 to") and "points of detection" in raised["reason"]):
        raise AssertionError(raised)
    one_lower = _rates(attack_scores, noisy, round(raised["threshold"] - 0.01, 2))
    if not (one_lower["false_positive_rate"] > 0.1):
        raise AssertionError("raised further than needed")
    hopeless = choose_threshold(rng.uniform(0.0, 1.0, 500), np.ones(1000), 0.9, 0.1)
    if not (hopeless["threshold"] == 0.99 and not hopeless["raised"]["cap_met"]):
        raise AssertionError(hopeless)
    # Benign records counted as often as they occurred: one benign pattern
    # that repeats 300 times and scores 0.6 decides the false-positive rate.
    benign_scores, counts = np.r_[0.6, np.zeros(99)], np.r_[300.0, np.ones(99)]
    if not (abs(_rates(np.ones(10), benign_scores, 0.5)["false_positive_rate"] - 0.01) < 1e-9):
        raise AssertionError
    weighted = _rates(np.ones(10), benign_scores, 0.5, benign_weights=counts)
    if not (abs(weighted["false_positive_rate"] - 300 / 399) < 1e-9):
        raise AssertionError(weighted)
    if not (choose_threshold(np.ones(10), benign_scores, 0.9, 0.1, benign_weights=counts)["threshold"] > 0.6):
        raise AssertionError
    floor = choose_threshold(np.r_[np.zeros(300), rng.uniform(0.5, 1.0, 200)], np.zeros(1000), 0.9, 0.1)
    if not (floor["threshold"] == 0.01 and not floor["target_reached"]):
        raise AssertionError(floor)
    if not ("lowest threshold the search tries" in floor["reason"] and "cap" not in floor["reason"]):
        raise AssertionError(floor["reason"])
    proba = np.array([[0.40, 0.35, 0.25], [0.80, 0.15, 0.05], [0.10, 0.20, 0.70]])
    pred, attack_p = flagged_predictions(proba, ["benign", "dos", "probe"], 0.5)
    if not (pred.tolist() == ["dos", "benign", "probe"] and np.allclose(attack_p, [0.60, 0.20, 0.90])):
        raise AssertionError((pred, attack_p))
    if not (flagged_predictions(proba, ["benign", "dos", "probe"], 0.7)[0].tolist() == ["benign", "benign", "probe"]):
        raise AssertionError
    return ("starts at 0.5, lowers only as needed, never past the false-positive cap; raised above 0.5 (with its "
            "detection cost) when the cap is broken there; repeated benign records counted as often as they occur; "
            "a record 60% likely to be some attack is flagged even when benign is its single most likely class")


def _st_derived(ctx: _SelfTest) -> str:
    """Service-port, user-agent and URL features, and cross-validated family selection."""
    ranges = coerce_features(pd.DataFrame({"src_port": [80, 1023, 5000, 32768, 49152, 65535, 70000, None]}),
                             ["src_port__range"], {})["src_port__range"].tolist()
    if not (ranges[:6] == [0.0, 0.0, 1.0, 2.0, 3.0, 3.0] and all(np.isnan(v) for v in ranges[6:])):
        raise AssertionError(ranges)
    frame = pd.DataFrame({"dst_port": [80, 758, np.nan, 3389],
                          "user_agent": ["sqlmap/1.8", "Mozilla/5.0 (Windows NT 10.0) Chrome/120.0", "curl/7.81.0", None],
                          "url": ["https://a.b/x/y?id=1&q=2", "https://a.b/backup.sql", None, "https://a.b/"]})
    out = coerce_features(frame, ["dst_port__common_service", "dst_port__well_known", "user_agent__ua_scanner",
                                  "user_agent__ua_tool", "user_agent__ua_browser", "url__path_depth",
                                  "url__query_params", "url__sensitive_path"], {})
    if not (out["dst_port__common_service"].tolist()[:2] == [1.0, 0.0] and np.isnan(out["dst_port__common_service"][2])):
        raise AssertionError
    if not (out["user_agent__ua_scanner"].tolist() == [1.0, 0.0, 0.0, 0.0]):
        raise AssertionError
    if not (out["user_agent__ua_tool"].tolist() == [0.0, 0.0, 1.0, 0.0] and out["user_agent__ua_browser"].tolist()[1] == 1.0):
        raise AssertionError
    if not (out["url__path_depth"].tolist()[0] == 2.0 and out["url__query_params"].tolist()[0] == 2.0):
        raise AssertionError
    if not (out["url__sensitive_path"].tolist()[1] >= 1.0):
        raise AssertionError
    rng = np.random.default_rng(9)
    n = 1500
    attack = rng.random(n) < 0.3
    port = np.where(attack & (rng.random(n) < 0.7), rng.integers(600, 900, n), rng.choice([22, 80, 443], n))
    train = pd.DataFrame({"bytes": rng.lognormal(8, 1, n).astype(np.float32),
                          "dst_port__common_service": np.isin(port, list(COMMON_SERVICE_PORTS)).astype(np.float32),
                          "url__path_depth": rng.integers(0, 4, n).astype(np.float32),
                          "__target__": np.where(attack, "dos", "benign"), "__key__": rng.random(n)})
    source_rng = np.random.default_rng(10)
    train["src_port__range"] = np.where(attack & (source_rng.random(n) < 0.6), 0.0,
                                        source_rng.integers(1, 4, n)).astype(np.float32)
    columns = ["bytes", "dst_port__common_service", "url__path_depth", "src_port__range"]
    types = {c: "numeric" for c in columns}
    kept, evidence = select_feature_families(train, columns, types)
    decisions = {row["family"]: row["kept"] for row in evidence}
    if not (decisions == {"service-port flags of dst_port": True, "URL structure of url": False,
                         "source-port range of src_port": True}):
        raise AssertionError(evidence)
    if not (kept == ["bytes", "dst_port__common_service", "src_port__range"]):
        raise AssertionError(kept)
    return ("service-port, source-port range, user-agent and URL features computed; informative families kept, a "
            "noise family dropped by CV")


def _st_same_distribution(ctx: _SelfTest) -> str:
    """Same-distribution runs ignore official files and stay apart from official results."""
    project = ctx.root / "project_same"
    stream = io.StringIO()
    code = _run_main_capture(["train", "--project-dir", str(project), "--data", str(ctx.paths["data"] / "UNSW-NB15"),
                              "--same-distribution", "--time-budget", "2", "--max-rows-per-class", "300"], stream)
    if not (code == 0):
        raise AssertionError("same-distribution train failed: " + stream.getvalue()[-600:])
    runs = sorted((project / "results").glob("samedist_*"))
    if not (runs and not list((project / "results").glob("run_*"))):
        raise AssertionError("same-distribution results must be labeled")
    metrics = json.loads((runs[-1] / "metrics.json").read_text())
    if not (metrics["evaluation"].startswith("same-distribution")):
        raise AssertionError
    group = next(iter(metrics["groups"].values()))
    if not (not any(group["official_split"].values())):
        raise AssertionError("official files must be ignored")
    report = (runs[-1] / "report.html").read_text(encoding="utf-8")
    if not ("same-distribution evaluation" in report.lower().split("<h2")[0]):
        raise AssertionError("title must say same-distribution")
    if not ("Accuracy trend: not shown here" in report):
        raise AssertionError("the trend covers official-split runs only")
    if not (group["datasets"] == ["UNSW-NB15"]):
        raise AssertionError(f"a single-dataset run is named after its folder: {group['datasets']}")
    if not ("never seen in training" not in html.unescape(report)):
        raise AssertionError("no never-seen claims without never-seen records")
    manifests = list((project / "models_same_distribution").glob("*/manifest.json"))
    if not (manifests and not list((project / "models").glob("*/manifest.json"))):
        raise AssertionError("models must be kept apart")
    if not (json.loads(manifests[0].read_text())["evaluation"] == "same-distribution"):
        raise AssertionError
    return "official files ignored, results labeled samedist_..., models kept in models_same_distribution"


def _st_dataset_thresholds(ctx: _SelfTest) -> str:
    """Per-dataset thresholds, each held-out attack type weighted equally."""
    rng = np.random.default_rng(11)
    # Dataset A: one huge, easy attack type and three small, hard ones.
    a_types = ["flood"] * 2000 + ["r2l_a"] * 30 + ["r2l_b"] * 30 + ["r2l_c"] * 30
    a_scores = np.r_[rng.uniform(0.7, 1.0, 2000), rng.uniform(0.2, 0.45, 90)]
    a_benign = rng.uniform(0.0, 0.15, 3000)
    # Record weighting lets the huge type decide (95.7% detected at 0.5).
    if not (choose_threshold(a_scores, a_benign, 0.9, 0.1)["threshold"] == 0.5):
        raise AssertionError
    # Dataset B: easy types only. Dataset C has no official test file.
    b_types = ["flood"] * 300 + ["scan"] * 300
    b_scores, b_benign = rng.uniform(0.6, 1.0, 600), rng.uniform(0.0, 0.15, 1000)
    held = pd.DataFrame({
        "score": np.r_[a_scores, a_benign, b_scores, b_benign],
        "dataset": ["A"] * 5090 + ["B"] * 1600,
        "type": a_types + ["benign"] * 3000 + b_types + ["benign"] * 1000,
        "is_attack": np.r_[np.ones(2090, bool), np.zeros(3000, bool), np.ones(600, bool), np.zeros(1000, bool)]})
    validation = pd.DataFrame({"score": np.r_[rng.uniform(0.3, 0.6, 100), rng.uniform(0.0, 0.2, 400)],
                               "dataset": ["C"] * 500, "is_attack": np.r_[np.ones(100, bool), np.zeros(400, bool)]})
    out = thresholds_from_scores(held, 5, validation, ["A", "B", "C"], {"A": True, "B": True, "C": False}, 0.9, 0.1)
    a, b, c = (out["datasets"][d] for d in ("A", "B", "C"))
    if not (a["threshold"] < 0.5 and a["target_reached"] and a["selection_attack_types"] == 4):
        raise AssertionError(a)
    if not (a["weighting"] == "each attack type weighted equally" and a["source"].startswith("A's held-out attack types")):
        raise AssertionError
    if not (b["threshold"] == 0.5 and b["selection_attack_types"] == 2):
        raise AssertionError(b)
    if not (c["weighting"] == "each record weighted equally" and c["source"].startswith("C's validation data")):
        raise AssertionError(c)
    if not (out["source"].startswith("all of the group's held-out attack types") and 0.0 < out["threshold"] <= 0.5):
        raise AssertionError
    if not (out["selection_attack_types"] == 5 and out["role"]):
        raise AssertionError(out)
    capped = choose_threshold(a_scores, rng.uniform(0.0, 0.5, 3000), 0.9, 0.1, type_weights(a_types))
    if not (not capped["target_reached"] and capped["at_threshold"]["false_positive_rate"] <= 0.1):
        raise AssertionError(capped)
    single = thresholds_from_scores(held[held["dataset"] == "A"], 5, validation.iloc[0:0], ["A"], {"A": True}, 0.9, 0.1)
    if not (single["threshold"] == single["datasets"]["A"]["threshold"]):
        raise AssertionError("one dataset: its threshold is the default")
    rows = pd.DataFrame({"__dataset__": ["A", "B", "Z"]})
    if not (row_thresholds(rows, 0.4, {"A": 0.3, "B": 0.5}).tolist() == [0.3, 0.5, 0.4]):
        raise AssertionError
    if not (row_thresholds(pd.DataFrame({"x": [1]}), 0.4, {"A": 0.3}) == 0.4):
        raise AssertionError
    manifest = {"models": {"random_forest": {"extra": {"threshold": 0.42, "thresholds": {"NSL-KDD": 0.3, "KDD99": 0.5}}}}}
    default, basis = alert_threshold_for(manifest, None, "kdd")
    if not (default == 0.42 and "unknown" in basis):
        raise AssertionError(basis)
    if not (alert_threshold_for(manifest, "nsl_kdd", "kdd") == (0.3, "dataset NSL-KDD's own threshold (--dataset)")):
        raise AssertionError
    if not (alert_threshold_for(manifest, "no_such", "kdd")[0] == 0.42):
        raise AssertionError
    if not (_valid_extra({"threshold": 0.4, "thresholds": {"A": 0.3}})):
        raise AssertionError
    for bad in ({"thresholds": {"A": 1.5}}, {"thresholds": {"A": "0.3"}}, {"thresholds": [0.3]}, {"thresholds": {"A": True}}):
        if not (not _valid_extra(bad)):
            raise AssertionError(bad)
    # Report wording: a test false-positive rate above the cap is stated,
    # and the combined detector's gain is never claimed when it is not there.
    held_cap = over_cap_clause(0.1454, 0.0469)
    if not (held_cap == ", with a 14.54% false-positive rate, above the 10% cap that held on its threshold-selection data"):
        raise AssertionError
    if not (over_cap_clause(0.12, 0.11) == ", with a 12.00% false-positive rate, above the 10% cap"):
        raise AssertionError
    if not (over_cap_clause(0.08, 0.05) == "" and over_cap_clause(None, None) == ""):
        raise AssertionError
    if not ("made no visible difference" in novel_sentence([("NSL-KDD", 0.9504, 0.9501)])):
        raise AssertionError
    if not (novel_sentence([("NSL-KDD", 0.9504, 0.9501)]).endswith("NSL-KDD 95.0% either way.")):
        raise AssertionError
    if not ("raised detection" in novel_sentence([("A", 0.80, 0.70)]) and "A 80.0% versus 70.0%" in novel_sentence(
        [("A", 0.80, 0.70)])):
        raise AssertionError
    if not ("some datasets but not all" in novel_sentence([("A", 0.80, 0.70), ("B", 0.95, 0.95)])):
        raise AssertionError
    if not (novel_sentence([]) == ""):
        raise AssertionError
    return (f"A's huge easy type no longer decides (threshold {a['threshold']:.2f}, not 0.5); B keeps 0.5; C uses "
            "validation records; default from all held-out types; manifest thresholds validated; report states a "
            "test false-positive rate above the cap")


def _st_trend(ctx: _SelfTest) -> str:
    """Accuracy trend: every saved format, same-distribution runs left out, untrusted files skipped."""
    results = ctx.root / "trend" / "results"

    def write(folder: str, payload: Any) -> None:
        (results / folder).mkdir(parents=True, exist_ok=True)
        text = payload if isinstance(payload, str) else json.dumps(payload)
        (results / folder / "metrics.json").write_text(text, encoding="utf-8")

    def binary(accuracy: float, detection: float) -> dict[str, Any]:
        return {"random_forest": {"test": {"binary": {"accuracy": accuracy, "detection_rate": detection}}}}

    headline = [{"dataset": "NSL-KDD", "accuracy": 0.81, "detection_rate": 0.72},
                {"dataset": "ThreatDetection", "accuracy": 0.89, "detection_rate": 0.57}]
    write("run_20261001_100000", {"tool_version": "1.0.0", "started": "2026-10-01T10:00:00", "groups": {
        "kdd": {"datasets": ["nsl_kdd"], "models": binary(0.80, 0.70)},
        "mix": {"datasets": ["A", "B"], "models": binary(0.5, 0.5)}}})
    write("run_20261002_100000", {"tool_version": "1.1.0", "started": "2026-10-02T10:00:00", "groups": {
        "kdd": {"datasets": ["KDD99", "NSL-KDD"], "models": {"random_forest": {"test": {"by_dataset": {
            "KDD99": {"binary_accuracy": 0.93, "detection_rate": 0.91},
            "NSL-KDD": {"binary_accuracy": 0.79, "detection_rate": 0.65}}}}}}}})
    write("samedist_20261003_100000", {"tool_version": "1.2.0", "headline": headline})
    write("run_20261003_110000", {"tool_version": "1.2.0", "evaluation": "same-distribution (random split)",
                                  "headline": headline})
    write("run_20261004_100000", "{ not json")
    write("run_20261004_110000", {"tool_version": "1.2.0", "headline": [{"dataset": "KDD99", "accuracy": 1.7,
                                                                        "detection_rate": 0.9}]})
    write("run_20261005_100000", {"tool_version": "1.2.0", "started": "2026-10-05T10:00:00",
                                  "evaluation": "official split", "headline": headline})
    trend = accuracy_trend(results, ctx.root / "trend" / "trend.png", False)
    got = {(r["run"], r["dataset"]): (r["accuracy"], r["detection_rate"]) for r in trend["rows"]}
    if not (got == {("run_20261001_100000", "NSL-KDD"): (0.80, 0.70), ("run_20261002_100000", "KDD99"): (0.93, 0.91),
                   ("run_20261002_100000", "NSL-KDD"): (0.79, 0.65), ("run_20261005_100000", "NSL-KDD"): (0.81, 0.72),
                   ("run_20261005_100000", "ThreatDetection"): (0.89, 0.57)}):
        raise AssertionError(got)
    if not (trend["chart"] and Path(trend["chart"]).is_file()):
        raise AssertionError(trend)
    if not (accuracy_trend(results, ctx.root / "trend" / "same.png", True)["chart"] is None):
        raise AssertionError
    lone = ctx.root / "trend" / "lone"
    (lone / "run_20261001_100000").mkdir(parents=True)
    shutil.copy(results / "run_20261001_100000" / "metrics.json", lone / "run_20261001_100000" / "metrics.json")
    if not ("skipped" in accuracy_trend(lone, ctx.root / "trend" / "lone.png", False)["note"]):
        raise AssertionError
    # End labels that would overlap are stacked, in order, inside the panel.
    ends = [92.7, 92.5, 90.5, 99.8]
    spots = stack_positions(ends, 4.0, 2.0, 100.0)
    ordered = sorted(range(len(ends)), key=lambda i: -ends[i])
    if not (all(spots[i] - spots[j] >= 4.0 - 1e-6 for i, j in zip(ordered, ordered[1:]))):
        raise AssertionError(spots)
    if not (all(2.0 <= s <= 100.0 for s in spots) and stack_positions([10.0, 50.0], 4.0, 0.0, 100.0) == [10.0, 50.0]):
        raise AssertionError
    # Names from untrusted metrics are never parsed as math, and a drawing
    # failure becomes a note (the values stay in the appendix), never fatal.
    odd = ctx.root / "trend" / "odd"
    for day, rate in ((1, 0.8), (2, 0.85)):
        (odd / f"run_2026100{day}_100000").mkdir(parents=True)
        (odd / f"run_2026100{day}_100000" / "metrics.json").write_text(json.dumps({"tool_version": "1.2.0", "headline": [
            {"dataset": "$\\frac{1}{$", "accuracy": rate, "detection_rate": rate},
            {"dataset": "_hidden", "accuracy": rate, "detection_rate": rate}]}), encoding="utf-8")
    odd_trend = accuracy_trend(odd, ctx.root / "trend" / "odd.png", False)
    if not (odd_trend["chart"]):
        raise AssertionError(odd_trend["note"])
    original = globals()["_draw_trend"]

    def _broken(*args: Any, **kwargs: Any) -> str:
        raise RuntimeError("drawing failed")

    globals()["_draw_trend"] = _broken
    try:
        failed = accuracy_trend(results, ctx.root / "trend" / "failed.png", False)
    finally:
        globals()["_draw_trend"] = original
    if not (failed["chart"] is None and "could not be drawn" in failed["note"] and failed["rows"]):
        raise AssertionError(failed)
    detail = ("1.0.0/1.1.0/1.2.0 formats read; same-distribution, unreadable and impossible values left out; "
              "labels stacked; odd names and drawing failures handled")
    if ctx.project is not None:  # a second real run: the chart must appear in its report
        stream = io.StringIO()
        code = _run_main_capture(["train", "--project-dir", str(ctx.project), "--data", str(ctx.paths["cic_dir"]),
                                  "--time-budget", "2", "--max-rows-per-class", "300",
                                  "--rf-max-rows-per-class", "1500"], stream)
        if not (code == 0):
            raise AssertionError("second train failed: " + stream.getvalue()[-600:])
        run = sorted((ctx.project / "results").glob("run_*"), key=lambda p: p.stat().st_mtime)[-1]
        report = (run / "report.html").read_text(encoding="utf-8")
        if not ((run / "charts" / "accuracy_trend.png").is_file() and "Accuracy trend data" in report):
            raise AssertionError
        if not ("Accuracy trend: skipped" not in report):
            raise AssertionError
        detail += "; a second real run draws the chart"
    return detail


def _st_malformed(ctx: _SelfTest) -> str:
    """Empty, broken and unusual files must be reported, never crash a run."""
    base = ctx.root / "malformed" / "data" / "Odd"
    base.mkdir(parents=True, exist_ok=True)
    (base / "empty.csv").write_bytes(b"")
    (base / "header_only.csv").write_text("a,b,label\n")
    (base / "one_column.csv").write_text("value\n1\n2\n3\n")
    (base / "garbage.dat").write_bytes(bytes(range(256)) * 40)
    noisy = "a,b,label\n" + "".join(f"{i * 7919 % 10007},{i * 104729 % 9973},normal\n" for i in range(20000))
    blob = gzip.compress(noisy.encode())
    (base / "truncated.csv.gz").write_bytes(blob[: len(blob) // 2])
    (base / "no_data.arff").write_text("@relation x\n@attribute a real\n")
    (base / "ragged.csv").write_text("a,b,label\n1,2,normal\n3,4,5,6,7\n8,smurf\n" + "1,2,normal\n" * 50)
    (base / "blank_labels.csv").write_text("a,b,label\n" + "1,2,\n" * 60)
    (base / "only_benign.csv").write_text("a,b,label\n" + "".join(f"{i},{i % 3},normal\n" for i in range(80)))
    (base / "huge_numbers.csv").write_text("a,b,label\n" + "".join(f"1e300,{-1e308 * (i % 2)},"
                                                                  f"{'normal' if i % 3 else 'smurf'}\n" for i in range(90)))
    (base / "unicode_names.csv").write_bytes(codecs.BOM_UTF8 + "dur\u00e9e,octets,label\n".encode() +
                                             "".join(f"{i},{i * 7},{'normal' if i % 4 else 'neptune'}\n"
                                                     for i in range(120)).encode())
    if ctx.parquet:
        pd.DataFrame({"a": pd.Series([], dtype="float64"), "label": pd.Series([], dtype="object")}).to_parquet(
            checked_output_path(base / "zero_rows.parquet"), index=False)
    (base / "sheet.xlsx").write_bytes(b"PK\x03\x04not really")
    outputs = []
    for argv in (["inspect"], ["train", "--time-budget", "1"]):
        stream = io.StringIO()
        code = _run_main_capture(argv + ["--project-dir", str(ctx.root / "malformed" / "proj"), "--data",
                                         str(ctx.root / "malformed" / "data")], stream)
        text = stream.getvalue()
        if not ("Traceback" not in text and "Unexpected error" not in text):
            raise AssertionError(text[-600:])
        if not (code in (0, 1, 2, 3)):
            raise AssertionError((argv, code))
        outputs.append(code)
    count = sum(1 for p in base.iterdir() if p.is_file())
    return (f"{count} empty, truncated, ragged, binary, one-class and zero-row files reported; exit codes {outputs}, "
            "no crash" + ctx.parquet_note())


def _st_sorted_labels(ctx: _SelfTest) -> str:
    """Files sorted by label: the label column is checked across the whole file."""
    folder = ctx.root / "sorted_labels"
    safe_mkdir(folder)
    rng = np.random.default_rng(31)

    def flows(n_attack: int, n_benign: int, attack: str) -> pd.DataFrame:
        n = n_attack + n_benign
        return pd.DataFrame({"Flow Duration": rng.integers(1, 100_000, n), "Total Fwd Packets": rng.integers(1, 60, n),
                             "Fwd PSH Flags": rng.integers(0, 2, n), "Flow Bytes/s": rng.uniform(0, 1e6, n).round(2),
                             "Label": [attack] * n_attack + ["BENIGN"] * n_benign})

    # Parquet: one row group whose first 21,000 rows are all DrDoS_NTP. CSV:
    # 45,000 Syn rows first, more than the rows read when the file is sniffed
    # (the sniffed head is shrunk to keep the test file small).
    ntp = flows(21_000, 3_000, "DrDoS_NTP")
    if ctx.parquet:
        ntp.to_parquet(checked_output_path(folder / "NTP-testing.parquet"), index=False)
    flows(45_000, 4_000, "Syn").to_csv(checked_output_path(folder / "Syn-training.csv"), index=False)
    nolabel = ctx.root / "sorted_nolabel"
    safe_mkdir(nolabel)
    flows(300, 0, "x").drop(columns="Label").to_csv(checked_output_path(nolabel / "flows.csv"), index=False)
    old = SETTINGS["sniff_bytes"]
    SETTINGS["sniff_bytes"] = 800_000
    try:
        if not ((folder / "Syn-training.csv").stat().st_size > SETTINGS["sniff_bytes"]):
            raise AssertionError
        specs, _ = _st_ingest(ctx, folder)
    finally:
        SETTINGS["sniff_bytes"] = old
    for name in ("NTP-testing.parquet", "Syn-training.csv") if ctx.parquet else ("Syn-training.csv",):
        spec = _by_name(specs, name)
        if not ((spec.label, spec.label_confidence, spec.status) == ("label", "high", "ok")):
            raise AssertionError((name, spec.label, spec.label_confidence, spec.status, spec.candidates[:3]))
        if not ("benign" in spec.label_scan.get("label", {})):
            raise AssertionError((name, spec.label_scan))
        if not (all(c["column"] != "fwd_psh_flags" for c in spec.candidates)):
            raise AssertionError(spec.candidates)
    lone, _ = _st_ingest(ctx, nolabel)
    if not (lone[0].status == "unlabeled" and not lone[0].candidates):
        raise AssertionError((lone[0].status, lone[0].candidates))
    # UNSW-NB15 keeps attack_cat as its label, with the 0/1 label dropped
    # (checked in the UNSW-NB15 check); a sorted file is not mistaken for one.
    if not ctx.parquet:
        return ("label found in a CSV whose first 45,000 rows share one label (sampled across the file); a 0/1 "
                "feature such as fwd_psh_flags is never a label candidate" + ctx.parquet_note())
    return ("label found in a Parquet file and a CSV whose first 21,000 and 45,000 rows share one label (column read "
            "in full / sampled across the file); a 0/1 feature such as fwd_psh_flags is never a label candidate")


def _st_ddos_labels(ctx: _SelfTest) -> str:
    """CIC-DDoS2019 labels map to dos; never-seen types ignore the DrDoS_ prefix."""
    names = ["DrDoS_DNS", "DrDoS_LDAP", "DrDoS_MSSQL", "DrDoS_NetBIOS", "DrDoS_NTP", "DrDoS_SNMP", "DrDoS_SSDP",
             "DrDoS_UDP", "LDAP", "MSSQL", "NetBIOS", "Portmap", "Syn", "TFTP", "UDP", "UDP-lag", "UDPLag", "WebDDoS"]
    for raw in names:
        if not (classify_label(normalize_label(raw)) == ("dos", "map")):
            raise AssertionError((raw, classify_label(normalize_label(raw))))
    if not (_keyword_category("drdos_something_new") == "dos"):
        raise AssertionError("drdos must be a dos keyword")
    if not (classify_label("sql_injection")[0] == "web_attack"):
        raise AssertionError("explicit web mapping must still hold")
    if not (attack_type_key("DrDoS_LDAP") == attack_type_key("LDAP") == "ldap"):
        raise AssertionError
    if not (attack_type_key("udp_lag") == attack_type_key("UDPLag") == "udplag"):
        raise AssertionError
    train = ["ldap", "mssql", "netbios", "portmap", "syn", "udp", "udplag", "benign"]
    test = ["drdos_ldap"] * 5 + ["drdos_mssql", "drdos_netbios", "drdos_udp", "udp_lag", "syn", "drdos_dns",
                                 "drdos_ntp", "drdos_snmp", "tftp", "webddos", "benign"]
    check = novel_attack_check(np.array(test, dtype=object), np.array(["dos"] * len(test), dtype=object), train)
    if not (set(check["labels"]) == {"drdos_dns", "drdos_ntp", "drdos_snmp", "tftp", "webddos"}):
        raise AssertionError(check["labels"])
    # Never-seen statements need enough records to mean anything.
    fake = GroupResult(group=Group(gid="g", family="", specs=[], features=[], types={}))
    fake.models["random_forest"] = ModelResult("random_forest", test={"by_dataset": {
        "few": {"novel_attacks": {"rows": 2}}, "many": {"novel_attacks": {"rows": 500}}, "none": {}}})
    if not ([describes_novel(fake, d) for d in ("few", "many", "none")] == [False, True, False]):
        raise AssertionError
    return ("all 18 CIC-DDoS2019 labels map to dos (MSSQL no longer a web attack); DrDoS_LDAP = LDAP and UDP-lag = "
            "UDPLag when finding never-seen types; never-seen statements need at least "
            f"{SETTINGS['novel_min_rows']} records")


def _st_dataset_names(ctx: _SelfTest) -> str:
    """A dataset is named after its folder, whether --data points at it or at its parent."""
    root = ctx.root / "names"
    temp = ctx.root / "tmp_names"
    safe_mkdir(temp)
    folder = root / "UNSW-NB15"
    safe_mkdir(folder)
    with zipfile.ZipFile(checked_output_path(folder / "UNSW-NB15.zip"), "w") as archive:
        archive.writestr("UNSW_NB15_training-set.csv", "dur,proto,attack_cat\n1,tcp,Normal\n")
    if not ({s.dataset for s in discover_sources(folder, temp).sources} == {"UNSW-NB15"}):
        raise AssertionError("single-folder run")
    if not ({s.dataset for s in discover_sources(root, temp).sources} == {"UNSW-NB15"}):
        raise AssertionError("full run")
    with zipfile.ZipFile(checked_output_path(root / "CIC-DDoS2019.zip"), "w") as archive:
        archive.writestr("Syn-training.csv", "a,label\n1,Syn\n")
    stray = {s.dataset for s in discover_sources(root, temp).sources}
    if not (stray == {"UNSW-NB15", "CIC-DDoS2019"}):
        raise AssertionError(stray)
    if not (dataset_key("UNSW-NB15") == dataset_key("unsw_nb15") == dataset_key("UNSW NB15") == "unswnb15"):
        raise AssertionError
    if not (dataset_key("CIC-DDoS2019") == dataset_key("cic_ddos2019")):
        raise AssertionError
    results = root / "results"
    for day, name in ((1, "unsw_nb15"), (2, "UNSW-NB15")):
        run = results / f"run_2026111{day}_100000"
        safe_mkdir(run)
        safe_write_text(run / "metrics.json", json.dumps({"tool_version": "1.2.1", "evaluation": "official split",
                                                          "headline": [{"dataset": name, "accuracy": 0.84,
                                                                        "detection_rate": 0.98}]}))
    trend = accuracy_trend(results, root / "trend.png", False)
    if not (trend["chart"] and {row["dataset"] for row in trend["rows"]} == {"UNSW-NB15"}):
        raise AssertionError(trend["rows"])
    return ("folder name kept as written for a single-dataset run and a full run (UNSW-NB15, not unsw_nb15); an "
            "archive beside dataset folders keeps its own name; the trend joins unsw_nb15 and UNSW-NB15")


def _st_conflicts(ctx: _SelfTest) -> str:
    """Occurrence counts, conflicting labels, the leakage guard and false-positive tracing."""
    # Counts are taken before duplicates are removed.
    folder = ctx.root / "counts" / "Toy"
    safe_mkdir(folder)
    rows = [(1, 1, "normal")] * 3 + [(1, 1, "neptune")] + [(2, 2, "neptune")] * 2 + [(3, 3, "normal")] \
        + [(k, k, "normal") for k in range(10, 40)] + [(k, k, "smurf") for k in range(40, 70)]
    pd.DataFrame(rows, columns=["f1", "f2", "label"]).to_csv(checked_output_path(folder / "toy.csv"), index=False)
    specs, groups = _st_ingest(ctx, folder.parent)
    group = groups[0]
    read_group_files(group, keep_sample=True, collected={})
    sample = group.files[0].sample
    counted = {(int(a), str(lab)): int(c) for a, lab, c in zip(sample["f1"], sample["__label__"], sample["__count__"])}
    if not (counted[(1, "normal")] == 3 and counted[(1, "neptune")] == 1 and counted[(2, "neptune")] == 2):
        raise AssertionError(counted)
    # The label carried most often wins; a tie is left alone.
    frame = pd.DataFrame({"__dataset__": ["A"] * 5, "__fhash__": np.array([1, 1, 2, 2, 3], dtype=np.uint64),
                          "__raw__": ["normal", "neptune", "normal", "neptune", "smurf"],
                          "__target__": ["benign", "dos", "benign", "dos", "dos"], "__count__": [500, 2, 1, 1, 7]})
    resolved, stats = resolve_conflicts(frame, "category")
    one = resolved[resolved["__fhash__"] == 1]
    if not (len(one) == 1 and one["__raw__"].iloc[0] == "normal" and int(one["__count__"].iloc[0]) == 502):
        raise AssertionError(one)
    if not (one["__target__"].iloc[0] == "benign" and len(resolved[resolved["__fhash__"] == 2]) == 2):
        raise AssertionError(resolved)
    if not (dict(stats["A"]) == {"records": 1, "occurrences": 2, "ties": 1}):
        raise AssertionError(stats)
    assemble_group(group)
    if not (group.cleaning["Toy"]["records"] == 1 and group.cleaning["Toy"]["rows"] == len(rows)):
        raise AssertionError(group.cleaning)
    # Leakage guard: overlap with a dataset's own official test file stays;
    # another dataset's test records, and (for a self-split dataset) its own,
    # are removed.
    test = pd.DataFrame({"__dataset__": ["A", "B"], "__fhash__": np.array([10, 30], dtype=np.uint64)})
    train = pd.DataFrame({"__dataset__": ["A", "A", "B", "B"], "__fhash__": np.array([10, 30, 30, 10], dtype=np.uint64)})
    if not (_leak_mask(train, test, {"A": True, "B": False}).tolist() == [False, True, True, True]):
        raise AssertionError
    # Tracing false positives back to the training file (report only).
    rng = np.random.default_rng(12)
    fake_group = Group(gid="g", family="", specs=[], features=["x"], types={"x": "numeric"}, official={"A": True})
    fake_group.train = pd.DataFrame({"__dataset__": "A", "__target__": "benign", "x": rng.normal(0, 1, 300)})
    test_x = np.r_[rng.normal(3, 1, 200), np.full(50, 9.0)]
    fake_group.test = pd.DataFrame({"__dataset__": "A", "__target__": "benign", "x": test_x,
                                    "__fhash__": np.r_[np.arange(200), np.full(50, 999)].astype(np.uint64)})
    fake_group.test["__fhash_full__"] = fake_group.test["__fhash__"]
    spec = FileSpec(source=Source("a_train.csv", "A", folder / "toy.csv"), dataset="A", role="train")
    known = FileData(spec, None, np.arange(0, 20, dtype=np.uint64), _new_stats(), Counter(), {})
    known.attack_fhash = np.arange(0, 10, dtype=np.uint64)
    fake_group.files = [known]
    fake = GroupResult(group=fake_group, features=["x"], numeric=["x"], categorical=[])
    sources = false_positive_sources(fake, np.ones(250, dtype=bool), Budget(5))["A"]
    if not ((sources["false_positives"], sources["match_training_record"], sources["attack_label_in_training"],
            sources["repeat_in_test"], sources["neither"]) == (250, 20, 10, 50, 180)):
        raise AssertionError(sources)
    if not (sources["shift_roc_auc"] is not None and sources["shift_roc_auc"] > 0.9):
        raise AssertionError(sources)
    fake.fp_sources = {"A": sources}
    note = fp_sources_note(fake, "A")
    if not ("250 false positives" in note and "ROC AUC" in note and "repeat within the test file" in note):
        raise AssertionError(note)
    return ("counts kept through duplicate removal (3 normal, 1 neptune); 500 benign versus 2 attack occurrences "
            "-> benign, ties left alone; own official test overlap kept, other datasets' test records removed; "
            "false positives traced to training records, test repeats and a file shift (ROC AUC "
            f"{sources['shift_roc_auc']:.2f})")


def _st_training_size(ctx: _SelfTest) -> str:
    """Random Forest trains on all capped rows unless the time budget would run out."""
    specs, groups = _st_ingest(ctx, ctx.paths["cic_dir"])
    group = groups[0]
    read_group_files(group, keep_sample=True, collected={})
    assemble_group(group)
    budget = Budget(1)
    budget.deadline = budget.start - 1.0  # already out of time
    result = train_group(group, budget, 1.0)
    if not (result.stop_rule == "time budget" and result.chosen_fraction < 1.0):
        raise AssertionError((result.stop_rule, result.chosen_fraction))
    if not ("left in the time budget" in result.stop_detail and "report-only" not in result.stop_rule):
        raise AssertionError(result.stop_detail)
    if not (result.models["random_forest"].train_rows < len(group.train)):
        raise AssertionError
    return (f"with no time left, Random Forest trained on {result.chosen_fraction:.0%} of its rows and said why; "
            "otherwise it trains on all of them (end-to-end check)")


def _st_rules(ctx: _SelfTest) -> str:
    """Signature rules for the cleaned UNSW-NB15 columns and for web request data."""
    unsw = ["dur", "proto", "service", "state", "spkts", "dpkts", "sbytes", "dbytes", "rate", "sload", "dload",
            "swin", "dwin", "smean", "dmean", "trans_depth", "response_body_len", "ct_src_dport_ltm",
            "ct_dst_sport_ltm", "is_ftp_login", "ct_ftp_cmd", "ct_flw_http_mthd", "is_sm_ips_ports"]
    names = {r["name"] for r in applicable_rules(unsw)}
    if not ({"unsw_unanswered_burst", "unsw_fixed_source_port", "unsw_service_hammering",
            "unsw_http_method_burst"} <= names and "unsw_connection_burst" not in names):
        raise AssertionError(names)
    raw = pd.DataFrame({
        "url": ["/search?q=1' OR 1=1--", "/p?x=<script>alert(1)</script>", "/run?cmd=x;cat /etc/hosts",
                "/../../etc/passwd", "/index.html", "/login"],
        "user_agent": ["Mozilla/5.0", "Mozilla/5.0", "Mozilla/5.0", "Mozilla/5.0", "zgrab/0.x", "Mozilla/5.0"]})
    derived = [f"url__{n}" for n in ("sql", "xss", "command", "traversal")] + ["user_agent__ua_scanner"]
    frame = coerce_features(raw, derived, {})
    rules = applicable_rules(derived)
    predicted, matched = apply_rules(frame, rules, "category")
    if not (matched.tolist() == ["url_sql_injection", "url_xss", "url_command_injection", "url_path_traversal",
                                "attack_tool_user_agent", ""]):
        raise AssertionError(matched.tolist())
    if not (predicted.tolist()[-2:] == ["probe", "benign"]):
        raise AssertionError(predicted.tolist())
    return ("4 rules run on the cleaned UNSW-NB15 columns; 5 web rules (SQL injection, XSS, command injection, "
            "path traversal, attack-tool user agents) flag the right requests")


# ----------------------------------------------------------------------------
# Security checks added in 1.3.0, one for each finding of the security review.
# ----------------------------------------------------------------------------

_ST_REGEX_TOKENS = {
    "sql": ["select", "SELECT", "from", "FROM", " ", "\n", "\t", "union", "insert", "into", "drop", "table", "or",
            "1", "=", "'", "--", ";", "shutdown", "sleep", "(", "a", "union select", "select a from b"],
    "query_params": ["?", "&", "=", "#", "a", "\n", "/", "x=1", " ", "??"],
    "ua_browser": ["mozilla/", "Mozilla/", "5", "chrome", "firefox", "safari", "edg", " ", "\n", "x", "mozilla/5.0"],
}
_ST_OLD_NUMBER_RE = r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$|^[+-]?(inf|infinity|nan)$"  # 1.2.2, for comparison


def _symlinks_supported(folder: Path) -> bool:
    probe = folder / ".symlink_probe"
    try:
        os.symlink(folder, probe)
        probe.unlink()
        return True
    except (OSError, NotImplementedError, AttributeError):
        return False


def _st_regex_safety(ctx: _SelfTest) -> str:
    """Finding 1 (CWE-1333): pattern counts run in linear time and count exactly as before."""
    rng = np.random.default_rng(7)
    for name, tokens in _ST_REGEX_TOKENS.items():
        original = re.compile(TEXT_FEATURES.get(name) or URL_FEATURES.get(name) or USER_AGENT_FEATURES[name],
                              re.IGNORECASE)
        texts = ["".join(tokens[i] for i in rng.integers(0, len(tokens), rng.integers(0, 40))) for _ in range(1500)]
        counts = _text_feature(pd.Series(texts, dtype=object), name)
        if not (counts.tolist() == [len(original.findall(t)) for t in texts]):
            raise AssertionError(f"{name} counts changed")
    old_number = re.compile(_ST_OLD_NUMBER_RE, re.IGNORECASE)
    pieces = ["0", "7", ".", "e", "E", "+", "-", "inf", "nan", "x", " "]
    for _ in range(3000):
        text = "".join(pieces[i] for i in rng.integers(0, len(pieces), rng.integers(0, 10)))
        if not (bool(old_number.match(text)) == bool(_NUMBER_RE.match(text))):
            raise AssertionError(repr(text))
    hostile = {"sql": "select " * 30_000, "query_params": "?" * 200_000, "ua_browser": "mozilla/5" * 22_000}
    t0 = time.monotonic()
    for name, text in hostile.items():
        _text_feature(pd.Series([text, text[:-1]], dtype=object), name)
    if not (not looks_numeric("1" * 200_000 + "x")):
        raise AssertionError
    elapsed = time.monotonic() - t0
    if not (elapsed < 5):
        raise AssertionError(f"hostile values took {elapsed:.1f}s")
    return (f"same counts as the 1.2.2 patterns on 4,500 random strings; 200,000-character hostile values took "
            f"{elapsed:.2f}s in all (the 1.2.2 patterns need minutes to hours)")


def _st_output_links(ctx: _SelfTest) -> str:
    """Finding 2 (CWE-59): writes replace planted links instead of following them."""
    if not _symlinks_supported(ctx.root):
        return "skipped: this system cannot create symbolic links"
    project = ctx.root / "links_project"
    folder = project / "models" / "grp"
    folder.mkdir(parents=True, exist_ok=True)
    (project / "results").mkdir(exist_ok=True)
    (project / "proposals").mkdir(exist_ok=True)
    victim = ctx.root / "links_outside" / "victim.txt"
    victim.parent.mkdir(exist_ok=True)
    victim.write_text("original")
    reset_write_roots()
    allow_writes_under(project)
    try:
        os.symlink(victim, folder / "random_forest.skops.partial")  # the fixed temporary name 1.2.2 used
        safe_write_bytes(folder / "random_forest.skops", b"model bytes")
        if not (victim.read_text() == "original"):
            raise AssertionError("a model write followed a planted link")
        if not ((folder / "random_forest.skops").read_bytes() == b"model bytes"):
            raise AssertionError
        os.symlink(victim, folder / "manifest.json")  # a link at the target itself, pointing outside
        safe_write_text(folder / "manifest.json", "{}")
        if not (victim.read_text() == "original" and not (folder / "manifest.json").is_symlink()):
            raise AssertionError
        if not ((folder / "manifest.json").read_text() == "{}"):
            raise AssertionError
        os.symlink(ctx.root / "links_outside", folder / "charts")  # a linked folder that leads outside
        try:
            safe_write_bytes(folder / "charts" / "c.png", b"png")
            raise AssertionError("a write into a linked folder outside the project was not refused")
        except SecurityLimitError:
            pass
        inside = project / "results" / "keep.txt"
        inside.write_text("keep")
        for target in (project / "results" / "report.html", project / "results" / "metrics.csv"):
            os.symlink(inside, target)
        safe_write_text(project / "results" / "report.html", "<p>new</p>")
        write_csv(pd.DataFrame({"a": [1]}), project / "results" / "metrics.csv")
        if not (inside.read_text() == "keep" and not (project / "results" / "report.html").is_symlink()):
            raise AssertionError
        if not (not (project / "results" / "metrics.csv").is_symlink() and victim.read_text() == "original"):
            raise AssertionError
        if os.name == "posix":
            if not (os.stat(folder / "random_forest.skops").st_mode & 0o777 == _FILE_MODE):
                raise AssertionError("unexpected permissions")
        if not (not list(folder.glob(".tmp_*")) and not list((project / "results").glob(".tmp_*"))):
            raise AssertionError
        os.symlink(victim, project / "proposals" / "layout_planted.json")
        spec = FileSpec(source=Source("x.csv", "d", project / "x.csv"), dataset="d")
        try:
            load_proposal(project / "proposals" / "layout_planted.json", spec)
            raise AssertionError("a proposal planted as a link was read")
        except SecurityLimitError:
            pass
        real_mkstemp = tempfile.mkstemp

        def _rejected(*args: Any, **kwargs: Any) -> Any:
            raise OSError(22, "Invalid argument")  # as a FUSE file system might answer

        tempfile.mkstemp = _rejected  # type: ignore[assignment]
        try:
            safe_write_text(folder / "manifest.json", "{\"fallback\": true}")
        finally:
            tempfile.mkstemp = real_mkstemp  # type: ignore[assignment]
        if not ((folder / "manifest.json").read_text() == "{\"fallback\": true}" and victim.read_text() == "original"):
            raise AssertionError("the exclusive-create fallback did not write the file")
    finally:
        reset_write_roots()
        allow_writes_under(ctx.root)
    return ("links planted at 1.2.2's temporary model path, at a manifest, a report and a CSV are replaced, never "
            "written through; a linked folder leading outside the project is refused; a linked proposal is not "
            "read; writes still work where mkstemp is refused")


def _st_long_lines(ctx: _SelfTest) -> str:
    """Finding 3 (CWE-770): line-length and chunk limits on text files."""
    base = ctx.root / "long_lines"
    base.mkdir(exist_ok=True)
    rows = "".join(f"{i},{i % 5},normal\n" for i in range(300))
    (base / "oneline.csv").write_text("a,b,label\n" + rows + "9," + "7" * 50_000 + ",normal\n" + rows)
    (base / "wide_rows.csv").write_text("a,b,label\n" + "".join(f"{i},{'5' * 300},normal\n" for i in range(400)))
    (base / "long.arff").write_text("@relation x\n% " + "c" * 30_000 + "\n@attribute a numeric\n"
                                    "@attribute class {normal,anomaly}\n@data\n1,normal\n2,anomaly\n")
    ingested = {name: _st_ingest(ctx, base / name) for name in ("oneline.csv", "wide_rows.csv", "long.arff")}
    specs = {name: result[0][0] for name, result in ingested.items()}
    if not (all(s.status not in ("skipped", "error") for s in specs.values())):
        raise AssertionError([s.reason for s in specs.values()])
    if not (sum(len(c) for c in iter_raw_chunks(specs["oneline.csv"], _new_stats())) == 601):
        raise AssertionError
    old = dict(SECURITY_LIMITS)
    try:
        SECURITY_LIMITS["max_line_chars"] = 20_000
        for name in ("oneline.csv", "long.arff"):
            try:
                for _ in iter_raw_chunks(specs[name], _new_stats()):
                    pass
                raise AssertionError(f"{name}: a line over the limit was read")
            except SecurityLimitError as exc:
                if not ("line longer than" in exc.message):
                    raise AssertionError(exc.message)
        read_group_files(ingested["oneline.csv"][1][0], keep_sample=True, collected={})
        if not (specs["oneline.csv"].status == "skipped" and "security limit" in specs["oneline.csv"].reason):
            raise AssertionError
        SECURITY_LIMITS["max_line_chars"] = 1024 ** 2
        SECURITY_LIMITS["max_chunk_chars"] = 50_000
        try:
            for _ in iter_raw_chunks(specs["wide_rows.csv"], _new_stats()):
                pass
            raise AssertionError("a chunk over the limit was read")
        except SecurityLimitError as exc:
            if not ("in one chunk" in exc.message):
                raise AssertionError(exc.message)
    finally:
        SECURITY_LIMITS.clear()
        SECURITY_LIMITS.update(old)
    return ("a 50,000-character line reads normally under the 1 MB default; over a lowered limit it stops the file "
            "(CSV and ARFF) and training skips it; the per-chunk limit stops padded rows")


def _st_parquet_version(ctx: _SelfTest) -> str:
    """Finding 4 (CWE-502, CVE-2023-47248): no Parquet reading with a vulnerable pyarrow."""
    ctx.require_parquet()
    base = ctx.root / "parquet_version"
    base.mkdir(exist_ok=True)
    pd.DataFrame({"x": range(60), "label": ["normal", "attack"] * 30}).to_parquet(
        checked_output_path(base / "p.parquet"), index=False)
    old = MIN_SAFE_VERSIONS["pyarrow"]
    MIN_SAFE_VERSIONS["pyarrow"] = "999.0.0"
    try:
        specs, _ = _st_ingest(ctx, base / "p.parquet")
    finally:
        MIN_SAFE_VERSIONS["pyarrow"] = old
    if not (specs[0].status == "skipped" and "CVE-2023-47248" in specs[0].reason):
        raise AssertionError(specs[0].reason)
    specs, _ = _st_ingest(ctx, base / "p.parquet")
    if not (specs[0].status not in ("skipped", "error")):
        raise AssertionError(specs[0].reason)
    if not (not version_at_least("14.0.0", "14.0.1") and version_at_least("14.0.1", "14.0.1")):
        raise AssertionError
    if not (version_at_least("23.0.1", "14.0.1") and not version_at_least("0.12.2", "0.13.0")):
        raise AssertionError
    return "Parquet files are skipped with a clear reason when pyarrow is older than 14.0.1, read otherwise"


def _st_parquet_bomb(ctx: _SelfTest) -> str:
    """Finding 5 (CWE-409): Parquet metadata, declared-size and decoded-size limits."""
    ctx.require_parquet()
    import pyarrow.parquet as pq

    base = ctx.root / "parquet_bomb"
    base.mkdir(exist_ok=True)
    path = base / "zeros.parquet"
    rows = 400_000
    pd.DataFrame({"x": np.zeros(rows, dtype="int64"), "label": ["normal"] * rows}).to_parquet(
        checked_output_path(path), index=False)
    meta = pq.ParquetFile(str(path)).metadata
    declared = sum(meta.row_group(i).total_byte_size for i in range(meta.num_row_groups))
    decoded = sum(int(b.nbytes) for b in iter_parquet_batches(open_parquet(path, "zeros.parquet"), "z", 100_000))
    old = dict(SECURITY_LIMITS)
    try:
        SECURITY_LIMITS["max_uncompressed_bytes"] = max(1, declared - 1)
        try:
            open_parquet(path, "zeros.parquet")
            raise AssertionError("declared size over the limit was accepted")
        except SecurityLimitError as exc:
            if not ("declares" in exc.message):
                raise AssertionError(exc.message)
        SECURITY_LIMITS["max_uncompressed_bytes"] = declared + 1  # metadata passes; decoding is still counted
        parquet = open_parquet(path, "zeros.parquet")
        try:
            for _ in iter_parquet_batches(parquet, "zeros.parquet", 100_000):
                pass
            raise AssertionError("decoded bytes over the limit were accepted")
        except SecurityLimitError as exc:
            if not ("decodes to more than" in exc.message):
                raise AssertionError(exc.message)
        SECURITY_LIMITS.update(old)
        SECURITY_LIMITS["max_parquet_footer_bytes"] = 16
        try:
            open_parquet(path, "zeros.parquet")
            raise AssertionError("oversized metadata was accepted")
        except SecurityLimitError as exc:
            if not ("Parquet metadata" in exc.message):
                raise AssertionError(exc.message)
    finally:
        SECURITY_LIMITS.clear()
        SECURITY_LIMITS.update(old)
    data = path.read_bytes()
    (base / "cut.parquet").write_bytes(data[: len(data) // 2])
    try:
        open_parquet(base / "cut.parquet", "cut.parquet")
        raise AssertionError("a truncated Parquet file was opened")
    except IDSError as exc:
        if not ("footer" in exc.message):
            raise AssertionError(exc.message)
    return (f"refused on its declared size; a {len(data):,}-byte file whose metadata declares {declared:,} bytes but "
            f"decodes to {decoded / 1e6:.1f} MB is stopped by counting decoded bytes; oversized metadata and a "
            "truncated file are refused")


def _st_skops_version(ctx: _SelfTest) -> str:
    """Finding 6 (CWE-502, CVE-2025-54412/54413/54886): no model loading with a vulnerable skops."""
    import skops

    real = skops.__version__
    try:
        for fake, accepted in (("0.11.0", False), ("0.12.2", False), ("0.13.0", True), ("0.16.0", True)):
            skops.__version__ = fake
            try:
                _skops()
                if not (accepted):
                    raise AssertionError(f"skops {fake} was accepted")
            except SecurityLimitError as exc:
                if not (not accepted and "CVE-2025-54412" in exc.message):
                    raise AssertionError((fake, exc.message))
    finally:
        skops.__version__ = real
    return "skops 0.11.0 and 0.12.2 refused with the CVE numbers; 0.13.0 and newer accepted"


def _st_model_archive(ctx: _SelfTest) -> str:
    """Finding 7 (CWE-409, CWE-674): size checks and safe failure before skops opens a model file."""
    models = ctx.root / "models_bomb"
    folder = models / "grp"
    folder.mkdir(parents=True, exist_ok=True)

    def planted(data: bytes) -> dict[str, Any]:
        (folder / "random_forest.skops").write_bytes(data)
        return {"models": {"random_forest": {"saved": True, "file": "random_forest.skops",
                                             "sha256": sha256_bytes(data)}}}

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("schema.json", b" " * (50 * 1024 * 1024))
    bomb = buffer.getvalue()
    try:
        load_model(models, "grp", "random_forest", planted(bomb))
        raise AssertionError("a 50 MB member packed into a small file was loaded")
    except SecurityLimitError as exc:
        if not ("compression ratio" in exc.message):
            raise AssertionError(exc.message)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("schema.json", "[" * 100_000 + "]" * 100_000)
    nested = planted(buffer.getvalue())
    try:
        load_model(models, "grp", "random_forest", nested)
        raise AssertionError("a malformed model file was loaded")
    except SecurityLimitError as exc:
        if not ("could not be read safely" in exc.message):
            raise AssertionError(exc.message)
    old = SECURITY_LIMITS["max_model_bytes"]
    SECURITY_LIMITS["max_model_bytes"] = 100_000  # the schema above expands to 200,000 bytes
    try:
        load_model(models, "grp", "random_forest", nested)
        raise AssertionError("declared size over the limit was accepted")
    except SecurityLimitError as exc:
        if not ("would expand" in exc.message):
            raise AssertionError(exc.message)
    finally:
        SECURITY_LIMITS["max_model_bytes"] = old
    return (f"a {len(bomb):,}-byte model file holding 50 MB is refused before skops opens it; a schema nested "
            "100,000 levels deep is refused with a clear message instead of crashing")


def _st_zip_directory(ctx: _SelfTest) -> str:
    """Finding 8 (CWE-770): zip member count and directory size checked before zipfile parses the directory."""
    base = ctx.root / "zip_directory"
    base.mkdir(exist_ok=True)
    temp = ctx.root / "tmp_zip_directory"
    temp.mkdir(exist_ok=True)
    with zipfile.ZipFile(base / "many.zip", "w") as archive:
        for i in range(8):
            archive.writestr(f"f{i}.csv", "a,b\n1,2\n")
    real_zipfile = zipfile.ZipFile

    class _MustNotOpen:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise AssertionError("the zip was opened before its member count was checked")

    old = SECURITY_LIMITS["max_archive_members"]
    SECURITY_LIMITS["max_archive_members"] = 5
    zipfile.ZipFile = _MustNotOpen  # type: ignore[misc]
    try:
        try:
            discover_sources(base / "many.zip", temp)
            raise AssertionError("member-count limit not enforced")
        except SecurityLimitError as exc:
            if not ("8 members" in exc.message):
                raise AssertionError(exc.message)
    finally:
        zipfile.ZipFile = real_zipfile  # type: ignore[misc]
        SECURITY_LIMITS["max_archive_members"] = old
    data = bytearray((base / "many.zip").read_bytes())
    end = data.rfind(b"PK\x05\x06")
    data[end + 12:end + 16] = (1024 ** 3).to_bytes(4, "little")  # claim a 1 GB central directory
    (base / "big_directory.zip").write_bytes(bytes(data))
    try:
        discover_sources(base / "big_directory.zip", temp)
        raise AssertionError("an oversized central directory was accepted")
    except SecurityLimitError as exc:
        if not ("member list" in exc.message):
            raise AssertionError(exc.message)
    return "member count and central-directory size come from the end record and are refused before the zip is opened"


def _st_json_depth(ctx: _SelfTest) -> str:
    """Finding 9 (CWE-674): deeply nested JSON in proposals, manifests and earlier metrics is just invalid."""
    nested = "[" * 100_000 + "]" * 100_000
    base = ctx.root / "json_depth"
    (base / "proposals").mkdir(parents=True, exist_ok=True)
    (base / "proposals" / "layout_deep.json").write_text(nested)
    spec = FileSpec(source=Source("x.csv", "d", base / "x.csv"), dataset="d")
    try:
        load_proposal(base / "proposals" / "layout_deep.json", spec)
        raise AssertionError("a nested proposal was accepted")
    except IDSError as exc:
        if not ("RecursionError" in exc.message):
            raise AssertionError(exc.message)
    (base / "models" / "grp").mkdir(parents=True, exist_ok=True)
    (base / "models" / "grp" / "manifest.json").write_text(nested)
    if not (load_manifests(base / "models") == {}):
        raise AssertionError
    results = base / "results"
    for name, text in (("run_20990101_000000", nested),
                       ("run_20250101_000000", json.dumps({"tool_version": "1.2.2", "headline": [
                           {"dataset": "NSL-KDD", "accuracy": 0.9, "detection_rate": 0.92}]})),
                       ("run_20250102_000000", json.dumps({"tool_version": "1.2.2", "headline": [
                           {"dataset": "NSL-KDD", "accuracy": 0.91, "detection_rate": 0.93}]}))):
        (results / name).mkdir(parents=True, exist_ok=True)
        (results / name / "metrics.json").write_text(text)
    if not ([r["run"] for r in collect_trend_runs(results)] == ["run_20250101_000000", "run_20250102_000000"]):
        raise AssertionError
    trend = accuracy_trend(results, base / "trend.png", False)
    if not (trend["chart"] and len(trend["rows"]) == 2):
        raise AssertionError(trend["note"])
    return ("a proposal nested 100,000 levels deep is reported as invalid JSON, a nested manifest is ignored, and a "
            "planted metrics.json is skipped while the trend chart is still drawn")


def _st_huge_numbers(ctx: _SelfTest) -> str:
    """Finding 10 (CWE-248): a number too long for int() cannot stop a run."""
    if not (not _int_in_range("9" * 5000, 0, 65535) and _int_in_range("443", 0, 65535)):
        raise AssertionError
    if not (not _int_in_range("70000", 0, 65535) and not _int_in_range("4a", 0, 65535)):
        raise AssertionError
    base = ctx.root / "huge_numbers"
    base.mkdir(exist_ok=True)
    frame = st_kdd_frame(np.random.default_rng(5), {"normal": 60, "neptune": 40})
    lines = _kdd_text(frame, False, np.random.default_rng(6).integers(0, 22, len(frame))).splitlines()
    lines[3] = lines[3].rsplit(",", 1)[0] + "," + "9" * 5000  # the difficulty column (an integer range check)
    (base / "KDDTrain_huge.txt").write_text("\n".join(lines) + "\n")
    specs, _ = _st_ingest(ctx, base / "KDDTrain_huge.txt")
    if not (specs[0].layout == "nsl_kdd" and specs[0].status not in ("skipped", "error")):
        raise AssertionError((specs[0].layout,
                                                                                         specs[0].reason))
    return "a 5,000-digit value in a headerless file is out of range, not a crash; the file is still recognized"


def _st_log_injection(ctx: _SelfTest) -> str:
    """Finding 11 (CWE-117, CWE-150, CWE-74): control characters and chart text from input files are neutralized."""
    if not (shown("a\nb\rc\x1b[2Jd\x07") == "a\\x0ab\\x0dc\\x1b[2Jd\\x07"):
        raise AssertionError(shown("a\nb\rc\x1b[2Jd\x07"))
    log_path = ctx.root / "injection.log"
    setup_logging(False, log_path)
    try:
        LOG.warning("Problem with %s: %s", "evil.csv\nERROR: forged line", Path("x\x1b]0;title\x07"))
        LOG.info("%d rows, %.1f%%", np.int64(5), 2.5)
    finally:
        setup_logging(False)
    text = log_path.read_text(encoding="utf-8")
    lines = text.splitlines()
    if not (len(lines) == 2 and "\x1b" not in text and "\\x0aERROR: forged line" in lines[0]):
        raise AssertionError(text)
    if not (lines[1].endswith("5 rows, 2.5%")):
        raise AssertionError(lines[1])
    metrics = {"matrix_labels": ["benign", "dos"], "confusion": [[5, 1], [2, 7]],
               "confusion_normalized": [[0.83, 0.17], [0.22, 0.78]]}
    chart = chart_confusion(metrics, "Random Forest confusion matrix: " + chart_text("$\\undefinedmacro{x}$", 80),
                            ctx.root / "charts_escape" / "confusion.png")
    if not (chart and Path(chart).is_file()):
        raise AssertionError("a dollar sign in a dataset name broke the chart")
    return ("newlines and escape sequences from input text appear as \\xNN in the console and run.log (numbers "
            "untouched); a dataset name with $...$ is drawn literally instead of as math")


def _st_sensitive_outputs(ctx: _SelfTest) -> str:
    """Finding 12 (CWE-532, CWE-200): no raw IPs, URLs, secrets, timestamps or home paths in shared outputs."""
    base = ctx.root / "sensitive"
    folder = base / "data" / "WebLogs"
    folder.mkdir(parents=True, exist_ok=True)
    rows = [f"2031-07-0{1 + i % 9} 10:{i % 60:02d}:00,10.9.{i % 200}.{i % 250},"
            f"https://shop.example/login?token=SECRET{i:04d}&id={i},hunter{i},{'normal' if i % 3 else 'sqli'}"
            for i in range(300)]
    (folder / "web.csv").write_text("timestamp,src_ip,url,password,label\n" + "\n".join(rows) + "\n")
    stream = io.StringIO()
    code = _run_main_capture(["inspect", "--project-dir", str(base / "project"), "--data", str(base / "data")], stream)
    if not (code == 0):
        raise AssertionError(stream.getvalue()[-600:])
    written = sorted((base / "project").rglob("*.json")) + sorted((base / "project").rglob("run.log"))
    text = "".join(p.read_text(encoding="utf-8") for p in written)
    summary = next(p for p in written if p.name == "inspect_summary.json")
    for secret in ("SECRET0", "hunter1", "10.9.1.1", "2031-07-0"):
        if not (secret not in text):
            raise AssertionError(f"{secret} copied into {', '.join(p.name for p in written)}")
    profile = json.loads(summary.read_text())["profiles"]
    columns = next(iter(profile.values()))
    if not ({c for c, v in columns.items() if v.get("samples_withheld")} == {"timestamp", "src_ip", "url", "password"}):
        raise AssertionError
    if not (set(columns["label"]["samples"]) == {"normal", "sqli"}):
        raise AssertionError(columns["label"])
    if not (display_path(Path.home() / "ML_IDS") == "~" + os.sep + "ML_IDS"):
        raise AssertionError
    return ("proposals, inspect summary and run.log hold no IP, URL token, password or timestamp from the data, but "
            "label samples stay; paths under the home folder are written as ~")


def _st_report_policy(ctx: _SelfTest) -> str:
    """Finding 13 (CWE-693, defense in depth for CWE-79): the reports forbid scripts and outside resources."""
    if not (ctx.project is not None):
        raise AssertionError("needs the end-to-end checks first")
    reports = [sorted((ctx.project / "results").glob(prefix + "_*"))[-1] / "report.html"
               for prefix in ("run", "evaluate")]
    for report in reports:
        page = report.read_text(encoding="utf-8")
        head = page[: page.index("</head>")]
        if not (REPORT_CSP in head and head.index(REPORT_CSP) < head.index("<title>")):
            raise AssertionError(report.parent.name)
        lowered = page.lower()
        for banned in ("<script", "<iframe", "<link", "src=\"http", "src='http", "url(http"):
            if not (banned not in lowered):
                raise AssertionError(f"{report.parent.name}/report.html contains {banned}")
    return ("both reports carry a Content-Security-Policy (no scripts, no network, images only as data: URIs) and "
            "contain no scripts or outside resources")


# ----------------------------------------------------------------------------
# Checks added in 1.4.0: the 80/20 split and the final models, classification
# reports without empty classes, and Parquet without pyarrow.
# ----------------------------------------------------------------------------

def _st_split_and_final(ctx: _SelfTest) -> str:
    """80/20 split, the validation share, and final models retrained on training plus validation data."""
    share_test, share_val = float(SETTINGS["split_test"]), float(SETTINGS["split_validation_share"])
    if not (share_test == 0.20 and share_val == 0.15 / 0.85):
        raise AssertionError((share_test, share_val))
    # Capping the capped training rows together with the validation rows keeps
    # the rows that capping all of them keeps (assemble_group relies on it).
    rng = np.random.default_rng(14)
    frame = pd.DataFrame({"__target__": rng.choice(["a", "b", "c"], 3000, p=[0.7, 0.2, 0.1]),
                          "__key__": rng.random(3000)})
    first, second = frame.iloc[:2400], frame.iloc[2400:]
    for cap in (50, 400, 3000):
        direct = per_class_cap(pd.concat([first, second]), cap, label="__target__")
        stepwise = per_class_cap(pd.concat([per_class_cap(first, cap, label="__target__"), second]), cap,
                                 label="__target__")
        if not (sorted(direct.index) == sorted(stepwise.index)):
            raise AssertionError(f"capping in two steps kept other rows (cap {cap})")
    # A dataset the tool splits itself: 20% test records, stratified by class,
    # and validation rows taken out of the other 80%.
    _, groups = _st_ingest(ctx, ctx.paths["cic_dir"])
    group = groups[0]
    read_group_files(group, keep_sample=True, collected={})
    assemble_group(group)
    sizes = group.split_sizes["CIC-IDS2017"]
    slack = group.test["__target__"].nunique() + 1  # rounding, one row per class at most
    if not (abs(sizes["test"] - share_test * sum(sizes.values())) <= slack):
        raise AssertionError(sizes)
    if not (abs(sizes["validation"] - share_val * (sizes["train"] + sizes["validation"])) <= slack):
        raise AssertionError(sizes)
    counts = pd.concat([group.train, group.val, group.test])["__target__"].value_counts()
    tested = group.test["__target__"].value_counts()
    for cls, n in counts.items():
        if n >= 50 and not (0.12 <= tested.get(cls, 0) / n <= 0.28):
            raise AssertionError(f"{cls}: {tested.get(cls, 0)} of {n} rows in the test split (not stratified)")
    # Official files: the test file whole, validation rows from the training
    # file at the same share (the KDD group was assembled by an earlier check).
    kdd = next(g for g in ctx.groups if g.gid == "kdd")
    nsl = kdd.split_sizes["nsl_kdd"]
    if not (nsl["test"] == 627 and abs(nsl["validation"] - share_val * (nsl["train"] + nsl["validation"])) <= 6):
        raise AssertionError(nsl)
    # The final models' rows: training plus validation data, nothing else.
    hashes = lambda f: set(f["__fhash__"].to_numpy(dtype=np.uint64).tolist())  # noqa: E731
    if not (len(group.final) == len(group.train) + len(group.val)
            and hashes(group.final) == hashes(group.train) | hashes(group.val)):
        raise AssertionError((len(group.final), len(group.train), len(group.val)))
    if not (not hashes(group.final) & hashes(group.test)):
        raise AssertionError("a dataset the tool splits must not train on its own test records")
    # Selection, then the final models.
    result = train_group(group, Budget(5), 1.0)
    models = result.models
    rf, svm, mlp, iso = (models[n] for n in ("random_forest", "svm", "mlp", "isolation_forest"))
    before = {name: mr.model for name, mr in models.items()}
    chosen = (rf.extra["threshold"], dict(rf.extra["thresholds"]), dict(rf.params))
    target_share = float(iso.extra["target_fpr"])
    epoch = int(mlp.extra["best_epoch"])
    # t_ counts the training records a network has seen: epochs times rows.
    if not (before["mlp"].named_steps["clf"].t_ == epoch * mlp.train_rows):
        raise AssertionError("the selection network should hold its best epoch's weights")
    # Permutation importance was measured with the model fit during selection,
    # on validation rows, before the final retraining.
    sample = stratified_cap(group.val, int(SETTINGS["permutation_max_rows"]), label="__target__")
    with quiet_warnings():
        perm = permutation_importance(before["random_forest"], sample[result.features],
                                      sample["__target__"].astype(object), scoring="f1_macro",
                                      n_repeats=int(SETTINGS["permutation_repeats"]), random_state=RANDOM_SEED,
                                      n_jobs=1)
    if not (np.allclose(perm.importances_mean, [result.importances["permutation"][f] for f in result.features])):
        raise AssertionError("permutation importance must come from the selection model on validation rows")
    # A model whose second fit fails keeps its fit from selection, with a warning.
    broken = copy.deepcopy(result)
    broken.models["mlp"].params = {"hidden_layer_sizes": (-1,)}
    fit_final_models(broken)
    if not (broken.final_training["retraining_failed"] == ["mlp"]
            and broken.models["mlp"].extra["trained_on"] == SELECTION_DATA
            and any("could not be retrained" in w for w in broken.warnings)
            and broken.models["random_forest"].extra["trained_on"] == FINAL_DATA):
        raise AssertionError(broken.final_training)
    fit_final_models(result)
    if not (group.val is None):
        raise AssertionError("no validation data may be left once the final models are fit")
    if not (rf.model is not before["random_forest"] and rf.train_rows == len(group.final)):
        raise AssertionError((rf.train_rows, len(group.final)))
    new_params = rf.model.named_steps["clf"].get_params()
    old_params = before["random_forest"].named_steps["clf"].get_params()
    per_tree = int(MODEL_SETTINGS["random_forest"]["max_rows_per_tree"])
    if not ({k: v for k, v in new_params.items() if k != "max_samples"}
            == {k: v for k, v in old_params.items() if k != "max_samples"}
            and round(new_params["max_samples"] * len(group.final)) == per_tree):
        raise AssertionError("the final Random Forest must keep the chosen settings and the per-tree cap")
    if not ((rf.extra["threshold"], rf.extra["thresholds"], rf.params) == chosen):
        raise AssertionError("Random Forest's thresholds and settings chosen during selection must be kept")
    # The Isolation Forest keeps its operating point: its cutoff flags the
    # same share of benign records, now of its own benign training rows.
    benign_final = group.final[group.final["__target__"] == "benign"]
    flagged = float(np.mean(iso.model.score_samples(benign_final[result.features]) < iso.extra["threshold"]))
    if not (abs(flagged - target_share) <= 0.01 and models["rf_plus_iforest"].extra["iso_threshold"]
            == iso.extra["threshold"]):
        raise AssertionError((flagged, target_share))
    if not (mlp.model is not before["mlp"] and mlp.model.named_steps["clf"].t_ == epoch * mlp.train_rows):
        raise AssertionError("the final network must train for the best epoch found with early stopping")
    if not (mlp.train_rows == len(per_class_cap(group.final, int(MODEL_SETTINGS["mlp"]["class_cap"]),
                                                label="__target__"))):
        raise AssertionError(mlp.train_rows)
    if not (iso.model is not before["isolation_forest"]
            and iso.train_rows == int((group.final["__target__"] == "benign").sum())):
        raise AssertionError(iso.train_rows)
    if not (svm.model is before["svm"] and svm.extra["trained_on"] == SELECTION_DATA
            and result.final_training["kept_from_selection"] == ["svm"]):
        raise AssertionError(result.final_training)
    if not (models["rf_plus_iforest"].model == {"rf": rf.model, "iso": iso.model}):
        raise AssertionError("the combined detector must use the final models")
    if not (result.train_raw_labels == sorted(set(group.final["__raw__"]))):
        raise AssertionError("never-seen attack types must be judged against the final training data")
    if not ("training plus validation data" in result.training_rows["random_forest"]
            and "not retrained" in result.training_rows["svm"]):
        raise AssertionError(result.training_rows)
    evaluate_group(result, Budget(5))
    if not (rf.test["rows"] == len(group.test) and rf.test["binary"]["detection_rate"] is not None):
        raise AssertionError("the test records must be scored by the final models")
    return (f"CIC-IDS2017 split {sizes['train']}/{sizes['validation']}/{sizes['test']} (80/20, validation "
            f"{share_val:.1%} of the 80%); NSL-KDD's official test file whole; Random Forest {len(group.train)} rows "
            f"in selection, {rf.train_rows} in the final model with the same settings and thresholds; the network "
            f"retrained for its best epoch ({epoch}); the SVM keeps its selection fit; no validation data left")


def _st_empty_classes(ctx: _SelfTest) -> str:
    """Classification reports leave out classes with no test records; macro averages cover the rest."""
    trained = ["benign", "dos", "probe", "malware", "brute_force", "web_attack"]
    y_true = np.array(["benign"] * 50 + ["dos"] * 50, dtype=object)
    y_pred = np.array(["benign"] * 45 + ["probe"] * 5 + ["dos"] * 48 + ["benign"] * 2, dtype=object)
    m, _ = evaluate_predictions(y_true, y_pred, None, [], None, True, trained_classes=trained)
    if not (m["labels"] == ["benign", "dos"]):
        raise AssertionError(m["labels"])
    expected = f1_score(y_true, y_pred, labels=["benign", "dos"], average="macro", zero_division=0)
    with_empty = f1_score(y_true, y_pred, labels=trained, average="macro", zero_division=0)
    if not (abs(m["macro_f1"] - expected) < 1e-12 and m["macro_f1"] > with_empty):
        raise AssertionError((m["macro_f1"], expected, with_empty))
    if not (not set(m["classification_report"]) & {"probe", "malware", "brute_force", "web_attack"}):
        raise AssertionError(list(m["classification_report"]))
    if not (m["matrix_labels"] == class_order(trained)):
        raise AssertionError("confusion matrices still list every trained class")
    binary, _ = evaluate_predictions(np.array(["dos"] * 10, dtype=object),
                                     np.array(["malicious"] * 8 + ["benign"] * 2, dtype=object), None, [], None, False)
    if not (binary["labels"] == ["malicious"] and binary["binary"]["detection_rate"] == 0.8):
        raise AssertionError(binary["labels"])
    # Per dataset: one dataset of a group lacks some of the group's classes.
    raw = ["normal"] * 50 + ["neptune"] * 50 + ["satan"] * 10 + ["phf"] * 10 + ["normal"] * 10
    test = pd.DataFrame({"__dataset__": ["A"] * 100 + ["B"] * 30, "__file__": "f", "__raw__": raw})
    y = np.r_[y_true, np.array(["probe"] * 10 + ["web_attack"] * 10 + ["benign"] * 10, dtype=object)]
    pred = np.r_[y_pred, np.array(["probe"] * 10 + ["dos"] * 10 + ["benign"] * 10, dtype=object)]
    by_dataset, _ = dataset_results(test, y, pred, None, [], None, True, trained, set(), None)
    if not (by_dataset["A"]["labels"] == ["benign", "dos"]
            and by_dataset["B"]["labels"] == ["benign", "probe", "web_attack"]):
        raise AssertionError({d: v["labels"] for d, v in by_dataset.items()})
    table = _report_table(by_dataset["A"])
    if not ("probe" not in table and "macro avg" in table):
        raise AssertionError("an empty class reached the report's table")
    return (f"macro-F1 {m['macro_f1']:.3f} over the two classes with test records, not {with_empty:.3f} with four "
            "empty classes; per dataset and per model; confusion matrices unchanged")


def _st_no_pyarrow(ctx: _SelfTest) -> str:
    """Without pyarrow, Parquet inputs are skipped with a reason and the self-test skips its Parquet checks."""
    base = ctx.root / "no_pyarrow"
    base.mkdir(exist_ok=True)
    (base / "flows.parquet").write_bytes(b"PAR1" + bytes(64) + b"PAR1")
    saved = {name: sys.modules.get(name) for name in ("pyarrow", "pyarrow.parquet")}
    try:
        for name in saved:
            sys.modules[name] = None  # makes "import pyarrow" fail, as on a Python without it
        ready, reason = parquet_support()
        specs, _ = _st_ingest(ctx, base / "flows.parquet")
    finally:
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module
    if not (not ready and "not installed" in reason):
        raise AssertionError(reason)
    if not (specs[0].status == "skipped" and "pyarrow is not installed" in specs[0].reason):
        raise AssertionError((specs[0].status, specs[0].reason))
    without = _SelfTest(root=ctx.root, parquet=False, parquet_reason=reason)
    for check in (_st_parquet_version, _st_parquet_bomb):
        try:
            check(without)
            raise AssertionError(f"{check.__name__} ran without pyarrow")
        except _SkipCheck as skipped:
            if not (str(skipped) == reason):
                raise AssertionError(str(skipped))
    return ("a Parquet file is skipped with a clear reason when pyarrow is missing; the self-test then reports its "
            "two Parquet checks as skipped and runs everything else")


SELFTEST_CHECKS: list[tuple[str, Callable[[_SelfTest], str]]] = [
    ("Script hygiene and taxonomy", _st_basics),
    ("Column names, duplicates and alias table", _st_names),
    ("Label normalization and taxonomy mapping", _st_labels),
    ("Delimiter, header and encoding detection", _st_delimiters),
    ("KDD layouts, NSL-KDD difficulty, unlabeled files, ARFF", _st_kdd_layouts),
    ("Duplicate copies and subsets, official splits", _st_duplicates),
    ("Leakage safeguards", _st_leakage),
    ("CIC-IDS2017 quirks", _st_cic),
    ("Binary label plus attack category (UNSW-NB15)", _st_unsw),
    ("Unknown layouts and label confirmation", _st_uncertain),
    ("Files sorted by label; a feature is never the label", _st_sorted_labels),
    ("CIC-DDoS2019 labels and never-seen attack types", _st_ddos_labels),
    ("Dataset names across runs", _st_dataset_names),
    ("Occurrence counts, conflicting labels, leakage guard, false-positive sources", _st_conflicts),
    ("Proposal file validation", _st_proposal_validation),
    ("Preprocessing fit on training data only", _st_preprocessing),
    ("Alert threshold rule and flagging by attack probability", _st_threshold),
    ("Derived features and cross-validated family selection", _st_derived),
    ("Per-dataset thresholds, held-out attack types weighted equally", _st_dataset_thresholds),
    ("Random Forest training size and the time budget", _st_training_size),
    ("80/20 split, validation share, final models on training plus validation data", _st_split_and_final),
    ("Classification reports leave out classes with no test records", _st_empty_classes),
    ("Signature rules for UNSW-NB15 and web request data", _st_rules),
    ("Archive security limits", _st_archives),
    ("File, row, column and output-path limits", _st_limits),
    ("CSV formula injection, HTML escaping, pickle files", _st_outputs),
    ("Error messages", _st_errors),
    ("Malformed, empty and unusual input files", _st_malformed),
    ("Security 1: text patterns run in linear time (no ReDoS)", _st_regex_safety),
    ("Security 2: outputs replace planted links, never follow them", _st_output_links),
    ("Security 3: line-length and chunk limits on text files", _st_long_lines),
    ("Security 4: Parquet only with pyarrow 14.0.1 or newer", _st_parquet_version),
    ("Security 5: Parquet metadata, declared and decoded size limits", _st_parquet_bomb),
    ("Parquet files when pyarrow is missing", _st_no_pyarrow),
    ("Security 6: models only with skops 0.13.0 or newer", _st_skops_version),
    ("Security 7: model files size-checked before skops opens them", _st_model_archive),
    ("Security 8: zip member list checked before it is parsed", _st_zip_directory),
    ("Security 9: deeply nested JSON in proposals, manifests, metrics", _st_json_depth),
    ("Security 10: numbers too long for int() in headerless files", _st_huge_numbers),
    ("Security 11: control characters and chart text from input files", _st_log_injection),
    ("Security 12: no raw data values or home paths in shared outputs", _st_sensitive_outputs),
    ("End-to-end train", _st_end_to_end),
    ("End-to-end evaluate and predict, model-loading safety", _st_evaluate_predict),
    ("Security 13: reports forbid scripts (Content-Security-Policy)", _st_report_policy),
    ("Accuracy trend across runs and versions", _st_trend),
    ("Same-distribution evaluation kept separate", _st_same_distribution),
]


def cmd_selftest(args: argparse.Namespace) -> int:
    """Run every check in a temporary folder and print PASS/FAIL lines."""
    global _CONSOLE_LEVEL_OVERRIDE
    root = Path(tempfile.mkdtemp(prefix="ml_ids_selftest_"))
    settings_backup = copy.deepcopy(SETTINGS)
    limits_backup = copy.deepcopy(SECURITY_LIMITS)
    models_backup = copy.deepcopy(MODEL_SETTINGS)
    debug = bool(args.debug)
    print(f"ml_ids.py version {__version__} self-test (temporary folder: {shown(root, 120)})")
    started = time.monotonic()
    passed = failed = skipped = 0
    parquet, parquet_reason = parquet_support()
    if not parquet:
        print(f"Parquet checks will be skipped: {parquet_reason}. Everything else runs.")
    try:
        reset_write_roots()
        allow_writes_under(root)
        # Smaller models keep the self-test near two minutes.
        MODEL_SETTINGS["random_forest"]["n_estimators"] = 40
        MODEL_SETTINGS["random_forest"]["max_rows_per_tree"] = 2_000  # exercises the per-tree cap
        MODEL_SETTINGS["random_forest"]["tuning_estimators"] = 20
        MODEL_SETTINGS["mlp"]["max_epochs"] = 15
        MODEL_SETTINGS["mlp"]["tuning_epochs"] = 3
        MODEL_SETTINGS["isolation_forest"]["n_estimators"] = 50
        SETTINGS["tuning_iterations"] = 2
        SETTINGS["permutation_max_rows"] = 400
        SETTINGS["permutation_repeats"] = 2
        ctx = _SelfTest(root=root, parquet=parquet, parquet_reason=parquet_reason)
        ctx.paths = build_selftest_data(root, parquet=parquet)
        for title, check in SELFTEST_CHECKS:
            t0 = time.monotonic()
            _CONSOLE_LEVEL_OVERRIDE = logging.DEBUG if debug else logging.CRITICAL
            setup_logging(debug)
            settings_now = copy.deepcopy(SETTINGS)
            try:
                reset_write_roots()
                allow_writes_under(root)
                detail = check(ctx)
                passed += 1
                print(f"[PASS] {title} ({time.monotonic() - t0:.1f}s): {shown(detail, 300)}")
            except _SkipCheck as reason:
                skipped += 1
                print(f"[SKIP] {title}: {shown(reason, 300)}")
            except Exception as exc:
                failed += 1
                message = exc.message if isinstance(exc, IDSError) else str(exc)
                print(f"[FAIL] {title}: {type(exc).__name__}: {shown(message, 300)}")
                if debug:
                    traceback.print_exc()
            finally:
                SETTINGS.clear()
                SETTINGS.update(settings_now)
            sys.stdout.flush()
    finally:
        _CONSOLE_LEVEL_OVERRIDE = None
        SETTINGS.clear()
        SETTINGS.update(settings_backup)
        SECURITY_LIMITS.clear()
        SECURITY_LIMITS.update(limits_backup)
        MODEL_SETTINGS.clear()
        MODEL_SETTINGS.update(models_backup)
        setup_logging(debug)
        if getattr(args, "keep", False):
            print(f"Self-test files kept in {shown(root, 200)}")
        else:
            shutil.rmtree(root, ignore_errors=True)
    total = passed + failed
    print(f"Self-test finished in {time.monotonic() - started:.0f}s: {passed}/{total} checks passed"
          + (f", {failed} FAILED" if failed else "")
          + (f"; {skipped} skipped because {parquet_reason}." if skipped else "."))
    return 0 if failed == 0 else 1


# =============================================================================
# SECTION 15. COMMAND-LINE INTERFACE
# =============================================================================

def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--project-dir", metavar="DIR",
                        help="project folder (default: MyDrive/ML_IDS in Colab, ./ML_IDS elsewhere)")
    common.add_argument("--debug", action="store_true", help="show full error details and stack traces")
    common.add_argument("--seed", type=int, metavar="N", help=f"random seed (default {RANDOM_SEED})")
    labels = argparse.ArgumentParser(add_help=False)
    labels.add_argument("--label-column", metavar="NAME", help="use this column as the label wherever it exists "
                        "(confirms and saves the layout proposal)")
    labels.add_argument("--benign-value", metavar="VALUE", help="for 0/1 labels: the value that means benign")

    parser = argparse.ArgumentParser(
        prog="ml_ids.py",
        description="Machine-learning intrusion detection system (offline, recorded datasets).",
        epilog="Run 'python ml_ids.py <command> -h' for the options of one command.")
    parser.add_argument("--version", action="version", version=f"ml_ids.py {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="command")

    selftest = sub.add_parser("selftest", parents=[common], help="offline checks on synthetic data")
    selftest.add_argument("--keep", action="store_true", help="keep the temporary self-test folder")

    inspect = sub.add_parser("inspect", parents=[common, labels], help="check ingestion before training")
    inspect.add_argument("--data", metavar="PATH", help="file or folder to inspect (default: <project>/data)")

    train = sub.add_parser("train", parents=[common, labels], help="train, evaluate and write the report")
    train.add_argument("--data", metavar="PATH", help="file or folder with datasets (default: <project>/data)")
    train.add_argument("--max-rows-per-file", type=int, metavar="N",
                       help=f"stratified sample per file (default {SETTINGS['max_rows_per_file']:,})")
    train.add_argument("--max-rows-per-class", type=int, metavar="N",
                       help=f"SVM training rows per class (default {SETTINGS['max_rows_per_class']:,})")
    train.add_argument("--time-budget", type=float, metavar="MINUTES",
                       help=f"overall time budget (default {SETTINGS['time_budget_minutes']})")
    train.add_argument("--min-class-rows", type=int, metavar="N",
                       help=f"smaller classes are merged or excluded (default {SETTINGS['min_class_rows']})")
    train.add_argument("--select-metric", choices=["macro_f1", "weighted_f1", "accuracy"],
                       help="validation metric used to pick the prediction model (default macro_f1)")
    train.add_argument("--n-jobs", type=int, metavar="N", help="CPU cores for Random Forest (default: all)")
    train.add_argument("--skip-uncertain", action="store_true",
                       help="leave out files whose label column is uncertain instead of stopping")
    train.add_argument("--rf-max-rows-per-class", type=int, metavar="N",
                       help=f"Random Forest training rows per class (default {SETTINGS['rf_max_rows_per_class']:,})")
    train.add_argument("--detection-target", type=float, metavar="P",
                       help=f"detection rate the alert threshold aims for (default {SETTINGS['detection_target']})")
    train.add_argument("--fpr-cap", type=float, metavar="P",
                       help=f"highest false-positive rate the threshold may allow (default {SETTINGS['fpr_cap']})")
    train.add_argument("--same-distribution", action="store_true",
                       help="ignore official train/test files and split every dataset 80/20 at random "
                            "(labeled as a same-distribution evaluation)")

    model_choices = ["selected", "all"] + list(SUPERVISED_MODELS) + ["isolation_forest", "rf_plus_iforest", "dummy", "rules"]
    evaluate = sub.add_parser("evaluate", parents=[common, labels], help="score saved models on a new labeled file")
    evaluate.add_argument("--file", required=True, metavar="PATH", help="labeled file (or folder) to evaluate")
    evaluate.add_argument("--model", choices=model_choices, default="selected",
                          help="model to evaluate (default: the selected model; 'all' for every saved model)")
    evaluate.add_argument("--group", metavar="NAME", help="schema group to use (default: best feature match)")
    evaluate.add_argument("--max-rows", type=int, metavar="N", help="stratified sample size per file")
    evaluate.add_argument("--dataset", metavar="NAME",
                          help="use this training dataset's own alert threshold (default: the group's default "
                               "threshold, because a new file's dataset is unknown)")

    predict = sub.add_parser("predict", parents=[common, labels], help="write alerts for unlabeled records")
    predict.add_argument("--file", required=True, metavar="PATH", help="file (or folder) of records to score")
    predict.add_argument("--model", choices=["selected"] + list(SUPERVISED_MODELS), default="selected",
                         help="model to use (default: the selected model)")
    predict.add_argument("--group", metavar="NAME", help="schema group to use (default: best feature match)")
    predict.add_argument("--block-threshold", type=float, metavar="P",
                         help=f"confidence needed to recommend 'block' (default {SETTINGS['block_threshold']})")
    predict.add_argument("--max-rows", type=int, metavar="N", help="score at most N records per file")
    predict.add_argument("--dataset", metavar="NAME",
                         help="use this training dataset's own alert threshold (default: the group's default "
                              "threshold, because a new file's dataset is unknown)")
    return parser


def _log_warning(message: Any, category: type, filename: str, lineno: int, file: Any = None,
                 line: Optional[str] = None) -> None:
    """Library warnings go to the run log (and the console only with --debug)."""
    LOG.debug("%s: %s", getattr(category, "__name__", "Warning"), shown(message, 300))


def main(argv: Optional[Sequence[str]] = None) -> int:
    make_console_safe()
    warnings.showwarning = _log_warning
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.command:
        parser.print_help()
        return 2
    debug = bool(getattr(args, "debug", False))
    setup_logging(debug)
    handlers: dict[str, Callable[[argparse.Namespace], int]] = {
        "selftest": cmd_selftest, "inspect": cmd_inspect, "train": cmd_train,
        "evaluate": cmd_evaluate, "predict": cmd_predict,
    }
    try:
        apply_cli_settings(args)
        return handlers[args.command](args)
    except LabelUncertainError as exc:
        LOG.error(exc.message)
        return 3
    except IDSError as exc:
        LOG.error(exc.message)
        if exc.hint:
            LOG.error("Hint: %s", exc.hint)
        if debug:
            LOG.error(traceback.format_exc())
        return 2
    except KeyboardInterrupt:
        LOG.error("Interrupted by the user.")
        return 130
    except MemoryError:
        LOG.error("Out of memory. Lower --max-rows-per-file or --max-rows-per-class and try again.")
        return 1
    except Exception as exc:  # anything unexpected: short message unless --debug
        LOG.error("Unexpected error (%s). Re-run with --debug for details.", type(exc).__name__)
        if debug:
            LOG.error(traceback.format_exc())
        return 1


if __name__ == "__main__":
    sys.exit(main())
