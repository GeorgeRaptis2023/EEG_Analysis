"""
Main entry point for the analysis pipeline.
Pipeline stages:
    1. Load data
    2. Preprocess
    3. Extract features
    4. Classify
    5. Evaluate 
    6. Visualise
"""
'''
    Runs:
    python main.py  # run full pipeline, all subjects
    python main.py --subject SBJ01  # single subject
    python main.py --subject SBJ01 --session S01 # single session
'''
import classification

import argparse
from pathlib import Path

import mne
import numpy as np
import pandas as pd

import config, data_loading, preprocessing, feature_extraction, evaluation, visualization

mne.set_log_level("WARNING")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subject", type=str, default=None)
    parser.add_argument("--session", type=str, default=None)
    parser.add_argument("--skip-viz", action="store_true")
    return parser.parse_args()



def make_directories():
    for d in [config.RESULTS_DIR, config.FIGURES_DIR, config.MODELS_DIR]:
        d.mkdir(parents=True, exist_ok=True)


def run_single_session(subject, session):
    """Run the full pipeline (xDAWN+LDA and P300Net CNN) for one subject / session."""
    print(f"Processing {subject} - {session}...")

    train_dict = data_loading.load_session(subject, session, split="Train")
    test_dict = data_loading.load_session(subject, session, split="Test")

    epochs_train = preprocessing.preprocess_session(train_dict)
    epochs_test = preprocessing.preprocess_session(test_dict)

    bench_df = evaluation.benchmark_classifiers(
        epochs_train,
        epochs_test,
        test_events=test_dict["events"],
        test_labels=test_dict["labels"],
        include_cnn=True,
    )
    bench_df.insert(0, "session", session)
    bench_df.insert(0, "subject", subject)

    return bench_df.to_dict(orient="records")


def run_subject(subject, sessions=None):
    """Run the pipeline for all sessions of one subject."""
    sessions = sessions or config.SESSIONS
    results = []
    for sess in sessions:
        results.extend(run_single_session(subject, sess))
    return results


def main():
    args = parse_args()
    make_directories()

    subjects = [args.subject] if args.subject else config.SUBJECTS
    all_results = []

    for subj in subjects:
        sessions = [args.session] if args.session else None
        results = run_subject(subj, sessions=sessions)
        all_results.extend(results)

    results_df = evaluation.aggregate_results(all_results)
    results_path = config.RESULTS_DIR / "results_summary.csv"
    results_df.to_csv(results_path, index=False)

    if not args.skip_viz:
        visualization.plot_performance_summary(results_df, save_path=config.FIGURES_DIR / "performance_summary.png")


if __name__ == "__main__":
    main()