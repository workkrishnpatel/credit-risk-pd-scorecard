"""
Project wide configuration and fixed seed.

Author: Krishn Patel
M.Sc. Mathematics, 2025 to 2027
Department of Mathematics, IIT Bombay
"""

from pathlib import Path

SEED = 42
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
METRICS_PATH = OUTPUTS_DIR / "metrics.json"

APPLICATIONS_CSV = RAW_DIR / "loan_applications.csv"
PERFORMANCE_CSV = RAW_DIR / "repayment_performance.csv"
FEATURES_CSV = PROCESSED_DIR / "loan_features.csv"
TRAIN_CSV = PROCESSED_DIR / "train.csv"
TEST_CSV = PROCESSED_DIR / "test.csv"
WOE_TABLE_CSV = PROCESSED_DIR / "woe_iv_table.csv"
SCORECARD_CSV = PROCESSED_DIR / "scorecard_points.csv"
CUTOFF_CSV = PROCESSED_DIR / "cutoff_frontier.csv"
SEGMENT_CSV = PROCESSED_DIR / "segment_fairness.csv"

TEST_SIZE = 0.25
RANDOM_STATE = SEED
N_APPLICATIONS = 8000
DEFAULT_WINDOW_MONTHS = 24
LGD = 0.45
PDO = 20.0
BASE_SCORE = 600.0
BASE_ODDS = 50.0
