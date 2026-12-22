from pathlib import Path
import pandas as pd
from config import ROOT_DIR

root_dir = ROOT_DIR
source_dir = root_dir / 'source'

def main() -> pd.DataFrame:
    df = pd.read_csv(source_dir / "onet/raw" / 'occupation_data.csv')
    df.columns = ["onet_code", "job_title", "job_description"]
    return df