import os, sys
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json
from tqdm import tqdm
from dotenv import load_dotenv
import requests
from urllib.parse import urlencode
from config import API_KEY, OLLAMA_LLM_MODEL, OLLAMA_BASE_URL, ROOT_DIR

root_dir = ROOT_DIR
source_dir = root_dir / 'source'

def get_ncs_duty_list() -> pd.DataFrame:
    data = json.loads(open(source_dir / 'ncs/raw/duty_list.json', encoding='utf-8').read())
    return pd.DataFrame(data["data"])

def preprocess_ncs_duty_list(df: pd.DataFrame) -> pd.DataFrame:
    ncs_columns = ["top_code", "top_name", "mid_code", "mid_name", "bot_code", "bot_name", "sub_code", "sub_name", "task_code", "task_name"]
    for column in ncs_columns:
        df[column] = None
    return df

def parse_ncs_categories(df: pd.DataFrame) -> pd.DataFrame:
    ncs_columns = ["top_code", "top_name", "mid_code", "mid_name", "bot_code", "bot_name", "sub_code", "sub_name", "task_code", "task_name"]
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Parsing categories"):
        categories = row["nme"].split(" > ")

        top_code = categories[0].split(".")[0]
        top_name = categories[0].split(".")[1]

        mid_code = categories[1].split(".")[0]
        mid_name = categories[1].split(".")[1]

        bot_code = categories[2].split(".")[0]
        bot_name = categories[2].split(".")[1]

        sub_code = categories[3].split(".")[0]
        sub_name = categories[3].split(".")[1]

        task_code = categories[-1].split("]")[0].lstrip("[")
        task_name = categories[-1].split("]")[-1]
        
        result = {
            "top_code": top_code,
            "top_name": top_name,
            "mid_code": mid_code,
            "mid_name": mid_name,
            "bot_code": bot_code,
            "bot_name": bot_name,
            "sub_code": sub_code,
            "sub_name": sub_name,
            "task_code": task_code,
            "task_name": task_name
        }

        for column in ncs_columns:
            df.at[idx, column] = result[column]
    
    return df

def parse_ncs_job_title(df: pd.DataFrame) -> pd.DataFrame:
    df["job_title"] = df[["top_name", "mid_name", "bot_name", "sub_name"]].apply(lambda titles: ">".join(dict.fromkeys(titles)), axis=1)
    return df


def main() -> pd.DataFrame:
    df_raw = get_ncs_duty_list()

    df = df_raw.copy()
    df = preprocess_ncs_duty_list(df)
    df = parse_ncs_categories(df)

    df = df[df["mid_name"].str.contains("사업관리")].reset_index(drop=True)
    df = df.groupby([x for x in df.columns if x not in ["task_code", "task_name", "ncsCompeUnitCd", "nme"]]).agg({"task_code": list, "task_name": list}).reset_index()

    df = parse_ncs_job_title(df)

    return df
