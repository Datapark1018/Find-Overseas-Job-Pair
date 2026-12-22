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
from config import API_KEY, OLLAMA_LLM_MODEL, OLLAMA_BASE_URL

import os
from langchain_ollama import ChatOllama
from pydantic import BaseModel

from config import API_KEY, OLLAMA_LLM_MODEL, OLLAMA_BASE_URL, ROOT_DIR

root_dir = ROOT_DIR
source_dir = root_dir / 'source'

class Translation(BaseModel):
    translation: str

model = ChatOllama(model=OLLAMA_LLM_MODEL, base_url=OLLAMA_BASE_URL, reasoning=False, temperature=0.0,)
translator = model.with_structured_output(Translation)

def get_ncs_job_description(df: pd.DataFrame) -> pd.DataFrame:
    columns_dict = {
        "ncsLclasCd" : "NCS_LCLAS_CD",
        "ncsMclasCd" : "NCS_MCLAS_CD",
        "ncsSclasCd" : "NCS_SCLAS_CD",
        "ncsSubdCd" : "NCS_SUBD_CD",
        "task_code" : "NCS_CL_CD",
    }

    payload = {
        "serviceKey" : API_KEY,
        "pageNo" : 1,
        "numOfRows" : 10,
        "USG_YN" : "Y",
        "NCS_LCLAS_CD" : "",
        "NCS_MCLAS_CD" : "",
        "NCS_SCLAS_CD" : "",
        "NCS_SUBD_CD" : "",
        "NCS_CL_CD" : "",
    }

    url = "https://apis.data.go.kr/B490007/hrdkapi"
    endpoint = "NCS004"

    url_with_params = url + "/" + endpoint + "?" + urlencode(payload)
    df["job_description"] = None
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Fetching data"):
        for key, value in columns_dict.items():
            payload[value] = row[key]
        url_with_params = url + "/" + endpoint + "?" + urlencode(payload)
        response = requests.get(url_with_params)
        data = response.json()
        description = data["response"]["body"]["items"]["item"][0]["DUTY_DEF"]
        df.at[idx, "job_description"] = description

    return df


def translate_job_title(text: str) -> str:
    prompt = f"""
    <ROLE>
        You are an expert in occupational classification and English job title normalization.
    </ROLE>

    <INSTRUCTION>
        1. Interpret the Korean occupational hierarchy separated by ">".
        2. Use parent categories only to understand the occupational context.
        3. Convert the most specific category into a natural English job title.
        4. Use standardized terminology commonly found in international job postings.
        5. Preserve the core responsibilities and professional specialization.
        6. Express the occupation as a job title rather than a task or activity.
        7. Do not infer seniority, managerial authority, or qualifications unless explicitly stated.
        8. Prefer concise job titles of 2 to 6 words.
    </INSTRUCTION>

    <OUTPUT_RULES>
        - Return exactly one English job title.
        - Use Title Case.
        - Do not include hierarchical categories.
        - Do not include explanations, alternatives, or quotation marks.
        - Return only the job title.
    </OUTPUT_RULES>

    <KOREAN_TEXT>
    {text.strip()}
    </KOREAN_TEXT>
    """

    response = translator.invoke(prompt)
    return response.translation.strip()


def translate_description(text: str) -> str:
    prompt = f"""
    <ROLE>
        You are a professional translator specializing in occupational
        classifications and job descriptions.
    </ROLE>

    <INSTRUCTION>
        Translate the following Korean text into English.
        Preserve the original meaning and occupational terminology.
        Do not add, omit, summarize, or interpret any information.
    </INSTRUCTION>

    <KOREAN_TEXT>
        {text.strip()}
    </KOREAN_TEXT>
    """

    response = translator.invoke(prompt)
    return response.translation.strip()


def main(df: pd.DataFrame) -> pd.DataFrame:
    df = get_ncs_job_description(df)

    df["job_description_en"] = None
    df["job_name_en"] = None

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Translating description and job title"):
        df.at[idx, "job_description_en"] = translate_description(row["job_description"])
        df.at[idx, "job_title_en"] = translate_job_title(row["job_title"])

    return df