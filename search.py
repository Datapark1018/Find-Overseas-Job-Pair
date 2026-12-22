# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "numpy", "pandas", "rank-bm25", "scikit-learn", "sentence-transformers>=5.1,<7",
#     "langchain-ollama", "matplotlib", "seaborn", "python-dotenv", "requests", "tqdm",
# ]
# ///

"""NCS 직무별 O*NET 검색. 저장된 단계를 재사용하며 --refresh로 전체 갱신한다."""

import argparse
import hashlib
import json
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from config import OLLAMA_LLM_MODEL, ROOT_DIR
from process.preprocess_onet import main as preprocess_onet

OUTPUT = ROOT_DIR / "output"
E5 = "intfloat/e5-large-v2"
JOBBERT = "TechWolf/JobBERT-v2"
RERANKER = "BAAI/bge-reranker-v2-m3"
RRF_K = 60
TOP_K = 20
CHANNELS = ["bm25", "e5", "jobbert"]
RANK_COLUMNS = [f"{name}_rank" for name in CHANNELS]


def prepare_ncs():
    from process.postprocess_ncs import main as postprocess_ncs
    from process.preprocess_ncs import main as preprocess_ncs

    ncs = postprocess_ncs(preprocess_ncs())
    return ncs[[
        "dutySvcNo", "sub_name", "job_description", "job_title_en", "job_description_en"
    ]].rename(columns={
        "sub_name": "ncs_title_ko",
        "job_description": "ncs_description_ko",
        "job_title_en": "job_title",
        "job_description_en": "job_description",
    })


def tokenize(text):
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [word for word in words if word not in ENGLISH_STOP_WORDS]


def cosine_scores(model_name, queries, documents, **kwargs):
    from sentence_transformers import SentenceTransformer

    print(f"Encoding with {model_name}", flush=True)
    model = SentenceTransformer(model_name)
    vectors = model.encode(
        queries + documents, batch_size=16, normalize_embeddings=True,
        show_progress_bar=True, **kwargs
    )
    return vectors[:len(queries)] @ vectors[len(queries):].T


def hybrid_search(ncs, onet, top_k=None):
    from rank_bm25 import BM25Okapi

    ncs_jd = ncs["job_description"].tolist()
    onet_jd = onet["job_description"].tolist()

    # 직무 설명은 키워드와 의미를 각각 비교한다.
    bm25 = BM25Okapi([tokenize(text) for text in onet_jd])
    bm25_scores = np.stack([bm25.get_scores(tokenize(text)) for text in ncs_jd])
    e5_scores = cosine_scores(
        E5,
        ["query: " + text for text in ncs_jd],
        ["query: " + text for text in onet_jd],
    )

    # JobBERT의 직무명 전용 경로를 양쪽에 적용한다.
    title_scores = cosine_scores(
        JOBBERT,
        ncs["job_title"].tolist(),
        onet["job_title"].tolist(),
        task="anchor",
    )

    results = []
    for i, row in enumerate(ncs.itertuples(index=False)):
        scores = pd.DataFrame({
            "bm25": bm25_scores[i],
            "e5": e5_scores[i],
            "jobbert": title_scores[i],
        })
        # RRF: 세 순위를 동일 가중치로 합산하고 BM25 무매칭은 제외한다.
        ranks = scores.rank(ascending=False)
        ranks.loc[scores["bm25"] <= 0, "bm25"] = np.nan
        scores[RANK_COLUMNS] = ranks
        scores["rrf"] = (1 / (RRF_K + ranks)).sum(axis=1)
        scores["consensus_at_20"] = ranks.le(20).sum(axis=1)
        scores["onet_code"] = onet["onet_code"].to_numpy()
        scores["onet_title"] = onet["job_title"].to_numpy()
        scores = scores.sort_values(["rrf", "onet_code"], ascending=[False, True])
        scores.insert(0, "rrf_rank", np.arange(1, len(scores) + 1))
        scores.insert(0, "ncs_title", row.job_title)
        scores.insert(0, "ncs_title_ko", row.ncs_title_ko)
        scores.insert(0, "ncs_code", row.dutySvcNo)
        results.append(scores.iloc[:top_k])
    return pd.concat(results, ignore_index=True)


def rerank(scores, ncs, onet):
    from sentence_transformers import CrossEncoder
    from torch import nn

    candidates = scores.loc[scores["rrf_rank"] <= TOP_K].copy()
    candidates["ncs_description"] = candidates["ncs_code"].map(
        ncs.set_index("dutySvcNo")["job_description"]
    )
    candidates["onet_description"] = candidates["onet_code"].map(
        onet.set_index("onet_code")["job_description"]
    )
    text_columns = ["ncs_title", "ncs_description", "onet_title", "onet_description"]
    if candidates[text_columns].isna().any().any():
        raise ValueError("Missing title or description for reranking")
    pairs = [
        (f"{r.ncs_title}\n{r.ncs_description}", f"{r.onet_title}\n{r.onet_description}")
        for r in candidates.itertuples(index=False)
    ]
    print(f"Reranking {len(pairs)} pairs with {RERANKER}", flush=True)
    # 원시 점수(logit)를 그대로 사용한다. 적합 확률로 해석하지 않는다.
    model = CrossEncoder(RERANKER, activation_fn=nn.Identity())
    logits = model.predict(pairs, batch_size=8, show_progress_bar=True)
    candidates["reranker_score"] = np.asarray(logits).reshape(-1)
    if not np.isfinite(candidates["reranker_score"]).all():
        raise ValueError("BGE returned a non-finite score")
    candidates = candidates.sort_values(
        ["ncs_code", "reranker_score", "rrf_rank"], ascending=[True, False, True]
    )
    candidates.insert(3, "rerank_rank", candidates.groupby("ncs_code").cumcount() + 1)
    candidates["rank_change"] = candidates["rrf_rank"] - candidates["rerank_rank"]
    first = [
        "ncs_code", "ncs_title_ko", "ncs_title", "rerank_rank", "onet_code", "onet_title",
        "reranker_score", "rrf_rank", "rank_change", "rrf", "consensus_at_20",
    ]
    columns = first + CHANNELS + RANK_COLUMNS + ["ncs_description", "onet_description"]
    return candidates[columns].reset_index(drop=True)


def jaccard(left, right):
    left, right = set(left), set(right)
    return len(left & right) / len(left | right)


def evaluate(scores, reranked):
    """정답 없이 순위 변화, 모델 합의, RRF 가중치 민감도를 확인한다."""
    rows = []
    for code, pool in scores.groupby("ncs_code", sort=False):
        before = pool.sort_values("rrf_rank").head(TOP_K)
        after = reranked[reranked["ncs_code"] == code].sort_values("rerank_rank")
        if not before.onet_code.is_unique or sorted(before.onet_code) != sorted(after.onet_code):
            raise ValueError(f"Candidate mismatch for {code}")

        # 전체 직업에서 검색 채널 하나씩 가중치를 2배로 바꾼 뒤 상위 3개를 비교한다.
        overlap = []
        for col in RANK_COLUMNS:
            weighted = pool["rrf"] + 1 / (RRF_K + pool[col].fillna(np.inf))
            changed = pool.loc[weighted.nlargest(3).index, "onet_code"]
            overlap.append(jaccard(before.onet_code.head(3), changed))

        # 같은 후보 20개에 대해 재정렬 전후의 순위를 비교한다.
        first = after.iloc[0]
        gaps = -after["reranker_score"].diff().reset_index(drop=True)
        rows.append({
            "ncs_code": code,
            "ncs_title_ko": first.ncs_title_ko,
            "rrf_top1": before.iloc[0].onet_title,
            "reranker_top1": first.onet_title,
            "top1_changed": before.iloc[0].onet_code != first.onet_code,
            "spearman_at_20": after.rrf_rank.corr(after.rerank_rank, method="spearman"),
            "kendall_tau_at_20": after.rrf_rank.corr(after.rerank_rank, method="kendall"),
            "jaccard_at_3": jaccard(before.onet_code.head(3), after.onet_code.head(3)),
            "top1_consensus_at_20": first.consensus_at_20,
            "bge_gap_1_2": gaps.get(1, np.nan),
            "bge_gap_3_4": gaps.get(3, np.nan),
            "rrf_stability_at_3": np.mean(overlap),
        })
    return pd.DataFrame(rows)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_csv(df, path):
    data = df.to_csv(index=False).encode("utf-8-sig")
    if path.exists() and path.read_bytes() == data:
        return
    tmp = path.with_suffix(".csv.tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def main(refresh=False):
    OUTPUT.mkdir(exist_ok=True)
    manifest = OUTPUT / "run.json"
    state = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else {}

    def save_state():
        data = json.dumps(state, indent=2, ensure_ascii=False).encode("utf-8")
        if not manifest.exists() or manifest.read_bytes() != data:
            tmp = manifest.with_suffix(".json.tmp")
            tmp.write_bytes(data)
            tmp.replace(manifest)

    def stage(name, inputs, build):
        path = OUTPUT / f"{name}.csv"
        previous = state.get(name, {})
        if (not refresh and previous.get("inputs") == inputs and path.exists()
                and previous.get("sha256") == digest(path)):
            print(f"Reusing {path.name}")
        else:
            save_csv(build(), path)
            state[name] = {"inputs": inputs, "sha256": digest(path)}
            save_state()
        return pd.read_csv(path)

    ncs = stage("ncs_jobs", {
        "source": digest(ROOT_DIR / "source/ncs/raw/duty_list.json"),
        "preprocess": digest(ROOT_DIR / "process/preprocess_ncs.py"),
        "postprocess": digest(ROOT_DIR / "process/postprocess_ncs.py"),
        "translator": OLLAMA_LLM_MODEL,
    }, prepare_ncs)
    onet = preprocess_onet()
    scores = stage("hybrid_scores", {
        "ncs": state["ncs_jobs"]["sha256"],
        "onet": digest(ROOT_DIR / "source/onet/raw/occupation_data.csv"),
        "preprocess": digest(ROOT_DIR / "process/preprocess_onet.py"),
        "models": ["BM25Okapi", E5, JOBBERT],
        "rrf_k": RRF_K,
    }, lambda: hybrid_search(ncs, onet))
    reranked = stage("reranked_top20", {
        "hybrid": state["hybrid_scores"]["sha256"],
        "model": RERANKER,
        "top_k": TOP_K,
        "text_fields": ["job_title", "job_description"],
        "score": "logit",
    }, lambda: rerank(scores, ncs, onet))

    if len(scores) != len(ncs) * len(onet) or len(reranked) != len(ncs) * min(len(onet), TOP_K):
        raise ValueError("Unexpected number of retrieval or reranking results")
    metrics = evaluate(scores, reranked)
    top3 = reranked.loc[reranked["rerank_rank"] <= 3]
    save_csv(top3, OUTPUT / "top3.csv")
    save_csv(metrics, OUTPUT / "metrics.csv")
    state["metrics"] = {
        "scope": "직무별 순위 변화와 합의도 지표다. 정답 기반 정확도나 적합 확률을 나타내지 않는다.",
        "rank_change": "RRF 순위에서 BGE 순위를 뺀 값. 양수는 순위 상승.",
        "spearman_at_20 / kendall_tau_at_20": "같은 후보 20개의 RRF 순위와 BGE 순위 간 상관계수.",
        "jaccard_at_3": "재정렬 전후 상위 3개 후보의 교집합 크기를 합집합 크기로 나눈 값.",
        "top1_consensus_at_20": "BGE 1위를 각자 상위 20개에 포함한 검색 모델 수(0~3).",
        "bge_gap_1_2 / bge_gap_3_4": "BGE 원시 점수(logit) 기준 1·2위와 3·4위 간 차이.",
        "rrf_stability_at_3": "세 검색 모델의 가중치를 한 번에 하나씩 2배로 바꾸고, 원래 RRF 상위 3개와 비교한 Jaccard 평균.",
    }
    save_state()
    columns = ["ncs_title_ko", "rerank_rank", "rrf_rank", "onet_code", "onet_title", "reranker_score"]
    print(top3[columns].round(4).to_string(index=False))
    print(f"Results: {OUTPUT}")
    return top3, metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="NCS 조회와 번역부터 다시 실행")
    main(refresh=parser.parse_args().refresh)
