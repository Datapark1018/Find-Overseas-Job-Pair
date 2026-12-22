# NCS 사업관리 직무와 O\*NET 직업 매핑

국가직무능력표준(NCS) 사업관리 분야의 5개 세분류를 미국 O\*NET 직업 1,016개와 비교해, 직무별로 업무가 유사한 직업 3개를 찾습니다. 직무명과 직무 설명을 따로 검색한 뒤 두 정보를 함께 읽는 모델로 후보 순위를 다시 매깁니다.

별도 설치 없이 [직무별 상위 3개 후보](output/top3.csv)에서 양쪽의 영문 직무 설명과 순위를 확인할 수 있습니다. 한국어 원문과 번역은 [NCS 직무 목록](output/ncs_jobs.csv)에 있습니다.

## 검색 결과

| NCS 세분류 | 검색 순위 결합 후 1위 (RRF) | 재정렬 후 1위 (BGE) | O\*NET-SOC 코드 |
| --- | --- | --- | --- |
| 해외법인설립관리 | Management Analysts | Financial Managers | 11-3031.00 |
| 해외취업관리 | Administrative Services Managers | Training and Development Managers | 11-3131.00 |
| 산학협력관리 | Information Technology Project Managers | Industrial Production Managers | 11-3051.00 |
| 공적개발원조사업관리 | Information Technology Project Managers | Training and Development Managers | 11-3131.00 |
| 프로젝트관리 | Information Technology Project Managers | Project Management Specialists | 13-1082.00 |

5개 직무 모두 재정렬 후 1위가 바뀌었습니다. 예를 들어 프로젝트관리에서는 **Project Management Specialists**가 2위에서 1위로, **Information Technology Project Managers**가 1위에서 2위로 이동했습니다.

검색 결과는 업무 범위를 검토하기 위한 후보입니다. 해외취업관리의 1위는 교육훈련 직업이지만, NCS 직무 정의에는 구인처 발굴과 취업 알선, 취업 후 지원까지 포함됩니다. 이런 차이는 [O\*NET 과업 목록](source/onet/raw/task_statements.csv)에서 직업 코드로 찾아 비교할 수 있습니다.

## 검색 방법

1. **직무 준비** · [NCS 기준정보 조회 API](https://www.data.go.kr/data/15128213/openapi.do)의 `NCS004`에서 직무 정의를 가져와 Ollama로 직무명과 설명을 영어로 번역합니다.
2. **후보 검색** · 직무 설명의 단어는 BM25, 문장의 의미는 `intfloat/e5-large-v2`, 직무명은 `TechWolf/JobBERT-v2`로 비교합니다.
3. **순위 결합** · 각 검색 순위에 대해 `1 / (60 + 순위)`를 더하는 RRF 방식으로 [5,080쌍](output/hybrid_scores.csv)의 점수를 계산합니다. BM25 점수가 0 이하인 경우 해당 검색의 기여분은 제외합니다.
4. **재정렬** · 직무별 상위 20개를 대상으로 `BAAI/bge-reranker-v2-m3`가 양쪽의 직무명과 설명을 함께 비교합니다. [재정렬 결과 100쌍](output/reranked_top20.csv)에서 `rank_change`가 양수이면 순위가 오른 것입니다.

[평가 지표](output/metrics.csv)에는 재정렬 전후의 순위 상관관계, 상위 3개 후보의 겹침 정도, 검색 가중치를 바꿨을 때의 순위 안정성을 기록합니다. 정답 매핑이 없어 정확도는 측정하지 않았습니다. BGE 점수는 모델의 원시 출력값이며 확률로 해석할 수 없습니다.

## 실행 방법

저장소 루트에서 [uv](https://docs.astral.sh/uv/)로 Python 3.13 환경을 만듭니다. 기존 가상환경을 사용할 경우 첫 줄은 건너뜁니다.

```sh
uv venv --python 3.13
uv pip install numpy pandas scipy scikit-learn rank-bm25 torch "sentence-transformers>=5.1,<7"
uv pip install langchain-ollama pydantic matplotlib seaborn python-dotenv requests tqdm
```

[.env.example](.env.example)을 같은 폴더에 `.env`로 복사한 뒤 아래 값을 설정합니다. 인증키는 로컬 `.env`에만 입력합니다.

| 환경 변수 | 설정값 |
| --- | --- |
| `API_KEY` | [공공데이터포털](https://www.data.go.kr/data/15128213/openapi.do)에서 발급한 일반 인증키(Decoding) |
| `OLLAMA_LLM_MODEL` | 저장된 결과에 사용한 번역 모델 `qwen3.5:9b-q8_0` |
| `OLLAMA_BASE_URL` | 로컬 Ollama 서버 주소 `http://127.0.0.1:11434` |

[Ollama](https://ollama.com/) 서버를 실행한 상태에서 번역 모델을 준비하고 검색을 실행합니다. 검색과 재정렬 모델은 처음 사용할 때 Hugging Face에서 내려받습니다.

```sh
ollama pull qwen3.5:9b-q8_0
uv run python search.py
```

[search.py](search.py)는 [실행 기록](output/run.json)의 입력 정보와 파일 해시가 일치하는 단계의 결과를 재사용합니다. 번역 모델명이나 파일 줄바꿈 방식이 달라져도 해당 단계가 다시 실행될 수 있습니다.

NCS 조회와 번역부터 다시 실행하려면 `uv run python search.py --refresh`를 사용합니다. 이 명령은 저장소의 원본 분류 파일을 그대로 사용하고 `output/`의 결과를 갱신합니다.

## 데이터 출처

- **한국산업인력공단** · [NCS 직무기술서](https://www.ncs.go.kr/th/th16/selectList.do)와 [NCS 기준정보 조회 API](https://www.data.go.kr/data/15128213/openapi.do)
- **미국 노동부 고용훈련청(USDOL/ETA)** · [O\*NET® 31.1](https://www.onetcenter.org/database.html#all-files) 자료를 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)에 따라 사용했습니다. 직업명과 설명에 NCS 직무, 검색 점수, 순위를 결합했습니다.

파일별 원본 링크는 [데이터 출처 목록](source/SOURCE.md)에 정리했습니다.
