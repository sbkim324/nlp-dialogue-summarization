# Pyramid | Dialogue Summarization Competition

부트캠프 NLP 경진대회를 위한 한국어 대화 요약 프로젝트입니다.

주어진 한국어 대화문을 입력으로 받아 핵심 내용을 담은 요약문을 생성하는 Dialogue Summarization 태스크를 수행했습니다.  
본 프로젝트에서는 baseline 재현부터 전처리, 모델 학습, 추론, LLM fine-tuning, ensemble까지 다양한 실험을 진행했습니다.

---

## 1. 프로젝트 개요

### 대회 설명

본 대회는 한국어 대화문을 입력으로 받아 자연스러운 요약문을 생성하는 NLP 경진대회입니다.

모델은 대화문 내 핵심 발화, 화자 간 관계, 요청/응답/설명 흐름을 파악하여 정답 요약문과 유사한 형태의 요약을 생성해야 합니다.

### 목표

- 한국어 대화 요약 모델 학습
- ROUGE 기반 평가 점수 개선
- 다양한 모델 및 generation 전략 실험
- 최종 제출용 `submission.csv` 생성
- 실험별 코드와 결과물의 재현성 확보

### 주요 사용 모델

- KoBART
- Solar API
- pko-t5-base
- Qwen3-14B
- Ensemble

---

## 2. 폴더 구조

```text
.
├── .github/                         # GitHub 협업 관련 설정 폴더
│   ├── ISSUE_TEMPLATE/              # GitHub Issue 작성 템플릿 폴더
│   └── pull_request_template.md     # Pull Request 작성 템플릿
│
├── data/                            # 대회 데이터 저장 폴더
│   └── .gitkeep                     # 빈 폴더 유지를 위한 파일
│
├── baseline_code/                   # KoBART baseline 기반 초기 실험 코드
│   ├── config.yaml                  # baseline 실험 설정 파일
│   ├── main.py                      # baseline 학습 및 추론 실행 코드
│   ├── solar_eval.py                # Solar 결과 평가용 코드
│   └── utils.py                     # 공통 유틸 함수
│
├── solar/                           # Solar API 기반 요약 실험 폴더
│
├── 3_17/                            # KoBART 기반 주요 성능 개선 실험 폴더
│
├── 5_20/                            # pko-t5-base 기반 주요 실험 폴더
│
├── 4_07/                            # Qwen3 기반 LLM fine-tuning 실험 폴더
│
├── ensemble#5/                      # 최종 ensemble 제출 실험 폴더
│
├── .gitignore                       # Git 추적 제외 파일 설정
└── README.md                        # 프로젝트 설명 문서
```

> `data/` 폴더에는 대회 규정 및 용량 문제로 실제 csv 파일을 업로드하지 않고, 실행 시 로컬에서 직접 추가해야 합니다.

---

## 3. 핵심 구현 내용

### Baseline 재현

대회에서 제공된 KoBART baseline을 재현하고, 실험이 가능하도록 코드 구조를 정리했습니다.

### 전처리

대화 요약 태스크에 맞게 입력 대화문과 요약문을 정리했습니다.

- 불필요한 공백 정리
- speaker turn 구조 확인
- `#Person1#`, `#Person2#` 등 placeholder token 보존
- 요약문 앞뒤 공백 정리

### 모델 실험

KoBART 기반 실험을 시작으로 pko-t5-base, Solar API, Qwen3 기반 LLM fine-tuning까지 실험했습니다.

### Generation Tuning

요약문 생성 품질을 높이기 위해 generation parameter를 조정했습니다.

- `num_beams`
- `no_repeat_ngram_size`
- `repetition_penalty`
- `length_penalty`
- `max_new_tokens`

### Ensemble

성능이 좋은 여러 제출 결과를 조합하여 최종 제출 파일을 생성했습니다.

---

## 4. 주요 파일 역할

실험 폴더 내부의 주요 파일 역할은 다음과 같습니다.

| 파일명 | 역할 |
|---|---|
| `config.yaml` | 모델명, 경로, 학습 파라미터, generation 설정 관리 |
| `main.py` | 학습 실행 진입점 |
| `inference.py` | test 데이터 추론 및 제출 파일 생성 |
| `dataset.py` | train/dev/test 데이터셋 처리 |
| `prompt.py` | LLM 실험용 prompt 구성 |
| `metrics.py` | ROUGE 기반 평가 함수 |
| `utils.py` | seed 고정, 경로 생성, 저장 등 공통 함수 |
| `experiment_note.md` | 실험 목적, 변경 사항, 결과 기록 |
| `prediction/` | 예측 결과 및 제출 파일 저장 폴더 |

---

## 5. 데이터 구조

실행 전 `data/` 폴더에 아래 파일을 추가해야 합니다.

```text
data/
├── train.csv
├── dev.csv
├── test.csv
└── sample_submission.csv
```

| 파일 | 설명 |
|---|---|
| `train.csv` | 모델 학습용 데이터 |
| `dev.csv` | 검증용 데이터 |
| `test.csv` | 최종 추론 대상 데이터 |
| `sample_submission.csv` | 제출 양식 파일 |

주요 컬럼은 다음과 같습니다.

| 컬럼 | 설명 |
|---|---|
| `fname` | 데이터 ID |
| `dialogue` | 입력 대화문 |
| `summary` | 정답 요약문 |
| `topic` | 대화 주제 정보 |

---

## 6. 설치 방법

가상환경을 생성한 뒤 필요한 패키지를 설치합니다.

```bash
conda create -n dialogue-summary python=3.10 -y
conda activate dialogue-summary
```

기본 실험은 각 실험 폴더의 환경에 맞게 패키지를 설치합니다.

```bash
pip install -r requirements.txt
```

---

## 7. 학습 및 추론 방법

각 실험 폴더의 `config.yaml`에서 데이터 경로와 설정을 확인한 뒤 `main.py`를 실행합니다.

예시:

```bash
cd 3_17
python main.py
```

실험 폴더에 따라 `main.py` 내부에서 학습, 검증, 추론, 제출 파일 생성이 함께 수행될 수 있습니다.

---

## 8. 산출물

실행 후 생성되는 주요 산출물은 다음과 같습니다.

```text
prediction/
├── output.csv
├── submission.csv
└── dev_predictions.csv
```

| 파일 | 설명 |
|---|---|
| `output.csv` | 모델 예측 결과 |
| `submission.csv` | 대회 제출 형식에 맞춘 최종 파일 |
| `dev_predictions.csv` | dev 데이터 예측 및 분석용 파일 |
| `metrics.json` | ROUGE 평가 결과 |

---

## 9. 최종 결과

최종 제출은 ensemble 기반 결과를 사용했습니다.

```text
Best Submission: ensemble#5
Mid LB Score: 53.9150
Final LB Score: 52.5596
```

---

## 10. 향후 개선 방향

- 다양한 LLM 모델 비교
- prompt template 고도화
- topic 정보 활용 방식 개선
- 긴 대화에 대한 입력 길이 처리 전략 개선
- local validation과 leaderboard 간 상관관계 개선
- ensemble 후보 다양화
- 추론 속도 및 메모리 사용량 최적화

---

## 11. 한 줄 요약

KoBART baseline을 시작으로 pko-t5-base, Qwen3 기반 LLM fine-tuning, ensemble까지 확장하여 한국어 대화 요약 성능을 개선한 NLP 경진대회 프로젝트입니다.

[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/Hw7Ngf2h)
