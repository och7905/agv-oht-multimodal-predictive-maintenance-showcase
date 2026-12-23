# 제조현장 이송장치(AGV/OHT) 열화 예지보전 멀티모달 AI 모델

> **안내:** 본 저장소는 **제조현장 이송장치(AGV/OHT) 열화 예지보전 멀티모달 AI 모델**의 아키텍처와 분석 결과를 소개하기 위한 **쇼케이스(Showcase) 저장소**입니다. 실제 전체 코드는 별도의 비공개 저장소에서 관리하고 있습니다.

<img width="460" alt="AGV/OHT 열화 예지보전 AI" src="docs/02_agvoht_heatmap_bevel_animated.gif" />

AI-Hub 제조현장 물류 이송장치(AGV/OHT) 센서 정형 데이터와 열화상 비정형 이미지(`120×160`)를 결합하여 설비의 4단계 열화 상태(`Normal`, `Caution`, `Warning`, `Danger`)를 조기 진단하고, 치명적 미탐(화재·탄화)을 방지하는 예지보전 AI 파이프라인

---

## 1. 프로젝트 개요

### 공모전 전략산업 연계 및 도메인 정의
- **대전 전략산업 ABCDE+QR 연계**: **`R`(지능형 로봇: AGV/OHT)** · **`C/E`(반도체·이차전지 첨단 제조 공정)**
- **설비 예지보전(Predictive Maintenance) 정의**: 출하 전 신규 생산품의 외관 불량을 검사하는 모델이 아니라, 스마트 팩토리에서 24시간 가동 중인 **물류 이송 설비(AGV/OHT) 자체의 열화·과열·탄화를 사전에 차단**하는 예지보전 AI 모델입니다.

### 개발 배경
스마트 팩토리 및 반도체·이차전지 등 첨단 제조현장에서 핵심 물류를 담당하는 AGV(Automated Guided Vehicle, 무인운반차)와 OHT(Overhead Hoist Transport, 천장주행이송장치)는 24시간 연속 가동되는 특성상 제어기·구동부·배선의 열 누적 및 과전류 스파이크로 인한 설비 탄화, 화재, 라인 비계획 정지(Downtime) 위험에 상시 노출되어 있습니다.

### 프로젝트 목표
- **4단계 설비 상태 정밀 진단**: 정상(`0:Normal`), 관심(`1:Caution`), 경고(`2:Warning`), 위험(`3:Danger`) 분류 모델 구축
- **치명적 미탐 제로화(Zero Critical Miss)**: 실제 위험(`Danger`) 설비를 정상(`Normal`)이나 관심(`Caution`)으로 오판하여 대형 화재로 이어지는 사고를 막기 위해 **Danger(3) Recall**을 핵심 안전 지표로 설정
- **정형·비정형 멀티모달 융합**: 내부 온도(`NTC`)·4채널 전류(`CT1~CT4`)·미세먼지(`PM`) 등 정형 센서 데이터와 `120×160` 열화상 바이너리 이미지(`.bin`)의 공간적 핫스팟(Hotspot) 정보를 결합한 **CNN + MLP 융합 모델** 구현 및 검증

---

## 2. 데이터셋 및 파이프라인 아키텍처

### 데이터셋 구성 (AI-Hub 원천 데이터 기반)
- **전체 규모**: 총 **111,870건** (`Other.zip` 제외, `Training` 606개 zip / `Validation` 76개 zip 파싱)
  - **Train Set (`train_sensor.csv`)**: **99,476건 × 22개 컬럼** (OHT 59,049건 / AGV 40,427건, 제조사 A·B·C)
  - **Validation Set (`valid_sensor.csv`)**: **12,394건 × 22개 컬럼** (OHT 7,342건 / AGV 5,052건)
- **멀티모달 데이터 구성**:
  - **정형 데이터**: 메타 정보(`device_type`, `device_manufacturer`, `cumulative_operating_day`, `equipment_history`), 센서 데이터(`PM10`, `PM2.5`, `PM1.0`, `NTC`, `CT1~CT4`), 열화상 요약 피처(`ir_temp_max`, `ir_x_max`, `ir_y_max`), 외부 환경(`ex_temperature`, `ex_humidity`, `ex_illuminance`), 타겟 라벨(`state`: 0~3)
  - **열화상 이미지**: 원천 데이터 ZIP 내부의 `.bin`(표준 `.npy` 바이너리 포맷)에서 복원한 **`120 × 160` 2차원 온도 행렬(°C)**

### 전체 파이프라인 아키텍처

```mermaid
flowchart LR
    A["AI-Hub 원천/라벨링 ZIP<br/>(Training 606 / Valid 76)"] --> B["notebooks/01_data_parsing.ipynb<br/>JSON 파싱 → 111,870건 CSV"]
    B --> C["notebooks/02_eda_and_modeling.ipynb<br/>EDA · 도메인 파생변수 5종 · 24피처"]
    C --> D["정형 ML/DL 5종 비교<br/>(DT, RF, XGBoost, HistGB, DNN) + XAI"]
    B --> E["notebooks/03_multimodal_fusion.ipynb<br/>120x160 .bin 열화상 복원"]
    C --> E
    E --> F["CNN(열화상) + MLP(정형)<br/>Late Fusion 멀티모달 모델"]
    D --> G["2-Stage 하이브리드 현장 평가·관제<br/>(1단계 수치 단독 → 2단계 열화상+수치)"]
    F --> G
```

1. **데이터 파싱 ([`notebooks/01_data_parsing.ipynb`](./notebooks/01_data_parsing.ipynb))**: `Training` 및 `Validation` 하위 JSON 파일 일괄 추출 후 `train_sensor.csv`(99,476건), `valid_sensor.csv`(12,394건) 저장
2. **EDA 및 정형 모델링 ([`notebooks/02_eda_and_modeling.ipynb`](./notebooks/02_eda_and_modeling.ipynb))**: 결측치 검증, 클래스 분포·센서 박스플롯·상관계수 분석, 도메인 파생변수 5종 및 원-핫 인코딩을 적용한 **24개 피처** 생성, ML 4종 + DNN 벤치마킹 및 XGBoost 오차행렬·XAI 변수 중요도 분석
3. **열화상 복원 및 멀티모달 융합 ([`notebooks/03_multimodal_fusion.ipynb`](./notebooks/03_multimodal_fusion.ipynb))**: 라벨링(`TL`/`VL`)→원천(`TS`/`VS`) 경로 매핑 및 `.bin`(`.npy` 포맷) `120×160` 온도 배열 복원 검증 후, 균형 학습 8,000건(클래스별 2,000건)·검증 2,000건 대상 **CNN + MLP Late Fusion** 학습 및 평가
4. **직관적 6단계 요약 및 2-Stage 적용**: ① 파싱·`.bin` 복원 → ② EDA·과전류(`274.60A`) 보존 → ③ 파생변수·원-핫·`Train-only` 스케일링 → ④ 정형 5종·XAI 검증(`XGBoost`) → ⑤ `CNN+MLP` 멀티모달 융합 → ⑥ **2-Stage 현장 평가**(1단계 `XGBoost` 수치 24피처 단독 상시 스캔 + 2단계 `CNN+MLP` 열화상 `120×160`+수치 24피처 동시 정밀 검증). *(상세 단계는 하단 `💡 한눈에 이해하는 프로젝트 6단계 핵심 흐름` 참고)*

---

## 3. 핵심 EDA 인사이트

1. 결측치 0% 데이터 무결성
   - `train_sensor.csv`(99,476건) 및 `valid_sensor.csv`(12,394건) 전 컬럼에서 결측치가 0건(결측률 0.0%)으로 확인되어 안정적인 학습 기반을 확보했습니다.
2. 약 7.7% 위험(Danger) 클래스 불균형 구조
   - 전체 111,870건 중 `0:Normal` 54,928건(49.10%), `1:Caution` 24,081건(21.53%), `2:Warning` 24,191건(21.62%), `3:Danger` 8,670건(7.75%)로 위험 클래스가 소수(Train 7.72% / Valid 7.99%)를 차지합니다. 단순 정확도(Accuracy) 중심 평가를 지양하고 Danger(3) Recall과 Macro F1-Score를 핵심 지표로 삼아야 하는 근거입니다.
3. 과전류 스파이크 이상치 유지 근거
   - `CT1`~`CT4` 전류 센서 분석 결과, `State 0(Normal)`에서는 `CT1` 최대 `4.85A` 수준으로 안정적이나 `State 3(Danger)`에서는 평균 `29.72A`, 최대 `201.34A`(`CT2` 최대 `274.60A`)에 달하는 급격한 과전류 스파이크가 집중 관측되었습니다. 이는 센서 오류가 아닌 모터 과부하·단락·열화 전조 증상이므로 이상치 제거/절사 없이 모델 학습에 그대로 보존했습니다.
4. 열화상 온도 상승 및 국부 핫스팟(Hotspot) 특성
   - `ir_temp_max`는 `state`와 0.82의 가장 높은 양의 상관관계를 보이며, 상태 악화에 따라 중앙값이 `47.12°C`(Normal) → `61.04°C`(Caution) → `79.51°C`(Warning) → `93.16°C`(Danger, 최대 `172.06°C`)로 급격히 상승합니다. `120×160` 열화상 복원 결과에서도 위험 상태 기판·구동부의 국부 발열 지점이 뚜렷하게 구분됩니다.

---

## 4. 모델별 성능 비교표

> 모든 수치는 각 노트북 셀의 실제 실행 출력(Output)에서 추출한 검증 성능입니다.  
> - 정형 ML/DL 5종: Validation 전체 **12,394건** (`0: 5,643`, `1: 2,892`, `2: 2,869`, `3: 990`) 평가  
> - 멀티모달 융합(CNN + MLP): 클래스 균형 Train 8,000건 학습 후 Validation 샘플 **2,000건** (`0: 898`, `1: 485`, `2: 455`, `3: 162`) 평가

| 모델명 | 입력 모달리티 | 평가 데이터 수 | Accuracy | Macro F1-Score | Danger(3) Recall | 비고 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **1. DecisionTree (Baseline)** | 정형 (24 피처) | 12,394건 | 0.9307 | 0.9199 | 0.9586 | 기준 모델 (`max_depth=10`) |
| **2. RandomForest** | 정형 (24 피처) | 12,394건 | 0.9458 | 0.9377 | 0.9727 | 배깅 앙상블 (`n_estimators=100`) |
| **3. XGBoost** | 정형 (24 피처) | 12,394건 | **0.9491** | **0.9392** | 0.9657 | **정형 최고 Acc(94.91%)/F1(공식 벤치마크 대비 +20.25%p), 치명적 미탐 0건** |
| **4. HistGradientBoosting (Balanced)** | 정형 (24 피처) | 12,394건 | 0.9478 | 0.9368 | 0.9737 | `class_weight='balanced'` 적용 |
| **5. Deep Learning (DNN)** | 정형 (24 피처) | 12,394건 | 0.8749 | 0.8607 | **0.9939** | Danger Recall 최상, 정밀도 저하 |
| **6. Multimodal Fusion (CNN + MLP)** | **열화상(120×160) + 정형(24)** | 2,000건 | 0.8890 | 0.8825 | **0.9877** | **8천건 균형 학습만으로 고재현율 달성** |

---

## 5. 시각화 결과 갤러리

### 5-1. 타겟 클래스 불균형 분포
![클래스 불균형 분포](./figures/01_class_distribution.png)
- **핵심 해석**: Train(99,476건)과 Validation(12,394건) 모두 `0:Normal`이 약 절반(49.54% / 45.53%)을 차지하는 반면, 실제 사고와 직결되는 `3:Danger`는 **약 7.7%**(Train 7.72%, Valid 7.99%)에 불과한 전형적인 불균형 데이터 구조를 보입니다.

### 5-2. 상태(State)별 핵심 센서 분포 비교
![상태별 핵심 센서 박스플롯](./figures/02_sensor_boxplot.png)
- **핵심 해석**: `ir_temp_max`(열화상 최고온도)와 `NTC`(내부온도)는 상태 등급이 `0 → 3`으로 악화됨에 따라 분포 자체가 명확히 우상향합니다. `CT1`(전류)은 정상 구간에서 5A 미만으로 밀집해 있으나 `Warning(2)`·`Danger(3)` 구간에서 최대 `201.34A`에 달하는 고전류 스파이크가 집중 발생하여, 전류 이상치를 제거하지 않고 유지해야 하는 타당성을 입증합니다.

### 5-3. 센서·열화상·환경 변수 상관관계 히트맵
![상관계수 히트맵](./figures/03_correlation_heatmap.png)
- **핵심 해석**: 타겟 `state`와 가장 높은 선형 상관을 보이는 변수는 `ir_temp_max`(**0.82**)와 `NTC`(**0.79**)이며, 전류 채널(`CT2`: 0.38, `CT1`: 0.35)이 뒤를 잇습니다. 반면 외부 온도(`ex_temperature`: -0.05) 등은 단독 상관이 낮아, 외기 온도를 보정한 순수 발열량 파생변수(`temp_diff_ext`) 설계의 근거가 되었습니다. 또한 미세먼지(`PM10`, `PM2.5`, `PM1.0`) 간에는 `0.99`의 강한 다중공선성이 존재합니다.

### 5-4. XGBoost 오차행렬 및 XAI 변수 중요도 (Top 10)
![XGBoost 오차행렬 및 변수 중요도](./figures/04_model_xai_results.png)
- **핵심 해석 (좌측 Confusion Matrix)**: Valid 12,394건 중 실제 `3:Danger` **990건**에 대해 **956건**을 정확히 `Danger`로 예측하고, 나머지 **34건**도 바로 인접 단계인 `2:Warning`으로만 분류하여 **치명적 미탐(Danger → Normal/Caution) 0건**을 달성했습니다. 실제 `2:Warning` 역시 `0:Normal` 오분류가 **0건**입니다.
- **핵심 해석 (우측 Feature Importance)**: 도메인 파생변수인 `temp_diff_ext`(외기 대비 발열 온도차)가 1위, `CT_max`(4채널 최대 전류)가 2위, `CT_sum`(전류 합계)이 5위를 차지하며 **Top 5 변수 중 3개가 피처 엔지니어링의 산물**임을 입증했습니다.

### 5-5. 정상 vs 위험 설비 `120×160` 열화상 복원 비교
![열화상 정상 대비 위험 비교](./figures/05_thermal_image_comparison.png)
- **핵심 해석**: `.bin` 파일을 표준 `.npy` 로더(`np.load`)로 정확히 복원한 결과, 정상(`State 0`) 설비는 `38.19°C ~ 44.66°C`로 균일한 반면 위험(`State 3`) 설비는 `39.53°C ~ 95.75°C`로 기판·구동부 영역에 뚜렷한 국부 핫스팟이 형성됨을 확인했습니다. 복원된 최고 온도는 JSON 메타데이터의 `ir_temp_max`(`44.66°C`, `95.75°C`)와 100% 일치합니다.

---

## 6. 실행 환경 및 폴더 구조 안내

### 실행 환경
- **OS / Python**: Windows / Python `3.10.22` (`conda` 환경: `aice`)
- **주요 라이브러리**: `numpy==1.23.5`, `pandas==1.5.3`, `scikit-learn==1.3.2`, `xgboost==0.90`, `lightgbm==4.7.0`, `tensorflow==2.13.1`, `matplotlib==3.7.1`, `seaborn==0.12.1`

### 프로젝트 폴더 구조
```text
├── README.md                                        # 프로젝트 개요, 성능 비교, 시각화 및 빠른 추론 가이드
├── PROJECT_REPORT.md                                # 공모전 제출 및 발표용 상세 기술 보고서
├── .gitignore                                       # 대용량 원본 데이터·캐시 제외 (제출 모델 2종 예외 허용)
├── .gitattributes                                   # 텍스트 파일 LF 개행 정규화 설정
│
├── notebooks/                                       # 데이터 파싱 · EDA/정형 모델링 · 멀티모달 융합 노트북
│   ├── 01_data_parsing.ipynb                        # AI-Hub 라벨링 JSON 일괄 파싱 및 CSV 생성
│   ├── 02_eda_and_modeling.ipynb                    # EDA, 도메인 파생변수(24피처), ML/DL 비교 및 XAI
│   └── 03_multimodal_fusion.ipynb                   # .bin 열화상 복원 트러블슈팅 및 CNN+MLP 융합 모델
│
├── models/                                          # 학습 완료 공모전 제출 모델 가중치 (2종)
│   ├── xgboost_agv_oht_model.json                   # [제출 모델 1] 정형 24피처 1위 XGBoost 가중치 (Acc 94.91%, 치명적 미탐 0건)
│   └── multimodal_cnn_mlp_model.h5                  # [제출 모델 2] 120×160 열화상 CNN + 24피처 MLP 융합 가중치 (Danger Recall 98.77%)
│
├── figures/                                         # EDA · XAI · 열화상 복원 검증 시각화 (5종)
│   ├── 01_class_distribution.png                    # Train/Valid 클래스 분포 시각화
│   ├── 02_sensor_boxplot.png                        # 상태별 ir_temp_max, NTC, CT1 박스플롯
│   ├── 03_correlation_heatmap.png                   # 13개 수치형 변수 Pearson 상관계수 히트맵
│   ├── 04_model_xai_results.png                     # XGBoost 오차행렬 및 Top 10 변수 중요도
│   └── 05_thermal_image_comparison.png              # 정상(44.66°C) vs 위험(95.75°C) 열화상 비교
│
├── docs/                                            # 공모전 최종 제출 보고서 및 발표자료
│   ├── 대전 전략사업 AI 공모전 제출.pdf             # 공모전 공식 양식 4페이지 이내 최종 결과보고서 (PDF)
│   ├── 결과보고서_최종제출용_오창현.docx            # 공모전 최종 결과보고서 원본 (DOCX)
│   └── AGV_OHT_예지보전_공모전_발표자료_final.pptx  # 공모전 최종 발표 슬라이드 (11장, 16:9, ABCDE+QR 연계)
│
├── [원본 데이터셋 - .gitignore 제외]
│   ├── Training/                                    # 01.원천데이터(TS_*.zip 303개), 02.라벨링데이터(TL_*.zip 303개)
│   ├── Validation/                                  # 01.원천데이터(VS_*.zip 38개), 02.라벨링데이터(VL_*.zip 38개)
│   ├── Other/                                       # Other.zip (학습/검증 미사용)
│   ├── train_sensor.csv                             # 파싱된 학습용 정형 데이터 (99,476건)
│   └── valid_sensor.csv                             # 파싱된 검증용 정형 데이터 (12,394건)
```

### 최종 제출 산출물 및 모델 가중치 안내
- **학습 완료 AI 모델 가중치 (2종)**
  - [`models/xgboost_agv_oht_model.json`](./models/xgboost_agv_oht_model.json) (`3,778,020 bytes`): 정형 24피처 기반 1위 XGBoost 모델 가중치 (Valid 12,394건 Acc `94.91%`, Macro F1 `0.9392(+20.25%p)`, 치명적 미탐 `0건`)
  - [`models/multimodal_cnn_mlp_model.h5`](./models/multimodal_cnn_mlp_model.h5) (`499,928 bytes`): `120×160` 열화상 CNN + 24피처 MLP Late Fusion 모델 가중치 (노트북 기준 `Danger Recall 98.77%` / 재학습 검증 `98.15%`)
- **공모전 최종 제출 문서 및 발표자료**
  - [`docs/대전 전략사업 AI 공모전 제출.pdf`](./docs/대전%20전략사업%20AI%20공모전%20제출.pdf) (편집 원본: [`docs/결과보고서_최종제출용_오창현.docx`](./docs/결과보고서_최종제출용_오창현.docx)): 공모전 공식 양식 4페이지 이내 최종 결과보고서
  - [`docs/AGV_OHT_예지보전_공모전_발표자료_final.pptx`](./docs/AGV_OHT_예지보전_공모전_발표자료_final.pptx): 대전 전략산업 ABCDE+QR 연계 최종 발표자료 (11장, 16:9)

### 빠른 시작: 저장된 모델 즉시 추론 (Quick Start / Inference)
별도의 재학습 없이 `models/`에 저장된 가중치(`xgboost_agv_oht_model.json`, `multimodal_cnn_mlp_model.h5`)를 즉시 로드하여 추론 테스트를 수행할 수 있습니다. *(저장소 루트 경로에서 실행)*

```python
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import load_model

# 1. 정형 24피처 생성 및 Train-only 스케일링 준비 (notebooks/02_eda_and_modeling.ipynb 기준)
def make_24_features(df, fit_cols=None):
    data = df.drop(columns=["device_id", "img_name", "zip_path"], errors="ignore").copy()
    data["temp_diff_ext"] = data["ir_temp_max"] - data["ex_temperature"]
    data["temp_diff_ntc"] = data["ir_temp_max"] - data["NTC"]
    data["CT_sum"] = data["CT1"] + data["CT2"] + data["CT3"] + data["CT4"]
    data["CT_max"] = data[["CT1", "CT2", "CT3", "CT4"]].max(axis=1)
    data["PM_ratio"] = data["PM2.5"] / (data["PM10"] + 1e-5)
    cat_cols = data.select_dtypes(include=["object"]).columns.tolist()
    data = pd.get_dummies(data, columns=cat_cols, drop_first=True)
    X = data.drop("state", axis=1)
    return X if fit_cols is None else X.reindex(columns=fit_cols, fill_value=0)

train_df = pd.read_csv("train_sensor.csv")
valid_df = pd.read_csv("valid_sensor.csv")
X_tr = make_24_features(train_df)
X_va = make_24_features(valid_df, fit_cols=X_tr.columns)

scaler = StandardScaler().fit(X_tr)
X_va_sc = scaler.transform(X_va)

# 2. [Stage 1] XGBoost 가중치 로드 및 즉시 추론
booster = xgb.Booster()
booster.load_model("models/xgboost_agv_oht_model.json")
xgb_preds = booster.predict(xgb.DMatrix(X_va_sc[:5])).argmax(axis=1)
print("Stage 1 XGBoost 예측 상태(0~3):", xgb_preds)

# 3. [Stage 2] CNN + MLP 멀티모달 가중치 로드 및 추론 (열화상 120×160 + 정형 24피처)
mm_model = load_model("models/multimodal_cnn_mlp_model.h5")
sample_thermal = np.zeros((5, 120, 160, 1), dtype=np.float32)  # 실제 추론 시 np.clip(arr, 0, 150)/150.0 입력
mm_probs = mm_model.predict([sample_thermal, X_va_sc[:5]], verbose=0)
print("Stage 2 CNN+MLP 예측 상태(0~3):", mm_probs.argmax(axis=1))
```

> **데이터셋 제외 및 노트북 실행 경로 안내**: `Training/`, `Validation/`, `Other/` 폴더의 원천·라벨링 ZIP 파일 및 파싱된 대용량 CSV(`train_sensor.csv`, `valid_sensor.csv`)는 AI-Hub 데이터 이용 정책 및 용량 제한으로 인해 버전 관리 저장소에는 포함하지 않습니다. 재현 시 AI-Hub에서 데이터셋을 내려받아 저장소 루트에 배치한 뒤, **저장소 루트를 작업 디렉터리(CWD)로 설정**하여 `notebooks/01_data_parsing.ipynb`부터 순차 실행하시기 바랍니다.


---

## 💡 한눈에 이해하는 프로젝트 6단계 핵심 흐름

1. **1단계 (데이터 파싱 및 열화상 바이너리 복원)**  
   압축 JSON(**111,870건**)은 정형 표(CSV)로 추출하고, 깨져 있던 열화상 `.bin` 파일은 `NumPy`(`np.load`)로 $120 \times 160$ 온도 행렬로 복원했습니다. *(신규 생산품 불량 검사가 아닌, 24시간 가동 중인 AGV/OHT 설비 자체의 과열·열화를 사전 진단하는 설비 예지보전 프로젝트입니다.)*
2. **2단계 (EDA 및 과전류 이상치 보존 결정)**  
   전 구간 결측치 0%를 확인하고, 최대 **274.60A**에 달하는 과전류 스파이크는 제거할 노이즈가 아니라 단락·과부하 등 고장 전조 신호이므로 그대로 보존하기로 결정했습니다.
3. **3단계 (피처 엔지니어링 · 인코딩 · 스케일링)**  
   외기 온도를 보정한 순수 발열량(`temp_diff_ext`) 등 **도메인 파생변수 5종**을 생성하고, 범주형 변수는 원-핫 인코딩을 적용했으며, 스케일링(`StandardScaler`)은 `Train` 데이터에만 `fit_transform()`을 적용해 데이터 누수(Data Leakage)를 차단했습니다.
4. **4단계 (정형 모델 5종 학습 및 미탐·XAI 검증)**  
   수치 표 데이터(24피처)만으로 5개 모델(`DecisionTree`, `RandomForest`, `XGBoost`, `HistGradientBoosting`, `DNN`)을 비교 학습하여 1위 모델인 XGBoost(정확도 94.91%, 치명적 미탐 0건)를 선발하고, XAI 변수 중요도 분석으로 파생변수의 효과를 입증했습니다.
5. **5단계 (멀티모달 융합 `CNN + MLP` 모델 학습)**  
   4단계의 모델들을 합치는 것이 아니라, 열화상 이미지를 보는 신경망(`CNN`)과 정형 센서 수치를 보는 신경망(`MLP`)을 하나로 결합(`Late Fusion`)해 위험 탐지율(**Danger Recall 98.77%**)을 극대화한 제2의 핵심 모델을 구축했습니다.
6. **6단계 (최종 성능 평가 및 2-Stage 현장 평가 구조)**  
   검증 데이터(`Validation`)로 성능을 평가하고, 실제 현장에서는 **1단계 `XGBoost`(수치 데이터 초경량 상시 감시)**와 **2단계 `CNN + MLP`(열화상 이미지 + 수치 데이터 동시 정밀 검증)** 2개 핵심 모델이 협력하여 평가·관제하는 구조를 제시했습니다.

---

## 🎤 발표 및 심사위원 질의응답(Q&A) 핵심 정리

- **Q1. 훈련(Train)과 검증(Valid) 데이터는 어떻게 구분했나요?**  
  → 문제(`X`: 24개 센서 피처 + $120 \times 160$ 열화상)와 정답(`y`: 0~3 상태 등급)을 매핑하고, AI-Hub 원천 분리 기준(`Train` 99,476건 / `Valid` 12,394건)을 엄격히 유지하며 `Train` 기준 스케일링(`fit_transform` on Train, `transform` on Valid)으로 데이터 누수를 차단했습니다.

- **Q2. 새로 생산된 부품의 불량을 찾는 모델인가요?**  
  → 아닙니다. 출하 전 생산품 외관 검사가 아니라, 스마트 팩토리에서 24시간 가동되는 물류 이송 로봇(AGV/OHT) 설비 자체의 과열·탄화를 사전에 예방하는 **설비 예지보전(Predictive Maintenance)** 모델입니다.

- **Q3. 4단계의 5종 모델을 하나로 합친 것이 5단계인가요?**  
  → 아닙니다. 4단계는 수치 표 데이터만으로 5개 알고리즘 중 최고 모델(`XGBoost`)을 선발한 과정이고, 5단계는 열화상 이미지(`CNN`)와 센서 수치(`MLP`)라는 서로 다른 두 모달리티를 하나로 결합(`Late Fusion`)해 새로운 융합 모델(`CNN + MLP`)을 학습시킨 과정입니다.

- **Q4. 최종 평가와 현장 적용 시 두 모델은 어떻게 함께 쓰이나요?**  
  → 1단계 `XGBoost`가 수치 데이터만으로 전 설비를 초단위 상시 감시(**Accuracy 94.91%, 치명적 미탐 0건**)하고, 이상 징후 포착 시 2단계 `CNN + MLP`가 열화상 이미지와 수치 데이터를 동시에 결합해 고위험 설비를 정밀 확정(**Danger Recall 98.77%**)하는 **2-Stage 하이브리드 구조**로 평가·운영됩니다.
