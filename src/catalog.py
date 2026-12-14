"""화면에 올릴 모델 목록.

키 하나로 이름, 설명, 하이퍼파라미터, 느린 모델 여부를 찾는다.
xgboost와 lightgbm은 설치되어 있을 때만 목록에 넣는다.
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass


@dataclass(frozen=True)
class Param:
    key: str
    label: str
    kind: str
    default: object
    min: float | None = None
    max: float | None = None
    step: float | None = None
    options: tuple = ()
    help: str = ""


@dataclass(frozen=True)
class ModelSpec:
    key: str
    name: str
    family: str
    summary: str
    params: tuple[Param, ...] = ()
    slow: bool = False
    max_fit: int | None = None
    default_on: bool = False
    optional_module: str | None = None
    scale: bool = False
    balance: str = ""


def P(key, label, kind, default, **kwargs) -> Param:
    return Param(
        key,
        label,
        kind,
        default,
        kwargs.get("min"),
        kwargs.get("max"),
        kwargs.get("step"),
        tuple(kwargs.get("options") or ()),
        kwargs.get("help", ""),
    )


_IF = (
    P("n_estimators", "트리 수", "int", 100, min=20, max=300, step=10),
    P("max_samples", "트리당 표본", "int", 256, min=32, max=2048, step=32, help="sklearn 기본은 256입니다."),
    P("contamination", "내부 이상 비율", "float", 0.02, min=0.01, max=0.2, step=0.01),
)
_PCA = (P("n_components", "성분 수", "int", 4, min=1, max=30, step=1, help="피처 수보다 작아야 재구성 오차가 남습니다."),)
_KM = (P("n_clusters", "군집 수", "int", 3, min=2, max=12, step=1, help="부하/무부하처럼 운전 모드 수에 맞추면 좋습니다."),)
_DB = (
    P("eps", "eps", "float", 1.2, min=0.2, max=5, step=0.1, help="표준화한 공간의 거리입니다. 전부 이상이면 키우세요."),
    P("min_samples", "최소 이웃", "int", 8, min=3, max=50, step=1),
)
_GMM = (
    P("n_components", "성분 수", "int", 2, min=1, max=8, step=1),
    P("covariance", "공분산", "select", "diag", options=("diag", "full")),
)
_LOF = (
    P("n_neighbors", "이웃 수", "int", 20, min=5, max=50, step=1),
    P("contamination", "내부 이상 비율", "float", 0.02, min=0.01, max=0.2, step=0.01),
)
_OCSVM = (
    P("nu", "nu", "float", 0.05, min=0.01, max=0.5, step=0.01, help="경계 밖 비율의 상한입니다."),
    P("kernel", "커널", "select", "linear", options=("linear", "rbf"), help="rbf는 행이 많으면 매우 느립니다."),
)
_ELL = (P("contamination", "내부 이상 비율", "float", 0.02, min=0.01, max=0.2, step=0.01),)
_ROLL = (
    P("window", "창 길이", "int", 60, min=5, max=500, step=5, help="1분 데이터면 60은 1시간입니다. 과거만 봅니다."),
    P("robust", "중앙값/MAD", "bool", False),
    P("reduce", "집계", "select", "최대", options=("최대", "평균")),
)
_ROB = (P("reduce", "집계", "select", "최대", options=("최대", "평균")),)
_AE = (
    P("hidden", "은닉 크기", "int", 32, min=8, max=128, step=8),
    P("bottleneck", "병목 크기", "int", 4, min=1, max=32, step=1),
    P("max_iter", "최대 반복", "int", 40, min=10, max=200, step=10),
)

ANOMALY_MODELS: tuple[ModelSpec, ...] = (
    ModelSpec("isolation_forest", "고립 숲", "anomaly", "이상 점은 적은 분할로 고립된다는 원리입니다.", _IF, default_on=True),
    ModelSpec("pca_recon", "PCA 재구성 오차", "anomaly", "주성분으로 복원되지 않은 잔차가 큰 행을 이상으로 봅니다.", _PCA, default_on=True),
    ModelSpec("kmeans_dist", "KMeans 거리", "anomaly", "가까운 운전 모드 중심에서 먼 행을 이상으로 봅니다.", _KM, default_on=True),
    ModelSpec("dbscan", "DBSCAN", "anomaly", "밀집 지역 밖의 점을 잡습니다. 군집 수를 미리 정하지 않습니다.", _DB, slow=True, max_fit=12000),
    ModelSpec("gmm", "가우시안 혼합", "anomaly", "가능도가 낮은 행을 이상으로 봅니다.", _GMM, max_fit=80000),
    ModelSpec("lof", "LOF", "anomaly", "이웃보다 국소 밀도가 낮은 점을 이상으로 봅니다. 학습에 쓴 행의 점수는 다소 낙관적일 수 있습니다.", _LOF, slow=True, max_fit=8000),
    ModelSpec("ocsvm", "One-Class SVM", "anomaly", "정상 영역을 감싸는 경계 밖을 이상으로 봅니다.", _OCSVM, slow=True, max_fit=4000),
    ModelSpec("elliptic", "Elliptic Envelope", "anomaly", "다변량 정규분포에서 멀리 떨어진 점을 찾습니다.", _ELL, max_fit=50000),
    ModelSpec("rolling_z", "롤링 Z-score", "anomaly", "최근 창의 평균 대비 급변입니다. 미래 값은 쓰지 않습니다.", _ROLL, default_on=True),
    ModelSpec("robust_z", "로버스트 Z-score", "anomaly", "학습 구간의 중앙값과 MAD 대비 이탈입니다.", _ROB, default_on=True),
    ModelSpec("mlp_ae", "MLP 오토인코더", "anomaly", "병목 은닉층이 입력을 복원하지 못한 오차입니다.", _AE, slow=True, max_fit=15000),
)

_TREES_C = (
    P("n_estimators", "트리 수", "int", 100, min=20, max=400, step=10),
    P("max_depth", "최대 깊이", "int", 12, min=2, max=30, step=1),
)
_GB_C = (
    P("n_estimators", "트리 수", "int", 80, min=20, max=300, step=10),
    P("learning_rate", "학습률", "float", 0.1, min=0.01, max=0.5, step=0.01),
    P("max_depth", "최대 깊이", "int", 3, min=1, max=6, step=1),
)
_HIST_C = (
    P("max_iter", "반복", "int", 100, min=20, max=300, step=10),
    P("learning_rate", "학습률", "float", 0.1, min=0.01, max=0.5, step=0.01),
    P("max_depth", "최대 깊이", "int", 6, min=1, max=16, step=1),
)
_XGB = (
    P("n_estimators", "트리 수", "int", 100, min=20, max=400, step=10),
    P("max_depth", "최대 깊이", "int", 4, min=2, max=10, step=1),
    P("learning_rate", "학습률", "float", 0.1, min=0.01, max=0.3, step=0.01),
)

CLASSIFICATION_MODELS: tuple[ModelSpec, ...] = (
    ModelSpec("dummy", "더미 기준선", "classification", "항상 다수 클래스를 예측합니다. 다른 모델은 이것보다 나아야 합니다.", (P("strategy", "전략", "select", "most_frequent", options=("most_frequent", "stratified")),), default_on=True),
    ModelSpec("logreg", "로지스틱 회귀", "classification", "선형 경계로 고장 확률을 냅니다.", (P("C", "C", "float", 1.0, min=0.1, max=100, step=0.1, help="클수록 규제가 약해집니다."),), default_on=True, scale=True, balance="class_weight"),
    ModelSpec("knn", "KNN", "classification", "가까운 학습 행의 다수결입니다.", (P("n_neighbors", "이웃 수", "int", 11, min=1, max=50, step=1),), slow=True, max_fit=20000, scale=True),
    ModelSpec("tree", "결정 트리", "classification", "질문을 따라가며 클래스를 나눕니다.", (P("max_depth", "최대 깊이", "int", 6, min=1, max=30, step=1),), balance="class_weight"),
    ModelSpec("rf", "랜덤 포레스트", "classification", "여러 트리의 투표입니다.", _TREES_C, default_on=True, balance="class_weight"),
    ModelSpec("extra_trees", "엑스트라 트리", "classification", "분할을 더 무작위로 고르는 트리 앙상블입니다.", _TREES_C, balance="class_weight"),
    ModelSpec("gb", "그래디언트 부스팅", "classification", "이전 트리의 오차를 다음 트리가 보완합니다.", _GB_C, max_fit=60000),
    ModelSpec("hist_gb", "HistGradientBoosting", "classification", "구간으로 나눈 빠른 부스팅입니다.", _HIST_C, default_on=True, balance="class_weight"),
    ModelSpec("adaboost", "에이다부스트", "classification", "틀린 행에 가중치를 실어 약한 트리를 더합니다.", (P("n_estimators", "트리 수", "int", 50, min=10, max=200, step=10), P("learning_rate", "학습률", "float", 1.0, min=0.1, max=2, step=0.1)), max_fit=40000),
    ModelSpec("svm", "SVM", "classification", "선형 SVM입니다. 확률은 시그모이드 보정으로 추정하고, 행이 많으면 표본만 학습합니다.", (P("C", "C", "float", 1.0, min=0.1, max=20, step=0.1), P("kernel", "커널", "select", "linear", options=("linear", "rbf"))), slow=True, max_fit=8000, scale=True, balance="class_weight"),
    ModelSpec("nb", "나이브 베이즈", "classification", "피처가 서로 독립이라는 가정으로 확률을 계산합니다.", (P("var_smoothing", "분산 안정화", "select", "1e-9", options=("1e-9", "1e-7", "1e-5")),), scale=True),
    ModelSpec("mlp", "MLP", "classification", "은닉층 하나인 신경망입니다.", (P("hidden", "은닉 크기", "int", 32, min=8, max=128, step=8), P("max_iter", "최대 반복", "int", 40, min=10, max=150, step=10)), slow=True, max_fit=20000, scale=True),
    ModelSpec("xgb", "XGBoost", "classification", "기울기 부스팅의 한 구현입니다.", _XGB, optional_module="xgboost", balance="xgb"),
    ModelSpec("lgbm", "LightGBM", "classification", "잎 기준으로 자라는 빠른 부스팅입니다.", _XGB, optional_module="lightgbm", balance="lgbm"),
)

_RIDGE = (P("alpha", "alpha", "float", 1.0, min=0.1, max=100, step=0.1),)
_LASSO = (P("alpha", "alpha", "float", 0.01, min=0.01, max=10, step=0.01),)

REGRESSION_MODELS: tuple[ModelSpec, ...] = (
    ModelSpec("linear", "선형 회귀", "regression", "피처의 가중합으로 연속값을 예측합니다.", (), default_on=False, scale=True),
    ModelSpec("ridge", "릿지 회귀", "regression", "계수 크기를 벌점으로 줄인 선형 회귀입니다.", _RIDGE, default_on=True, scale=True),
    ModelSpec("lasso", "라쏘 회귀", "regression", "필요 없는 계수를 0으로 보내려는 선형 회귀입니다.", _LASSO, scale=True),
    ModelSpec("tree_reg", "결정 트리", "regression", "구간 평균으로 연속값을 예측합니다.", (P("max_depth", "최대 깊이", "int", 6, min=1, max=30, step=1),)),
    ModelSpec("rf_reg", "랜덤 포레스트", "regression", "여러 회귀 트리의 평균입니다.", _TREES_C, default_on=True),
    ModelSpec("gb_reg", "그래디언트 부스팅", "regression", "오차를 순차적으로 줄이는 회귀 트리입니다.", _GB_C, max_fit=60000),
    ModelSpec("hist_gb_reg", "HistGradientBoosting", "regression", "구간으로 나눈 빠른 회귀 부스팅입니다.", _HIST_C, default_on=True),
    ModelSpec("knn_reg", "KNN", "regression", "가까운 학습 행의 평균입니다.", (P("n_neighbors", "이웃 수", "int", 11, min=1, max=50, step=1),), slow=True, max_fit=20000, scale=True),
    ModelSpec("xgb_reg", "XGBoost", "regression", "기울기 부스팅 회귀입니다.", _XGB, optional_module="xgboost"),
    ModelSpec("lgbm_reg", "LightGBM", "regression", "잎 기준 부스팅 회귀입니다.", _XGB, optional_module="lightgbm"),
)

ALL_MODELS: tuple[ModelSpec, ...] = ANOMALY_MODELS + CLASSIFICATION_MODELS + REGRESSION_MODELS
BY_KEY = {spec.key: spec for spec in ALL_MODELS}


def has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def specs_for(family: str) -> tuple[list[ModelSpec], list[str]]:
    missing: list[str] = []
    found: list[ModelSpec] = []
    for spec in ALL_MODELS:
        if spec.family != family:
            continue
        if spec.optional_module and not has_module(spec.optional_module):
            missing.append(spec.name)
            continue
        found.append(spec)
    return found, missing


def default_params(spec: ModelSpec) -> dict:
    return {param.key: param.default for param in spec.params}


def spec_by_key(key: str) -> ModelSpec:
    return BY_KEY[key]
