"""MetroPT-3 공기 누출 구간과 파생 라벨.

고장 시각은 UCI 데이터셋 페이지(id 791)의 Failure Information 표를 따른다.
표의 두 번째 행 번호가 #1로 중복되고, 정비 메모가 30Apr로 적혀 있으나
고장 시각 자체는 2020-05-29 23:30 ~ 2020-05-30 06:00 이다.
2024년 일부 논문은 2번 고장의 끝을 5월 29일 23:59로 적는다.
이 앱은 팀이 확인한 UCI 표를 그대로 쓴다.

원본 타임스탬프는 10초 간격이다. UCI 본문에는 1Hz와 0.1Hz가 함께 적혀 있고,
행 수(1,516,948)와 실제 간격은 0.1Hz(10초)와 맞다.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# 아날로그 7개. 디지털 신호는 운전 상태라 기본 피처에서는 뺀다.
ANALOG_COLUMNS = (
    "TP2",
    "TP3",
    "H1",
    "DV_pressure",
    "Reservoirs",
    "Oil_temperature",
    "Motor_current",
)
DIGITAL_COLUMNS = (
    "COMP",
    "DV_eletric",
    "Towers",
    "MPG",
    "LPS",
    "Pressure_switch",
    "Oil_level",
    "Caudal_impulses",
)

UCI_NOTE = (
    "고장 4건의 시각은 UCI MetroPT-3 Failure Information 표와 같습니다. "
    "표에는 두 번째 행 번호가 #1로 중복되고, 5월 29일 고장의 정비 메모가 30Apr로 적혀 있습니다. "
    "2024년 논문 일부는 2번 고장의 끝을 5월 29일 23:59로 적지만, 이 앱은 UCI 표의 5월 30일 06:00을 따릅니다. "
    "4월 18일 23:59는 그날의 끝으로 보고 23:59:59까지 포함합니다."
)

LITERATURE_NOTE = (
    "문헌에서 자주 언급되는 전조는 다음과 같습니다. "
    "7월 15일 고장은 약 24시간 전부터 Motor_current, Oil_temperature, TP2가 오르고, "
    "5월 29일과 6월 5일 고장은 직전 1시간 동안 TP2와 DV_pressure가 오릅니다. "
    "화면의 해석 문장은 문헌 문장이 아니라 이번 학습 점수에서 계산합니다."
)


@dataclass(frozen=True)
class FailureWindow:
    name: str
    start: pd.Timestamp
    end: pd.Timestamp


def _ts(text: str) -> pd.Timestamp:
    return pd.Timestamp(text)


# 4월 18일 끝은 표기의 23:59를 그 분의 끝까지로 읽는다.
WINDOWS: tuple[FailureWindow, ...] = (
    FailureWindow("공기 누출 1", _ts("2020-04-18 00:00:00"), _ts("2020-04-18 23:59:59")),
    FailureWindow("공기 누출 2", _ts("2020-05-29 23:30:00"), _ts("2020-05-30 06:00:00")),
    FailureWindow("공기 누출 3", _ts("2020-06-05 10:00:00"), _ts("2020-06-07 14:30:00")),
    FailureWindow("공기 누출 4", _ts("2020-07-15 14:30:00"), _ts("2020-07-15 19:00:00")),
)


def failure_windows() -> tuple[FailureWindow, ...]:
    return WINDOWS


def looks_like_metro(columns) -> bool:
    cols = set(map(str, columns))
    needed = {"TP2", "Oil_temperature", "Motor_current", "DV_pressure"}
    return needed.issubset(cols)


def windows_overlapping(tmin, tmax) -> tuple[FailureWindow, ...]:
    tmin = pd.Timestamp(tmin)
    tmax = pd.Timestamp(tmax)
    if tmin.tzinfo is not None:
        tmin = tmin.tz_localize(None)
    if tmax.tzinfo is not None:
        tmax = tmax.tz_localize(None)
    return tuple(w for w in WINDOWS if w.end >= tmin and w.start <= tmax)


def label_timestamps(timestamps, pre_hours: float = 24) -> pd.DataFrame:
    """고장 구간은 failure=1, 그 직전 pre_hours 시간은 pre_failure=1.

    고장 구간과 겹치면 failure가 우선이고 pre_failure는 0이다.
    pre 구간은 고장 시작 시각을 포함하지 않는다.
    """
    t = pd.to_datetime(pd.Series(timestamps), errors="coerce").reset_index(drop=True)
    if getattr(t.dt, "tz", None) is not None:
        t = t.dt.tz_localize(None)
    values = t.to_numpy()
    failure = np.zeros(len(t), dtype=np.int8)
    pre = np.zeros(len(t), dtype=np.int8)
    hours = float(pre_hours)
    for window in WINDOWS:
        start = np.datetime64(window.start)
        end = np.datetime64(window.end)
        failure = np.where((values >= start) & (values <= end), np.int8(1), failure)
        pre_start = np.datetime64(window.start - pd.Timedelta(hours=hours))
        pre = np.where((values >= pre_start) & (values < start), np.int8(1), pre)
    pre = np.where(failure == 1, np.int8(0), pre)
    return pd.DataFrame({"failure": failure, "pre_failure": pre})
