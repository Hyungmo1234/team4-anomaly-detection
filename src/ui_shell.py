"""사이드바, 공통 표, 차트 출력. 페이지 함수 밖에서 st를 호출하지 않는다."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.loading import compact_hdd_frame, load_dataframe, profile_dataframe, sample_by_groups
from src.metro_labels import looks_like_metro, windows_overlapping
from src.preprocessing import default_prepare
from src.presets import PRESETS, get_preset, preset_path

DEFAULT_PRESET_ID = "backblaze"
DEFAULT_MAX_ROWS = 100_000

RESET_KEYS = (
    "an_features",
    "an_models",
    "an_label",
    "sv_features",
    "sv_models",
    "sv_target",
    "sv_resolved",
    "pp_onehot",
    "pp_scale_cols",
    "pp_group",
    "pp_roll_cols",
    "pp_groupz_col",
    "missing_editor",
    "pca_token",
    "pca_view",
)


def inject_css() -> None:
    st.markdown(
        """
        <style>
        .stApp { font-family: "Noto Sans CJK KR", "Noto Sans CJK", sans-serif; }
        div[data-testid="stMetric"] {
            background: #f4f7fb;
            border-left: 4px solid #1f6f8b;
            border-radius: 8px;
            padding: 0.35rem 0.7rem;
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.35rem;
            white-space: normal;
            overflow-wrap: anywhere;
            line-height: 1.25;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def plot_fig(fig) -> None:
    st.plotly_chart(fig, width="stretch", theme=None, config={"displaylogo": False})


def kpi_row(items: list[tuple[str, str]]) -> None:
    # 한 줄에 여섯 개면 값이 잘린다. 세 칸씩 끊는다.
    for start in range(0, len(items), 3):
        chunk = items[start : start + 3]
        columns = st.columns(3)
        for column, (label, value) in zip(columns, chunk):
            column.metric(label, value)


def ensure(key: str, value) -> None:
    if key not in st.session_state:
        st.session_state[key] = value


@st.cache_data(show_spinner=False)
def load_preset_cached(preset_id: str, max_rows: int):
    preset = PRESETS[preset_id]
    path = preset_path(preset)
    if not path.exists():
        raise FileNotFoundError(path)
    if not preset.group_column:
        return load_dataframe(path, max_rows)
    df, note = load_dataframe(path, 0)
    if preset.id == "backblaze":
        df = compact_hdd_frame(df)
    if max_rows and len(df) > max_rows:
        n0 = len(df)
        protect = "failed_drive" if "failed_drive" in df.columns else preset.anomaly_label
        df = sample_by_groups(df, int(max_rows), preset.group_column, protect)
        note = (
            f"원본 {n0:,}행 중 드라이브를 쪼개지 않고 {len(df):,}행을 남겼습니다. "
            "고장난 드라이브를 먼저 넣습니다. 상한이 그 기록보다 작으면 일부 드라이브만 남습니다."
        )
    return df, note


def set_data(df: pd.DataFrame, name: str, preset_id: str | None, note: str) -> None:
    for key in RESET_KEYS:
        st.session_state.pop(key, None)
    profile = profile_dataframe(df)
    st.session_state.raw_df = df
    st.session_state.raw_profile = profile
    st.session_state.profile = profile
    st.session_state.processed_df = None
    st.session_state.preprocess_log = []
    st.session_state.source_name = name
    st.session_state.preset_id = preset_id
    st.session_state.load_note = note
    st.session_state.anomaly_batch = None
    st.session_state.supervised_batch = None
    if "leaderboard" not in st.session_state:
        st.session_state.leaderboard = []


def render_sidebar() -> None:
    st.sidebar.markdown("### HDD SMART 고장 예측")
    st.sidebar.caption("일별 SMART로 7일 안 고장을 예측합니다.")
    st.sidebar.caption("현대 AI 인사이트 캠퍼스 · 4조")
    if "leaderboard" not in st.session_state:
        st.session_state.leaderboard = []
    labels = {preset.name: preset.id for preset in PRESETS.values()}
    default_name = PRESETS[DEFAULT_PRESET_ID].name
    ensure("sb_preset_name", default_name)
    if st.session_state.sb_preset_name not in labels:
        st.session_state.sb_preset_name = default_name
    ensure("sb_max_rows", DEFAULT_MAX_ROWS)
    st.sidebar.selectbox("데이터", list(labels), key="sb_preset_name")
    picked = PRESETS.get(labels.get(st.session_state.sb_preset_name, ""))
    if picked is not None and picked.id == "backblaze":
        st.sidebar.caption(
            "Toshiba 2024 Q3 샘플은 435,263행입니다. 기본 상한은 100000행이라 Community Cloud(1GB)에 맞습니다. "
            "0이면 샘플 전체를 읽습니다. 날짜는 쪼개지 않고, 고장난 드라이브를 먼저 남깁니다."
        )
    else:
        st.sidebar.caption("추가 샘플입니다. 본 과제는 Backblaze Toshiba SMART입니다.")
    upload = st.sidebar.file_uploader("CSV 업로드", type=["csv"])
    st.sidebar.number_input("최대 행 수 (0=전체)", min_value=0, step=10000, key="sb_max_rows")
    if "raw_df" not in st.session_state:
        _boot_default()
    if st.sidebar.button("불러오기", type="primary", width="stretch"):
        _load_from_sidebar(labels, upload)
        st.rerun()
    df = st.session_state.get("raw_df")
    if df is not None:
        st.sidebar.caption(f"현재: {st.session_state.get('source_name')} · {len(df):,}행")
        note = st.session_state.get("load_note") or ""
        if note:
            st.sidebar.caption(note)
        if len(df) > 200000:
            st.sidebar.warning("행이 20만 개를 넘습니다. 느린 모델은 표본만 학습합니다.")
    board = st.session_state.get("leaderboard") or []
    st.sidebar.caption(f"리더보드 {len(board)}개 모델")


def _boot_default() -> None:
    preset = PRESETS[DEFAULT_PRESET_ID]
    try:
        df, note = load_preset_cached(DEFAULT_PRESET_ID, DEFAULT_MAX_ROWS)
    except FileNotFoundError:
        st.sidebar.error("Backblaze 샘플이 없습니다. python scripts/download_backblaze.py 를 실행하세요.")
        return
    except Exception as exc:
        st.sidebar.error(f"샘플을 읽지 못했습니다: {exc}")
        return
    set_data(df, preset.name, preset.id, note)


def _load_from_sidebar(labels: dict, upload) -> None:
    max_rows = int(st.session_state.get("sb_max_rows") or 0)
    try:
        if upload is not None:
            df, note = load_dataframe(upload.getvalue(), max_rows)
            set_data(df, upload.name, None, note)
            return
        preset_id = labels[st.session_state.sb_preset_name]
        df, note = load_preset_cached(preset_id, max_rows)
        set_data(df, PRESETS[preset_id].name, preset_id, note)
    except FileNotFoundError:
        st.sidebar.error("샘플 파일이 없습니다. python scripts/download_all.py")
    except Exception as exc:
        st.sidebar.error(str(exc))


def require_df() -> pd.DataFrame:
    df = st.session_state.get("processed_df")
    if df is None:
        df = st.session_state.get("raw_df")
    if df is None:
        st.info("왼쪽에서 데이터를 불러오세요.")
        st.stop()
    return df


def work_frame(extra_skip: list[str] | None = None):
    """모델 입력. 전처리를 건너뛰었으면 수치 결측만 중앙값으로 채운다."""
    processed = st.session_state.get("processed_df")
    base = processed if processed is not None else st.session_state.get("raw_df")
    profile = st.session_state.get("profile") or {}
    preset = get_preset(st.session_state.get("preset_id"))
    skip = list(profile.get("label_cols") or [])
    if profile.get("time_col"):
        skip.append(profile["time_col"])
    if preset is not None:
        skip.extend(preset.leak_columns)
    if extra_skip:
        skip.extend(extra_skip)
    before = int(base.isna().sum().sum()) if base is not None else 0
    filled = default_prepare(base, skip) if base is not None else base
    changed = filled is not None and int(filled.isna().sum().sum()) < before
    return filled, changed and processed is None


def active_windows(df: pd.DataFrame):
    profile = st.session_state.get("profile") or {}
    preset = get_preset(st.session_state.get("preset_id"))
    if profile.get("time_min") is None:
        return ()
    if not (looks_like_metro(df.columns) or (preset is not None and preset.has_windows)):
        return ()
    return windows_overlapping(profile["time_min"], profile["time_max"])


def param_widget(param, key: str):
    help_text = param.help or None
    if param.kind == "bool":
        ensure(key, bool(param.default))
        return bool(st.checkbox(param.label, key=key, help=help_text))
    if param.kind == "select":
        options = list(param.options)
        if key not in st.session_state or st.session_state[key] not in options:
            st.session_state[key] = param.default if param.default in options else options[0]
        return st.selectbox(param.label, options, key=key, help=help_text)
    if param.kind == "int":
        ensure(key, int(param.default))
        return int(
            st.number_input(
                param.label,
                min_value=int(param.min),
                max_value=int(param.max),
                step=int(param.step or 1),
                key=key,
                help=help_text,
            )
        )
    ensure(key, float(param.default))
    return float(
        st.number_input(
            param.label,
            min_value=float(param.min),
            max_value=float(param.max),
            step=float(param.step or 0.01),
            key=key,
            help=help_text,
        )
    )


def pick_models(specs, key: str):
    names = [spec.name for spec in specs]
    by_name = {spec.name: spec for spec in specs}
    columns = st.columns(4)
    if columns[0].button("전체 선택", key=f"{key}_all"):
        st.session_state[key] = names
        st.rerun()
    if columns[1].button("빠른 모델만", key=f"{key}_fast"):
        st.session_state[key] = [spec.name for spec in specs if not spec.slow]
        st.rerun()
    if columns[2].button("기본 선택", key=f"{key}_default"):
        st.session_state[key] = [spec.name for spec in specs if spec.default_on]
        st.rerun()
    if columns[3].button("선택 해제", key=f"{key}_clear"):
        st.session_state[key] = []
        st.rerun()
    if key not in st.session_state:
        st.session_state[key] = [spec.name for spec in specs if spec.default_on]
    st.session_state[key] = [name for name in st.session_state[key] if name in by_name]
    chosen = st.multiselect("모델", names, key=key)
    return [by_name[name] for name in chosen]


def collect_params(selected) -> dict:
    params = {}
    for spec in selected:
        st.markdown(f"**{spec.name}**")
        st.caption(spec.summary)
        params[spec.key] = {}
        if not spec.params:
            continue
        columns = st.columns(3)
        for i, param in enumerate(spec.params):
            with columns[i % 3]:
                params[spec.key][param.key] = param_widget(param, f"hp_{spec.key}_{param.key}")
    return params


def fmt_time(value) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "-"
    text = str(value)
    return text[:19]
