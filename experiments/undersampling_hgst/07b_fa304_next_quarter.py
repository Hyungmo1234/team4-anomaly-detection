"""FA304 후속: 오경보 304대가 다음 분기(2026 Q1)에 고장 났는지 확인 (results/fa304_drives_h7.csv + data/hgst/2026_Q1_HGST.csv.gz)"""
import json
from pathlib import Path
C_DIR = Path(__file__).resolve().parent   # 스크립트 폴더 기준
DATA = C_DIR.parents[1] / 'data' / 'hgst'    # 00_prepare_hgst.py가 만든 분기 파일
import pandas as pd
fa = pd.read_csv(C_DIR / 'results/fa304_drives_h7.csv', dtype={'serial_number': str}).set_index('serial_number')
q4 = pd.read_csv(DATA / '2025_Q4_HGST.csv.gz', usecols=['serial_number', 'failure'], dtype={'serial_number': str})
n = pd.read_csv(DATA / '2026_Q1_HGST.csv.gz', usecols=['date', 'serial_number', 'failure'], parse_dates=['date'], dtype={'serial_number': str})
present = set(n.serial_number)
fd = n[n.failure == 1].groupby('serial_number').date.max()
fa['in_2026_q1'] = fa.index.isin(present)
fa['failed_2026_q1_date'] = fa.index.map(fd)
fa['days_after_q4_end'] = (fa['failed_2026_q1_date'] - pd.Timestamp('2025-12-31')).dt.days
# 비교 기준: Q4에 고장 나지 않은 HGST 디스크 전체의 Q1 고장률
q4_failed = set(q4.loc[q4.failure == 1, 'serial_number'])
healthy_q4 = set(q4.serial_number) - q4_failed
base = len(healthy_q4 & set(fd.index)) / len(healthy_q4)
out = {
  "fa_drives": len(fa), "failed_in_2026_q1": int(fa.failed_2026_q1_date.notna().sum()),
  "absent_in_2026_q1": int((~fa.in_2026_q1).sum()),
  "failed_within_30d_of_q4_end": int((fa.days_after_q4_end <= 30).sum()),
  "failed_within_7d_of_q4_end": int((fa.days_after_q4_end <= 7).sum()),
  "pending_cluster": {"n": int(fa.pending_197_198_nonzero.sum()),
                      "failed_q1": int(fa.loc[fa.pending_197_198_nonzero.astype(bool), 'failed_2026_q1_date'].notna().sum())},
  "by_cluster": fa.groupby('cluster').agg(n=('in_2026_q1', 'size'), in_q1=('in_2026_q1', 'sum'),
                                          failed_q1=('failed_2026_q1_date', lambda s: int(s.notna().sum()))).to_dict('index'),
  "q4_healthy_all_failed_q1_rate": base, "q4_healthy_all": len(healthy_q4),
  "failure_month": fa.failed_2026_q1_date.dt.to_period('M').value_counts().sort_index().astype(int).rename(str).to_dict(),
  "gone_before_q4_end_and_absent_q1": int(((fa.days_last_obs_to_q_end > 3) & ~fa.in_2026_q1).sum()),
}
fa.to_csv(C_DIR / 'results/fa304_drives_h7.csv')
json.dump(out, open(C_DIR / 'results/fa304_next_quarter_h7.json', 'w'), ensure_ascii=False, indent=1, default=str)
print(json.dumps(out, ensure_ascii=False, indent=1, default=str))
