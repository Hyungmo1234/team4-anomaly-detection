"""Rebuild a SMART IQR reference from CSV files and inspect one day."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from smart_iqr import METRICS, SmartIQR, _bounds

CHUNK = 60000
RENAME = {}
KEY=['model','serial_number']
def stream(paths):
    for file in paths:
        names=pd.read_csv(file,nrows=0).columns
        mapping={c:RENAME.get(c,c.strip().lower()) for c in names}
        take=[c for c in names if mapping[c] in KEY+['date','failure']+METRICS]
        if not {'date','serial_number'}.issubset(mapping.values()) or len(set(map(mapping.get,take)))!=len(take):
            raise ValueError(f'{file} 날짜·시리얼 열 또는 중복 열 확인')
        if not set(METRICS).intersection(mapping.values()):raise ValueError(f'{file} METRICS/RENAME 확인')
        for b in pd.read_csv(file,usecols=take,dtype={c:'string' for c in take if mapping[c] in KEY},chunksize=CHUNK):
            b=b.rename(columns=mapping)
            if 'model' not in b:b['model']='단일그룹'
            if 'failure' not in b:b['failure']=np.nan
            b['date']=pd.to_datetime(b.date,errors='raise').dt.normalize()
            if b[KEY+['date']].isna().any().any():raise ValueError('누락된 날짜·모델·시리얼 확인')
            b['failure']=pd.to_numeric(b.failure,errors='raise')
            if not b.failure.dropna().isin([0,1]).all():raise ValueError('failure는 0, 1 또는 결측')
            for c in set(METRICS).intersection(b):
                v=pd.to_numeric(b[c],errors='coerce')
                b[c]=v.where(np.isfinite(v)&(v>=0))
            yield b.reindex(columns=['date',*KEY,'failure',*METRICS])

def collect(ref, test, day_override=None):
    # 첫 패스에서 첫 고장일을 찾고, 같은 장비의 첫 고장 당일과 이후를 기준 계산에서 제외
    problems=[]; end=pd.Timestamp.min
    for file in ref:
        cols=pd.read_csv(file,nrows=0).columns
        mp={c:RENAME.get(c,c.strip().lower()) for c in cols}
        take=[c for c in cols if mp[c] in KEY+['date','failure']]
        for b in pd.read_csv(file,usecols=take,dtype={c:'string' for c in take if mp[c] in KEY},chunksize=CHUNK):
            b=b.rename(columns=mp)
            if 'model' not in b:b['model']='단일그룹'
            b['date']=pd.to_datetime(b.date).dt.normalize()
            end=max(end,b.date.max())

            if 'failure' in b:
                e=b.loc[b.failure.eq(1),KEY+['date']]
                if len(e):problems.append(e)
    if end==pd.Timestamp.min:raise ValueError('기준 파일 없음')
    first=pd.concat(problems).groupby(KEY).date.min() if problems else None
    sample=None; rng=np.random.default_rng(42)
    for b in stream(ref):
        if first is not None:
            event=first.reindex(pd.MultiIndex.from_frame(b[KEY])).to_numpy()
            b=b.loc[pd.isna(event)|(b.date.to_numpy()<event)]
        if b.empty:continue
        # 장비마다 무작위 하루를 동일 확률로 선택해 IQR 참조에 사용
        b=b.copy()
        b['_u']=rng.random(len(b))
        g=b.groupby(KEY,sort=False)
        part=b.loc[g['_u'].idxmax()].set_index(KEY)[METRICS+['_u']]

        sample=part if sample is None else pd.concat([sample,part]).sort_values('_u').groupby(level=[0,1],sort=False).tail(1)
    if sample is None:raise ValueError('기준 기간의 유효한 장비 없음')
    current=[]; day=pd.Timestamp(day_override) if day_override else pd.Timestamp.min
    for b in stream(test):
        if not day_override and b.date.max()>day:
            day=b.date.max();current=[]
        if b.date.min()<=day<=b.date.max():current.append(b.loc[b.date.eq(day)].copy())
    if not current or day<=end:raise ValueError('기준 기간 이후의 관측일을 지정하세요')
    d=pd.concat(current,ignore_index=True)
    if d.empty or d.duplicated(KEY).any():raise ValueError('판정일 누락 또는 같은 모델·시리얼 중복')
    return sample,d,end



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--brand', required=True)
    parser.add_argument('--ref', nargs='+', required=True)
    parser.add_argument('--test', nargs='+', required=True)
    parser.add_argument('--day', help='YYYY-MM-DD (default: latest observation)')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    sample, day, end = collect(args.ref, args.test, args.day)
    detector = SmartIQR(args.brand)
    detector.bounds = _bounds(sample)
    detector.end = str(end.date())
    status, detail = detector.predict(day)
    args.out.mkdir(parents=True, exist_ok=True)
    detector.save(args.out / 'iqr.json')
    for name, table in [('status', status), ('detail', detail), ('bounds', detector.bounds)]:
        table.to_csv(args.out / (name + '.csv'), index=False, encoding='utf-8-sig')
    print(f'{len(status)} devices, {len(detail)} deviations')


if __name__ == '__main__':
    main()
