from pathlib import Path
import json
import pandas as pd
import numpy as np
METRICS=[f'smart_{i}_raw' for i in [5,187,188,196,197,198]]
MIN_N=100  # 모델·컬럼별 최소 관측 장비 수


def _bounds(frames):
    """Pool daily values across chunks, counting distinct drives separately."""
    values, devices = {}, {}
    for frame in frames:
        for model, group in frame.groupby("model", sort=False):
            for metric in METRICS:
                observed = group[metric].notna()
                if not observed.any():
                    continue
                key = model, metric
                values.setdefault(key, []).append(
                    group.loc[observed, metric].to_numpy(dtype=float, copy=True)
                )
                devices.setdefault(key, set()).update(group.loc[observed, "serial_number"].unique())
    rows = []
    for model, metric in sorted(values):
        key = model, metric
        data = np.concatenate(values[key])
        q1, q3 = np.quantile(data, [0.25, 0.75], overwrite_input=True)
        width = q3 - q1
        rows.append([model, metric, len(devices[key]), q1, q3, width,
                     q1 - 1.5 * width, q3 + 1.5 * width])
    return pd.DataFrame(rows, columns=["model","metric","N","Q1","Q3","IQR","low","high"])

NAMES={5:'재할당 섹터 수',187:'복구 불가 오류 보고',188:'명령 시간 초과',
       196:'재할당 이벤트 수',197:'불량 의심 섹터 수',198:'오프라인 복구 불가 섹터 수'}
LABEL={f'smart_{k}_raw':v for k,v in NAMES.items()}

def inspect_metric(d,b,c):
    r=b.loc[b.metric.eq(c)].set_index('model').reindex(d.model).reset_index(drop=True)
    v=d[c].reset_index(drop=True)
    r[["N","high","low"]]=r[["N","high","low"]].astype(float)
    known=r.N.ge(MIN_N)&r.low.notna()&r.high.notna()
    state=np.select([v.isna(),~known,v.gt(r.high),v.lt(r.low)],
                    ['미수집','기준 부족','상한 이탈','하한 이탈'],default='범위 내')
    gap=np.maximum(v-r.high,r.low-v).clip(lower=0).where(known)
    group=v.groupby([d.model,d.date]); rank=(group.rank(method='average',pct=True)*100).where(group.transform('count')>1)
    return pd.DataFrame({'SMART':c,'항목':LABEL.get(c,c),'측정값':v,'하한':r.low.where(known),
       '상한':r.high.where(known),'판정':state,'이탈량':gap,'IQR':r.IQR.where(known),
       '동일모델_당일백분위':rank.round(2),'기준표본수':r.N.fillna(0).astype(int)})

def _predict(b,d):
    d=d.reset_index(drop=True)
    status=d[['date','model','serial_number']].copy()
    evaluated=np.zeros(len(d),int)
    pieces=[]
    for c in METRICS:
        m=inspect_metric(d,b,c)
        evaluated+=m.판정.isin(['상한 이탈','하한 이탈']).to_numpy()|m.판정.eq('범위 내').to_numpy()
        hit=m.판정.str.endswith('이탈')
        pieces.append(m.loc[hit])
    detail=pd.concat(pieces)
    status['평가항목수']=evaluated
    messages=(detail.항목+' 이탈').groupby(level=0).agg(' · '.join)
    status['표시']=messages.reindex(status.index).fillna('범위 내')
    status.loc[evaluated==0,'표시']='판단 보류'
    detail=status.loc[detail.index,['date','model','serial_number']].reset_index(drop=True).join(detail.reset_index(drop=True))
    return status,detail

class SmartIQR:
    '''제조사 하나의 모델별 IQR 기준. fit은 메모리 내 기준 DataFrame용.'''
    def __init__(self,brand):
        self.brand=brand
        self.bounds=None

    @staticmethod
    def prepare(data):
        d=pd.DataFrame([data] if isinstance(data,dict) else data).copy().reset_index(drop=True)
        keys=['date','model','serial_number']
        if d.empty or not set(keys)<=set(d) or d[keys].isna().any().any():
            raise ValueError('date, model, serial_number 값이 필요합니다.')
        d['date']=pd.to_datetime(d.date,errors='raise').dt.normalize()
        for key in keys[1:]:
            d[key]=d[key].astype(str).str.strip()
            if d[key].eq('').any():raise ValueError('빈 식별자')
        if d.duplicated(keys).any():raise ValueError('같은 장비와 날짜의 중복 행이 있습니다.')
        for c in METRICS:
            v=pd.to_numeric(d[c],errors='coerce').astype(float) if c in d else pd.Series(np.nan,index=d.index)
            d[c]=v.where(np.isfinite(v)&(v>=0))
        return d

    def fit(self,reference, *, as_of=None):
        d=self.prepare(reference)
        quarter = (pd.Timestamp(as_of).to_period("Q") - 1 if as_of is not None
                   else d.date.max().to_period("Q"))
        d = d.loc[d.date.dt.to_period("Q").eq(quarter)].copy()
        if d.empty:
            raise ValueError("직전 분기 기준 자료가 없습니다.")
        end = str(d.date.max().date())
        if 'failure' in d:
            f=pd.to_numeric(d.failure,errors='raise')
            if not f.dropna().isin([0,1]).all():raise ValueError('failure는 0 또는 1')
            first=d.date.where(f.eq(1)).groupby([d.model,d.serial_number]).transform('min')
            d=d.loc[first.isna()|d.date.lt(first)].copy()
        if d.empty:raise ValueError('유효 기준 자료 없음')
        self.bounds = _bounds([d])
        self.end = end
        return self

    def predict(self,data):
        """Return device summaries and out-of-range SMART readings for this batch."""
        if self.bounds is None:raise ValueError('fit 또는 load를 먼저 실행하세요.')
        return _predict(self.bounds,self.prepare(data))

    def save(self,path):
        Path(path).write_text(json.dumps(self.to_dict(),ensure_ascii=False,allow_nan=False),encoding='utf8')

    def to_dict(self):
        return dict(version=1,brand=self.brand,end=self.end,minimum=MIN_N,
                    bounds=self.bounds.astype(object).where(self.bounds.notna(),None).to_dict('records'))

    @classmethod
    def from_dict(cls,config):
        if config['version']!=1 or config['minimum']!=MIN_N:raise ValueError('기준 파일 버전 불일치')
        model=cls(config['brand'])
        model.end=config['end']
        model.bounds=pd.DataFrame(config['bounds'], columns=['model','metric','N','Q1','Q3','IQR','low','high'])
        model.bounds=model.bounds.loc[model.bounds.metric.isin(METRICS) & model.bounds.N.gt(0)].copy()
        for col in ['N','Q1','Q3','IQR','low','high']:
            model.bounds[col]=pd.to_numeric(model.bounds[col])
        return model

    @classmethod
    def load(cls,path):
        return cls.from_dict(json.loads(Path(path).read_text(encoding='utf8')))
