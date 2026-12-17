from pathlib import Path
import json
import numpy as np
import pandas as pd

root=Path(__file__).resolve().parents[1]
out=root/'results'
out.mkdir(exist_ok=True)
d=pd.read_csv(root.parent/'成员A/data/hour_clean.csv')
assert not d.duplicated(['dteday','hr']).any() and not d.isna().any().any()
assert (d.casual+d.registered==d.cnt).all() and d.cnt.min()>0
train=d.dteday<'2012-07'
valid=(~train)&(d.dteday<'2012-10')
test=~(train|valid)
features=pd.DataFrame(dict(intercept=np.ones(len(d)),work=d.workingday,
    mist=(d.weathersit==2)*1,rain=(d.weathersit>=3)*1,
    temp=d.temp*10,humidity=d.hum*10,wind=d.windspeed*10,zero=d.humidity_zero))
for h in range(1,24):
    features[f'h{h}']=(d.hr==h)*1
extended=features.copy()
for h in range(1,24):
    extended[f'w{h}']=features.work*features[f'h{h}']
for m in range(2,13):
    extended[f'm{m}']=(d.mnth==m)*1

def sigmoid(z):
    return 1/(1+np.exp(-np.clip(z,-40,40)))

def fit(X,y):
    # Ridge logistic regression, unpenalized intercept
    b=np.zeros(X.shape[1])
    penalty=np.eye(len(b))
    penalty[0,0]=0
    for _ in range(100):
        p=sigmoid(X@b)
        step=np.linalg.solve(X.T@((p*(1-p))[:,None]*X)+penalty,X.T@(y-p)-penalty@b)
        b+=step
        if abs(step).max()<1e-7:
            return b
    raise RuntimeError('未收敛')

def score(y,p,t):
    a=p>=t
    tp=int(y[a].sum())
    n=int(y.sum())
    auc=(pd.Series(p).rank().values[y==1].sum()-n*(n+1)/2)/(n*(len(y)-n))
    return dict(AUC=auc,准确率=(a==y).mean(),精确率=tp/max(1,a.sum()),召回率=tp/n,
                F1=2*tp/(a.sum()+n),正例率=y.mean(),TP=tp,FP=int(a.sum())-tp,FN=n-tp,TN=int(len(y)-a.sum()-n+tp))

rows=[]
models={}
for key,s in [('散客',d.casual),('注册',d.registered),('散客占比',d.casual/d.cnt)]:
    cut=float(s[train].quantile(.75))
    y=(s>=cut).to_numpy(dtype=int)
    candidates=[]
    for name,f in [('基础',features),('扩展',extended)]:
        X=f.to_numpy(float)
        b=fit(X[train],y[train])
        p=sigmoid(X@b)
        t=max(np.arange(1,100)/100,key=lambda v:score(y[valid],p[valid],v)['F1'])
        for threshold in sorted(set([.5,t])):
            r=score(y[valid],p[valid],threshold)
            rows.append(dict(目标=key,界值=cut,模型=name,样本='验证',阈值=threshold,**r))
        candidates.append((score(y[valid],p[valid],t)['F1'],name,t,p,dict(zip(f.columns,b))))
    _,name,t,p,coef=max(candidates,key=lambda x:x[0])
    rows.append(dict(目标=key,界值=cut,模型=name,样本='测试',阈值=t,**score(y[test],p[test],t)))
    models[key]=dict(cut=cut,t=t,b=coef)
    d[key+'概率']=p
    d[key+'实际']=y
pd.DataFrame(rows).to_csv(out/'评估.csv',index=False,encoding='utf-8-sig')
d.loc[test,['timestamp',*d.columns[-6:]]].to_csv(out/'测试预测.csv',index=False,encoding='utf-8-sig')
pd.DataFrame({k:v['b'] for k,v in models.items()}).to_csv(out/'系数.csv',encoding='utf-8-sig')
payload=json.dumps([models,rows],ensure_ascii=False,default=float)
template=(root/'code/template.html').read_text(encoding='utf8')
(root/'单车需求.html').write_text(template.replace('DATA_HERE',payload),encoding='utf8')

