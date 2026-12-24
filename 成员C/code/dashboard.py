"""在冻结的分类模型上评估，导入 A/B 的同一版数据，生成离线演示。"""
import json
import numpy as np
import pandas as pd


def evaluate(test, models, out):
    summaries, bins = [], []
    for key in models:
        p = test[key+'概率'].to_numpy()
        y = test[key+'实际'].to_numpy()
        groups = np.minimum((p*10).astype(int), 9)
        ece = 0.
        for j in range(10):
            mask = groups == j
            if not mask.any():
                continue
            mean, rate = p[mask].mean(), y[mask].mean()
            ece += mask.mean()*abs(mean-rate)
            bins.append(dict(目标=key, 分箱=j, 小时数=int(mask.sum()), 平均概率=mean, 实际比例=rate))
        summaries.append(dict(目标=key, 小时数=len(p), 平均概率=p.mean(), 实际比例=y.mean(),
                              偏差=p.mean()-y.mean(), Brier=np.mean((p-y)**2), ECE=ece))
    # 联合事件直接按同时满足两条件计算，无独立性假设。
    selected = np.ones(len(test), dtype=bool)
    actual = np.ones(len(test), dtype=bool)
    for k in ['散客', '散客占比']:
        selected &= test[k+'概率'].to_numpy() >= models[k]['t']
        actual &= test[k+'实际'].to_numpy() == 1
    tp = int(sum(selected & actual))
    joint = dict(测试小时=len(test), 选中=int(sum(selected)), 实际达标=int(sum(actual)),
                 TP=tp, FP=int(sum(selected & ~actual)), FN=int(sum(~selected & actual)),
                 TN=int(sum(~selected & ~actual)), 精确率=tp/max(1,sum(selected)),
                 召回率=tp/max(1,sum(actual)), 基准率=actual.mean())
    for filename, records in [('概率校准', summaries), ('校准分箱', bins), ('联合筛选', [joint])]:
        pd.DataFrame(records).to_csv(out/(filename+'.csv'), index=False, encoding='utf-8-sig', lineterminator='\n')
    return dict(summary=summaries, bins=bins, joint=joint)


def rain_summary(b, models, n_fit):
    """用 B 的配对检验解释两组次数比，避免把旧结果套用到新模型。"""
    term = 'C(weather3)[T.3]'
    table = pd.read_csv(b/'组间系数差异.csv').set_index('term', verify_integrity=True)
    row = table.loc[term]
    if row.n_fit != n_fit or row.lag_unit != 'obs_row':
        raise ValueError('组间检验样本或滞后单位不一致，请重新运行 B 的 group_difference.py')
    irr = []
    for key in ('casual', 'registered'):
        coef = {x['term']: x['beta'] for x in models[key]['coefficients']}
        irr.append(np.exp(coef[term]))
    casual, registered = irr
    ratio = row['IRR比值_散客除以注册']
    np.testing.assert_allclose([row['散客IRR'], row['注册IRR'], ratio],
                               [casual, registered, casual/registered], rtol=1e-8)
    low, high = row['CI下限_HAC24'], row['CI上限_HAC24']
    if not (0 < low <= ratio <= high and 0 < casual < registered < 1 and high < 1):
        raise ValueError('雨雪效应的方向或显著性发生变化，请复核页面解读')
    return (f'负二项回归使用 {n_fit:,} 个小时，控制月份、钟点等因素后，'
            f'雨雪时散客与注册用户的预期租赁量分别下降 {1-casual:.1%} 和 {1-registered:.1%}，'
            f'散客降幅多 {(registered-casual)*100:.1f} 个百分点。'
            f'两组次数比之比（散客除以注册用户）为 {ratio:.3f}，'
            f'95% 置信区间为 [{low:.3f}, {high:.3f}]，不含 1。'
            '配对 Wald 检验表明组间差异显著，标准误采用 HAC（24 阶）。')


def build(root, d, test, models, rows):
    b = root.parent/'成员B/results'
    src = json.loads((b/'模型参数.json').read_text(encoding='utf8'))
    assert src['selected_model'] == dict(casual='M2', registered='M2')
    pred = pd.read_csv(b/'全样本预测.csv')
    assert pd.to_datetime(pred.timestamp).equals(pd.to_datetime(d.timestamp))
    for key in src['models']:
        np.testing.assert_array_equal(pred['actual_'+key], d[key])
    assert (pred.split.eq('测试') == test).all()
    rain = rain_summary(b, src['models'], int((~test).sum()))
    stats = {}
    for name in ['过散布诊断', '嵌套模型检验', '模型比较_验证集', '最终拟合优度',
                 '最终测试集指标', '残差诊断']:
        stats[name] = json.loads(pd.read_csv(b/(name+'.csv')).to_json(orient='records'))
    # 以训练期的气象边界提醒用户输入是否需要外推。
    bounds = d.loc[d.dteday<'2012-07', ['temp','hum','windspeed']].agg(['min','max'])
    data = dict(models=models, scores=rows, nb=src['models'], stats=stats,
                bounds=bounds.to_dict('list'), **evaluate(d.loc[test],models,root/'results'))
    encoded = json.dumps(data, ensure_ascii=False, allow_nan=False, default=float,
                         separators=(',', ':')).replace('</', '<\\/')
    html = (root/'code/template.html').read_text(encoding='utf8')
    html = html.replace('{{rain_result}}', rain)
    for file in ['style.css', 'model.js', 'ui.js']:
        html = html.replace('{{'+file+'}}', (root/'code'/file).read_text(encoding='utf8').strip())
    (root/'单车需求.html').write_text(html.replace('DATA_HERE',encoded), encoding='utf8', newline='\n')
