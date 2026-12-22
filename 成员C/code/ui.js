'use strict'
const q=s=>document.querySelector(s)
const data=JSON.parse(q('#data').textContent)
const {models,stats,nb,scores,summary,bins,joint}=data
const names=Object.keys(models)
const labels=['散客','注册用户','散客占比']
const colors=['#bc561c','#08776f','#6263aa']
const pct=v=>(v*100).toFixed(1)+'%'
const fmt=(v,n=3)=>typeof v==='number' ? (Number.isInteger(v)?v:v.toFixed(n)) : v
const esc=v=>String(v).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;')
const rows=(a)=>a.map(r=>'<tr>'+r.map(v=>'<td>'+esc(fmt(v))+'</td>').join('')+'</tr>').join('')
function table(head,body) {
  return '<div class="scroll"><table><thead><tr>'+head.split(' ').map(h=>'<th>'+h+'</th>').join('')+
    '</tr></thead><tbody>'+rows(body)+'</tbody></table></div>'
}
function choose(parent,i){
  Array.from(parent.children).forEach((b,j)=>{
    b.classList.toggle('active',i===j)
    b.setAttribute('aria-pressed',i===j)
  })
}
function tabs(parent,items,fn){
  const p=q(parent)
  if(items)p.innerHTML=items.map(x=>'<button>'+x+'</button>').join('')
  Array.from(p.children).forEach((b,i)=>b.onclick=()=>{choose(p,i);fn(i)})
  p.firstElementChild.click()
}
tabs('nav',null,i=>document.querySelectorAll('.panel').forEach((el,j)=>el.hidden=i!==j))
const figures=[
 ['01_小时曲线','注册用户在工作日 8 时与 17 时形成双峰。8 时工作日均值是非工作日的 5.34 倍，散客为 1.09 倍。'],
 ['02_日型分布','散客在非工作日平均每小时 57.4 次，工作日 25.6 次。菱形表示均值，横线表示中位数。'],
 ['03_天气分布','第 4 类强降水等只有 3 个小时，无法稳定估计极端天气的独立影响。'],
 ['04_气象相关','气温与散客、注册用户数量的 Pearson 相关分别为 0.460、0.335。相关性未控制其他因素。']
]
tabs('#tabs',figures.map(f=>f[0].slice(3)),i=>{
  const [file,caption]=figures[i]
  q('#explore').src='../成员A/results/'+file+'.png'
  q('#explore').alt=file.slice(3)
  q('#caption').textContent=caption
})
const months=Array.from({length:12},(_,i)=>i+1)
q('#month').innerHTML=months.map(i=>'<option value="'+i+'">'+i+' 月</option>').join('')
q('#sliders').innerHTML=['temp','hum','wind'].map((k,i)=>
  '<label>'+['气温','湿度','风速'][i]+'<output id="'+k+'V" for="'+k+'"></output>'+
  '<input id="'+k+'" type="range" min="0" max="1" step=".01"></label>').join('')
const num=id=>Number(q('#'+id).value)
const text=id=>q('#'+id).selectedOptions[0].text
const presets=[[8,1,1],[14,0,1],[17,1,3]]
function preset(i){
  const [h,d,w]=presets[i]
  Object.entries({hour:h,day:d,weather:w,yr:1,month:6,temp:.5,hum:.63,wind:.19}).forEach(([k,v])=>q('#'+k).value=v)
  update()
  choose(q('.presets'),i)
}
function chart(series,h){
  const width=q('#plot').clientWidth
  const W=Math.max(314,width), H=W<500?195:235
  const left=39, right=W-18, x=i=>left+i*(right-left)/23
  const max=Math.max(...series.flatMap(s=>s.counts))
  const step=Math.max(1,Math.ceil(max/4/(max>200?50:5))*(max>200?50:5))
  const y=v=>H-28-(H-46)*v/(step*4)
  let svg='<svg viewBox="0 0 '+W+' '+H+'" role="img" aria-label="两类用户逐小时预计次数，点击曲线或移动下方滑块选择时间" font-size="12" fill="#597174">'
  for(let j=0;j<5;j++){
    const t=y(j*step)
    svg+='<path d="M'+left+' '+t+'H'+right+'" stroke="#dfebe9"/><text text-anchor="end" x="33" y="'+(t+4)+'">'+(j*step)+'</text>'
  }
  for(let i=0;i<24;i++)if(i%(W<500?4:2)===0||i===23&&W>640)
    svg+='<text text-anchor="middle" x="'+x(i)+'" y="'+(H-6)+'">'+String(i).padStart(2,'0')+'</text>'
  svg+='<path stroke="#6a9087" stroke-dasharray="4 4" d="M'+x(h)+' 10 V'+y(0)+'"/>'
  for(const k of [1,0]){
    const line=series.map((s,i)=>x(i)+','+y(s.counts[k])).join(' ')
    svg+='<polygon fill="'+colors[k]+'" opacity=".07" points="'+left+','+y(0)+' '+line+' '+right+','+y(0)+'"/>'
    svg+='<polyline points="'+line+'" fill="none" stroke-linejoin="round" stroke-width="3" stroke="'+colors[k]+'"/>'
    svg+='<circle cx="'+x(h)+'" cy="'+y(series[h].counts[k])+'" r="5.5" fill="'+colors[k]+'" stroke="white" stroke-width="2"/>'
  }
  q('#plot').innerHTML=svg+'</svg>'
  q('#plot').onclick=e=>{
    const rect=q('#plot svg').getBoundingClientRect()
    q('#hour').value=Math.round(((e.clientX-rect.left)*W/rect.width-left)*23/(right-left))
    update()
  }
}
function update(){
  const h=num('hour')
  const x={yr:num('yr'),month:num('month'),work:+(num('day')===1),holiday:+(num('day')===2),
    weather:num('weather'),temp:num('temp'),hum:num('hum'),wind:num('wind')}
  choose(q('.presets'),presets.findIndex(([hr,day,w])=>hr===h&&day===num('day')&&w===x.weather&&
    x.yr===1&&x.month===6&&x.temp===.5&&x.hum===.63&&x.wind===.19))
  for(const k of ['temp','hum','wind']) q('#'+k+'V').value=x[k].toFixed(2)
  const alerts=[]
  if(x.hum===0)alerts.push('零湿度按异常标记处理。')
  if(['temp','hum','windspeed'].some(k=>{
    const v=k==='windspeed'?x.wind:x[k]
    return v<data.bounds[k][0]||v>data.bounds[k][1]
  }))alerts.push('气象输入超出分类训练范围，请谨慎解读。')
  q('#warning').textContent=alerts.join(' ')
  const series=Array.from({length:24},(_,hour)=>simulate(data,{...x,hour}))
  const {counts,high,probs,joint:offer}=series[h]
  q('#context').textContent=text('yr')+' 年 '+text('month')+' · '+text('day').split('（')[0]+' · '+text('weather').split('（')[0]
  q('#clock').value=String(h).padStart(2,'0')+':00'
  chart(series,h)
  q('#metrics').innerHTML=names.map((k,i)=>{
    const m=models[k], share=i===2
    const title=share?'占比 ≥ '+(100*m.cut).toFixed(2)+'%':'≥ '+m.cut+' 次'
    const value=share?pct(probs[i]):counts[i].toFixed(1)
    return '<article style="--accent:'+colors[i]+'"><div class="line"><h3>'+labels[i]+'</h3><span class="tag '+(high[i]?'yes':'')+'">'+(high[i]?'预测达标':'预测未达标')+'</span></div>'+
      '<div><b>'+value+'</b><small>'+(share?'达标概率':'次 / 小时')+'</small></div>'+
      '<small>'+title+(share?'':' 的概率 '+pct(probs[i]))+' · 阈值 '+Math.round(100*m.t)+'%</small></article>'
  }).join('')
  const peak=series.findIndex(s=>s.counts[1]===Math.max(...series.map(v=>v.counts[1])))
  q('#advice').innerHTML='<h3>'+(high[1]?'建议优先检查备车量':'注册用户未触发备车提示')+'　·　'+(offer?'入选散客推广试验':'未同时满足推广条件')+'</h3>'+
    '<p>当前情景下，注册用户预计在 '+peak+' 时达到峰值。散客量与占比同时达标才入选。测试期该规则命中 '+joint.TP+' / '+joint.选中+' 个候选小时，仅供筛选，无法推断促销增量。</p>'
}
tabs('.presets',null,preset)
q('#controls').oninput=update
q('#hour').oninput=update
new ResizeObserver(()=>{if(q('#plot').clientWidth)update()}).observe(q('#plot'))

const val=stats.模型比较_验证集
q('#compare').innerHTML=table('用户 模型 泊松χ²/df NB2χ²/df 训练AIC 训练BIC 验证MAE 验证RMSE 验证R²',
  val.map(r=>{
    const d=stats.过散布诊断.find(d=>d.target===r.target&&d.model===r.model)
    return [r.target_name,r.model,d.poisson_pearson_df,d.pearson_df,Math.round(r.aic), Math.round(r.bic),r.val_mae,r.val_rmse,r.val_r2]
  }))
q('#diagnostics').innerHTML=table('用户 比较 自由度 NB2似然比 p值 AIC降幅',
  stats.嵌套模型检验.map(r=>[r.target_name,r.comparison,r.df,r.nb_LR,r.nb_p<.001?'<0.001':r.nb_p,r.delta_aic_nb]))+
  table('用户 拟合小时 α Pearsonχ²/df 伪R² 残差相关（精确24小时）',
  stats.最终拟合优度.map(r=>[r.target_name,r.n_fit,r.alpha,r.pearson_df,r.pseudo_r2,stats.残差诊断.find(d=>d.target===r.target).clock_lag24_acf]))+
  '<p>残差仍有时间相关性。似然比检验按模型假设计算，不能检验两类用户的系数差异。</p>'
q('#testNB').innerHTML=table('用户 分布 MAE RMSE R² 平均偏差',
  stats.最终测试集指标.map(r=>[r.target_name,r.family,r.test_mae,r.test_rmse,r.test_r2,r.test_bias]))
const terms=nb.casual.coefficients.map(c=>{
  const r=nb.registered.coefficients.find(v=>v.term===c.term)
  const ci=v=>fmt(v.irr)+' ['+fmt(v.ci_low)+', '+fmt(v.ci_high)+']'
  return {term:c.term,line:[c.label,c.beta,ci(c),r.beta,ci(r)]}
})
const renderTerms=arr=>table('变量 散客β 散客IRR及区间 注册β 注册IRR及区间',arr.map(x=>x.line))
q('#irr').innerHTML=renderTerms(terms.filter(x=>['C(weather3)[T.2]','C(weather3)[T.3]','temp10','hum10','wind10'].includes(x.term)))
q('#allTerms').innerHTML=renderTerms(terms)
const test=scores.filter(s=>s.样本==='测试')
const header='目标 模型 阈值 AUC 准确率 精确率 召回率 F1'
const scoreLine=s=>[s.目标,s.模型,s.阈值,s.AUC,s.准确率,s.精确率,s.召回率,s.F1]
q('#testLog').innerHTML=table(header,test.map(scoreLine))+
 '<p>散客占比模型召回率只有 '+pct(test[2].召回率)+'，准确率低于全判负的 '+pct(1-test[2].正例率)+'，不宜单独用于排除时段。</p>'
q('#valLog').innerHTML=table(header,scores.filter(s=>s.样本==='验证').map(scoreLine))+
 table('测试目标 命中TP 误报FP 漏报FN 正确排除TN',test.map(s=>[s.目标,s.TP,s.FP,s.FN,s.TN]))
q('#odds').innerHTML=table('变量 散客OR 注册OR 散客占比OR',
 [['雨雪相对晴天','rain'],['气温','temp'],['湿度','humidity'],['风速','wind']].map(([label,k])=>[label,...names.map(n=>Math.exp(models[n].b[k]))]))
q('#summary').innerHTML=table('目标 平均概率 实际正例率 偏差（百分点） Brier ECE',
 summary.map(r=>[r.目标,pct(r.平均概率),pct(r.实际比例),(100*r.偏差).toFixed(1),r.Brier,r.ECE]))
tabs('#calTabs',labels,i=>{
  const groups=bins.filter(r=>r.目标===names[i])
  q('#calibration').innerHTML=reliability(groups)+table('概率区间 小时数 平均预测 实际正例率 偏差（百分点）',
    groups.map(r=>['['+r.分箱*10+'%, '+(r.分箱+1)*10+'%'+(r.分箱===9?']':')'),r.小时数,pct(r.平均概率),pct(r.实际比例),(100*(r.平均概率-r.实际比例)).toFixed(1)]))
})
q('#joint').innerHTML='<p>散客量达标概率 ≥ '+pct(models.散客.t)+' 且散客占比达标概率 ≥ '+pct(models.散客占比.t)+'。逐小时核验两项实际标签，同时为正才算命中。</p>'+
 table('测试小时 实际双达标 候选 命中 误报 漏报 精确率 召回率',[[joint.测试小时,joint.实际达标,joint.选中,joint.TP,joint.FP,joint.FN,pct(joint.精确率),pct(joint.召回率)]])+
 '<p>全体小时中双达标比例为 '+pct(joint.基准率)+'。候选时段可用于小规模随机对照试验，尚无促销转化或增量数据。</p>'

function reliability(groups) {
  // Every point compares the observed rate to the average model score in a nonempty bin.
  const points=groups.map(g=>[44+g.平均概率*232,254-g.实际比例*232,g.小时数])
  const ticks=[0,.25,.5,.75,1].map(k=>{
    const x=44+k*232,y=254-k*232
    return '<path d="M44 '+y+'H276 M'+x+' 22V254" stroke="#d6e5e0"/>'+
      '<text x="'+x+'" y="273" text-anchor="middle">'+k*100+'%</text>'+
      '<text x="38" y="'+(y+4)+'" text-anchor="end">'+k*100+'%</text>'
  }).join('')
  return '<div class="reliability"><svg viewBox="0 0 310 290" role="img" aria-label="横轴为预测概率，纵轴为实际正例率" font-size="11" fill="#526e70">'+ticks+
    '<path d="M44 254L276 22" stroke="#667894" stroke-dasharray="4 4"/>'+
    '<polyline points="'+points.map(([x,y])=>x+','+y).join(' ')+'" fill="none" stroke="#08776f" stroke-width="2"/>'+
    points.map(([x,y,n])=>'<circle cx="'+x+'" cy="'+y+'" r="4" fill="#08776f" stroke="white"><title>'+n+' 小时</title></circle>').join('')+
    '</svg><div><h3>校准曲线 · '+labels[names.indexOf(groups[0].目标)]+'</h3>'+
    '<p>横轴为分箱内的平均预测概率，纵轴为实际正例率。点在虚线上方表示概率偏低，下方表示偏高。每箱宽 10 个百分点，仅展示有观测的分箱。小样本分箱的比例波动较大。</p></div></div>'
}
