// Run with Node 18+ from any directory. Verify the actual embedded model.
const fs=require('node:fs'), path=require('node:path'), assert=require('node:assert/strict')
const root=path.resolve(__dirname,'..')
const read=f=>fs.readFileSync(path.join(root,f),'utf8').replaceAll('\r\n','\n')
const html=read('单车需求.html')
const [payload,source,ui]=Array.from(html.matchAll(/<script[^>]*>([\s\S]*?)<\/script>/g),m=>m[1])
const data=JSON.parse(payload)
assert.equal(source.trim(),read('code/model.js').trim())
assert.equal(ui.trim(),read('code/ui.js').trim())
new Function(ui)
const simulate=new Function(source+';return simulate')()
// The three inputs contain only timestamp, date, numeric and simple category fields.
function csv(f){
  const [header,...lines]=read(f).trim().split(/\r?\n/).map(x=>x.split(','))
  return lines.map(v=>Object.fromEntries(header.map((k,j)=>[k,v[j]])))
}
const a=csv('../成员A/data/hour_clean.csv'), b=csv('../成员B/results/全样本预测.csv')
const c=csv('results/测试预测.csv')
assert.equal(a.length,17379)
assert.equal(a.length,b.length)
assert.equal(c.length,2168)
let i=0, tp=0, fp=0, fn=0, tn=0
const totals=Object.keys(data.models).map(()=>[0,0,0])
for(const [j,row] of a.entries()){
  assert.equal(row.timestamp,b[j].timestamp)
  const {counts,probs,joint}=simulate(data,{hour:+row.hr,work:+row.workingday,
    month:+row.mnth,yr:+row.yr,holiday:+row.holiday,weather:+row.weathersit,
    temp:+row.temp,hum:+row.hum,wind:+row.windspeed})
  assert.ok(Math.abs(counts[0]-b[j].pred_casual)<1e-8)
  assert.ok(Math.abs(counts[1]-b[j].pred_registered)<1e-8)
  if(b[j].split!=='测试')continue
  const prediction=c[i++]
  assert.equal(prediction.timestamp,row.timestamp)
  const observed=[+row.casual,+row.registered,row.casual/row.cnt]
  const labels=Object.entries(data.models).map(([name,m],k)=>{
    assert.ok(Math.abs(probs[k]-prediction[name+'概率'])<1e-10)
    const y=+(observed[k]>=m.cut)
    assert.equal(y,+prediction[name+'实际'])
    totals[k][0]+=probs[k]
    totals[k][1]+=y
    totals[k][2]+=(probs[k]-y)**2
    return y
  })
  if(labels[0]&&labels[2])joint?tp++:fn++
  else joint?fp++:tn++
}
assert.equal(i,c.length)
const J=data.joint
assert.deepEqual([tp,fp,fn,tn],[J.TP,J.FP,J.FN,J.TN])
assert.equal(tp/(tp+fp),J.精确率)
assert.equal(tp/(tp+fn),J.召回率)
data.summary.forEach((r,k)=>{
  const group=data.bins.filter(b=>b.目标===r.目标)
  assert.equal(group.reduce((s,b)=>s+b.小时数,0),i)
  const ece=group.reduce((s,b)=>s+b.小时数*Math.abs(b.实际比例-b.平均概率),0)/i
  assert.ok(Math.abs(ece-r.ECE)<1e-10)
  for(const [j,x] of [r.平均概率,r.实际比例,r.Brier].entries())
    assert.ok(Math.abs(totals[k][j]/i-x)<1e-10)
})
for(const m of html.matchAll(/href="([^"]+)"/g))assert.ok(fs.existsSync(path.resolve(root,m[1])),m[1])
console.log('PASS',a.length*2,'counts,',i*3,'probabilities, calibration, joint rule and links')
