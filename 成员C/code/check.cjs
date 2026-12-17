const fs=require('fs'),assert=require('assert')
const js=fs.readFileSync('单车需求.html','utf8').split('<script>')[1].split('</script>')[0]
new Function(js)
const [models,predict]=new Function(js.split('const q=')[0]+js.slice(js.indexOf('function predict'),js.indexOf('function update'))+';return [models,predict]')()
const csv=f=>fs.readFileSync(f,'utf8').trim().split(/\r?\n/).slice(1).map(s=>s.split(','))
const y=csv('results/测试预测.csv'),d=csv('../成员A/data/hour_clean.csv').slice(-y.length)
d.forEach((a,i)=>Object.values(models).forEach((m,j)=>{
let p=predict(m,+a[5],+a[8],a[9]-1,a[10]*100,a[12]*100,a[13]*100,+a[4])
assert(Math.abs(p-y[i][1+j*2])<1e-10)
}))
console.log(y.length*3)
