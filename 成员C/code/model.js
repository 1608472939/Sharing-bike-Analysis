// Inputs use UCI normalized weather values, month 1–12 and hour 0–23.
function simulate(data, x) {
  const {hour, work, holiday, month, yr, weather, temp, hum, wind} = x
  const vars = {
    intercept:1, work, mist:+(weather===2), rain:+(weather>=3),
    temp:10*temp, humidity:10*hum, wind:10*wind, zero:+(hum===0),
    ['h'+hour]:1, ['w'+hour]:work, ['m'+month]:1
  }
  const design = {
    Intercept:1, yr, workingday:work, holiday, temp10:10*temp, hum10:10*hum,
    wind10:10*wind, humidity_zero:+(hum===0),
    ['C(mnth)[T.'+month+']']:1, ['C(weather3)[T.'+Math.min(3,weather)+']']:1,
    ['C(hr)[T.'+hour+']']:1, ['workingday:C(hr)[T.'+hour+']']:work
  }
  const probs = Object.values(data.models).map(m=>{
    const z=Object.entries(m.b).reduce((v,[k,b])=>v+b*(vars[k]??0),0)
    return 1/(1+Math.exp(-Math.max(-40,Math.min(40,z))))
  })
  const counts = ['casual','registered'].map(k=>Math.exp(
    data.nb[k].coefficients.reduce((v,c)=>v+c.beta*(design[c.term]??0),0)))
  const high=Object.values(data.models).map((m,i)=>probs[i]>=m.t)
  return {counts,probs,high,joint:high[0]&&high[2]}
}
