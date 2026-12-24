// Optional end-to-end test on an unpacked, offline project copy.
const {chromium}=require('playwright')
const assert=require('node:assert/strict')
const path=require('node:path')
const fs=require('node:fs')
const {pathToFileURL}=require('node:url')
async function run(){
  const file=path.resolve(process.argv[2]||path.join(__dirname,'../单车需求.html'))
  const browser=await chromium.launch({headless:true,channel:process.env.BIKE_BROWSER||'msedge'})
  try{
    const context=await browser.newContext({offline:true,viewport:{width:1440,height:960}})
    const page=await context.newPage()
    const errors=[], failed=[], verified=new Set()
    page.on('pageerror',e=>errors.push(String(e)))
    page.on('requestfailed',r=>failed.push(r.url()))
    page.setDefaultTimeout(5000)
    const loc=s=>page.locator(s)
    const nav=i=>loc('nav button').nth(i).click()
    await page.goto(pathToFileURL(file).href)
    const shot=async name=>{
      if(process.argv[3]){
        fs.mkdirSync(process.argv[3],{recursive:true})
        await page.screenshot({path:path.join(process.argv[3],name+'.png'),fullPage:true})
      }
    }
    if(errors.length)throw Error(errors.join(','))
    assert.match(await loc('#metrics').innerText(),/672\.7/)
    await shot('情景预测')
    for(const i of [1,2,0]){
      await loc('.presets button').nth(i).click()
      assert.equal(await loc('#hour').inputValue(),['8','14','17'][i])
      console.log((await loc('#metrics').innerText()).split('\n').join(' '))
      if(i===1){
        assert.match(await loc('#metrics').innerText(),/144\.7/)
        await loc('#weather').selectOption('3')
        assert.equal(await loc('#hour').inputValue(),'14')
        assert.match(await loc('#metrics').innerText(),/76\.4/)
        assert.match(await loc('#advice').innerText(),/入选散客推广试验/)
      }
    }
    await loc('#day').selectOption('2')
    await loc('#hum').press('Home')
    assert.match(await loc('#warning').innerText(),/零湿度/)
    await loc('#plot svg').click({position:{x:40,y:60}})
    assert.equal(await loc('#hour').inputValue(),'0')
    await nav(1)
    const rain=await loc('#rainComparison').innerText()
    assert.match(rain,/47\.2% 和 37\.7%.*9\.5 个百分点/)
    assert.match(rain,/0\.848.*\[0\.801, 0\.897\].*配对 Wald 检验/)
    for(let i=0;i<4;i++){
      await loc('#tabs button').nth(i).click()
      await loc('#explore').evaluate(img=>img.decode())
      assert.ok(await loc('#explore').evaluate(img=>img.naturalWidth>1000))
    }
    await nav(2)
    await loc('#compare table').waitFor()
    assert.equal(await loc('#compare tbody tr').count(),6)
    assert.equal(await loc('#allTerms tbody tr').count(),67)
    assert.equal(await loc('#testNB tbody tr').count(),4)
    await shot('次数回归')
    await nav(3)
    assert.match(await loc('#joint').innerText(),/60\.1%/)
    for(let i=0;i<3;i++){
      await loc('#calTabs button').nth(i).click()
      assert.ok(await loc('#calibration tbody tr').count()>0)
    }
    await loc('#calTabs button').nth(1).click()
    await shot('分类评估')
    let total=0
    for(const tab of [1,2,3]){
      await nav(tab)
      for(const el of await loc('.panel:visible details summary').all())await el.click()
      for(const a of await loc('.panel:visible a[download]').all()){
        const [dl]=await Promise.all([page.waitForEvent('download'),a.click()])
        assert.equal(await dl.failure(),null)
        const original=path.resolve(path.dirname(file),await a.getAttribute('href'))
        assert.ok(fs.readFileSync(await dl.path()).equals(fs.readFileSync(original)))
        verified.add(dl.url())
        total++
      }
    }
    assert.equal(total,8)
    await page.setViewportSize({width:390,height:844})
    for(const i of [0,1,2,3]){
      await nav(i)
      assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth),'overflow '+i)
    }
    await nav(1)
    await loc('a[href*="探索分析"]').click()
    await page.waitForLoadState()
    assert.equal(await loc('nav button').count(),5)
    // Chromium cancels the navigation for downloads. Exempt only files verified byte for byte.
    assert.deepEqual(failed.filter(url=>!verified.has(url)),[])
    assert.deepEqual(errors,[])
    console.log('PASS: 4 pages, 3 presets, 4 images, 8 downloads, paired test, exploration link, mobile width')
  } finally { await browser.close() }
}
run().catch(e=>{console.error(e);process.exitCode=1})
