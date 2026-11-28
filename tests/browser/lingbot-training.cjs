/* Isolated form + actual autosave code. Every request is intercepted; no devices. */
const {chromium} = require('playwright');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {spawnSync} = require('node:child_process');
const root = path.resolve(__dirname, '../..');
const python = process.env.REBOT_TEST_PYTHON || '/home/legion/miniconda3/envs/lerobot/bin/python';
function plan(config) {
  const r = spawnSync(python, ['-c', 'import sys,json;from model_trainer.lingbot_vla_v2.contract import plan;print(json.dumps(plan(json.load(sys.stdin)),ensure_ascii=False))'],
    {cwd:root, input:JSON.stringify(config), encoding:'utf8'});
  assert.equal(r.status, 0, r.stderr); return JSON.parse(r.stdout);
}
function merge(a,b) {
  if(!b || typeof b !== 'object' || Array.isArray(b)) return b;
  const out = {...a}; for(const k of Object.keys(b)) out[k] = merge(out[k],b[k]); return out;
}
(async () => {
  const browser = await chromium.launch({executablePath:'/opt/google/chrome/chrome', headless:true,
    args:['--no-sandbox','--disable-gpu']});
  try {
    const context = await browser.newContext({acceptDownloads:true,viewport:{width:1360,height:1000}});
    const errors=[], calls=[]; let config={}, revision=1, rejectPrepare=false;
    const section = fs.readFileSync(path.join(root,'frontend/pages/train.html'),'utf8')
      .match(/<section class="card" aria-labelledby="lingbotTitle">[\s\S]*?<\/section>/)[0];
    const bootstrap = `window.APP={
      el:id=>document.getElementById(id),q:s=>document.querySelector(s),
      fillForm:(form,values)=>Object.entries(values).forEach(([key,value])=>{var n=form.elements.namedItem(key);if(n)n.value=value;}),
      setAlert:(target,text)=>document.querySelector(target).textContent=text,
      click:(id,fn)=>document.getElementById(id).addEventListener('click',fn),
      onLog:()=>{},toast:()=>{},refreshStatus:()=>{},
      action:async(fn,target)=>{try{return await fn();}catch(e){document.querySelector(target).textContent=e.message;return null;}},
      api:{get:async p=>{var r=await fetch(p);if(!r.ok)throw new Error('HTTP '+r.status);return r.json();},
        post:async(p,v)=>{var r=await fetch(p,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(v)});var data=await r.json();if(!r.ok)throw new Error(data.detail||'HTTP '+r.status);return data;}}
    };`;
    await context.route('**/*', async route => {
      const url=new URL(route.request().url()), p=url.pathname;calls.push(p);
      if(p==='/') return route.fulfill({contentType:'text/html',body:'<!doctype html><html><head><meta charset="utf-8"><link rel="stylesheet" href="/style.css"></head><body><div class="top-right"></div><main class="content">'+section+'</main><script>'+bootstrap+'</script><script src="/autosave.js"></script><script src="/lingbot.js"></script><script>initLingBotTraining(APP).then(()=>window.formReady=true);</script></body></html>'});
      if(p==='/style.css')return route.fulfill({contentType:'text/css',body:fs.readFileSync(path.join(root,'frontend/static/css/style.css'))});
      if(p==='/autosave.js'||p==='/lingbot.js')return route.fulfill({contentType:'text/javascript',body:fs.readFileSync(path.join(root,'frontend/static/js',p==='/autosave.js'?'autosave.js':'lingbot-training.js'))});
      if(p==='/api/config/revision')return route.fulfill({json:{revision}});
      if(p==='/api/config'){
        if(route.request().method()==='POST'){config=merge(config,route.request().postDataJSON());revision++;return route.fulfill({json:{config}});}
        return route.fulfill({json:config});
      }
      if(p==='/api/train/lingbot-vla-v2')return route.fulfill({json:plan({})});
      if(p==='/api/train/lingbot-vla-v2/prepare')return rejectPrepare
        ?route.fulfill({status:400,json:{detail:'测试无效参数'}})
        :route.fulfill({json:plan(route.request().postDataJSON())});
      if(p==='/api/train/lingbot-vla-v2/bundle')return route.fulfill({contentType:'application/zip',headers:{'Content-Disposition':'attachment; filename="trainer.zip"'},body:Buffer.from('fixture')});
      throw new Error('Unexpected request '+p);
    });
    const page=await context.newPage();page.on('pageerror',e=>errors.push(e.message));
    await page.goto('http://rebot.test/');await page.waitForFunction(()=>window.formReady);
    assert.equal(await page.locator('#lingbotGpu').inputValue(),'8');
    await page.locator('#lingbotGpu').fill('4');
    await page.waitForFunction(()=>APP.autosave.state().every(s=>!s.dirty&&!s.saving));
    assert.equal(config.lingbot_vla_v2.gpus,4,'GPU count must autosave independently');
    await page.locator('#lingbotForm summary').click();
    await page.locator('#lingbotTop').fill('observation.images.new_top');
    await page.locator('#btnLingbotPrepare').click();
    try {
      await page.waitForFunction(()=>document.getElementById('lingbotStatus').textContent.startsWith('已生成'),null,{timeout:10000});
    } catch(error) {
      console.error(await page.evaluate(()=>({status:document.getElementById('lingbotStatus').textContent,
        alert:document.getElementById('lingbotAlert').textContent,
        invalid:Array.from(document.querySelectorAll('#lingbotForm :invalid')).map(n=>[n.id,n.value,n.validationMessage])})),errors,calls);
      throw error;
    }
    assert.match(await page.locator('#lingbotStatus').textContent(),/有效批大小 16/);
    assert.deepEqual(config.lingbot_vla_v2.camera_map,['observation.images.new_top','observation.images.left_左','observation.images.left_右']);
    const [download]=await Promise.all([page.waitForEvent('download'),page.locator('#btnLingbotConfig').click()]);
    const saved=JSON.parse(fs.readFileSync(await download.path(),'utf8'));
    assert.equal(saved.gpus,4);
    assert.equal(saved.camera_map['observation.images.new_top'],'observation.images.camera_top');
    assert.equal(Object.keys(saved.camera_map).length,3);
    await page.screenshot({path:'/tmp/rebot-lingbot-training-ui.png',fullPage:true});
    rejectPrepare=true;
    await page.locator('#lingbotSteps').fill('1234');
    assert.equal(await page.locator('#btnLingbotConfig').isDisabled(),true);
    await page.locator('#btnLingbotPrepare').click();
    await page.waitForFunction(()=>document.getElementById('lingbotStatus').textContent.startsWith('生成失败'));
    assert.match(await page.locator('#lingbotAlert').textContent(),/测试无效参数/);
    await Promise.all([page.waitForEvent('download'),page.locator('#btnLingbotBundle').click()]);
    assert.equal(config.lingbot_vla_v2.steps,1234,'bundle download must flush latest settings');
    assert.equal(calls.some(p=>p==='/api/train/start'||p.startsWith('/api/devices')),false);
    assert.deepEqual(errors,[]);
    console.log('LingBot UI: actual autosave, camera rename, plan/config/bundle download, error recovery passed');
  } finally {await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
