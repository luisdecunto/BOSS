// Pictures of the four cases that can carry the story, taken from the scenes themselves: node site/four.js URL [three.min.js]     writes data/four.webp and data/cells.webp (needs playwright and ffmpeg)
const { chromium } = require('playwright'), fs = require('fs'), os = require('os'), path = require('path'), { execFileSync: run } = require('child_process');
(async () => {
  const [, , url, three] = process.argv, t = fs.mkdtempSync(path.join(os.tmpdir(), 'four-')), b = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] }), p = await b.newPage({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 1 });
  if (three) await p.route(/cdnjs.*three/, r => r.fulfill({ path: three, contentType: 'text/javascript' }));
  const shots = [['dam-break', '#damplay-t', 330, [0, 250, 720, 480]], ['vortices', null, 0, [130, 182, 720, 480]], ['balloon', '#bplay-t', 560, [660, 270, 720, 480]], ['crack', '#cplay-t', 600, [700, 120, 720, 480]]]; let first = 1;
  for (const [k, slider, v, [x, y, w, h]] of shots) {
    if (first) await p.goto(url + '#' + k); else await p.evaluate(k => location.hash = k, k); first = 0; await p.waitForTimeout(4500);
    if (slider) await p.evaluate(([s, v]) => { const e = document.querySelector(s); if (e) { e.value = v; e.dispatchEvent(new Event('input')); } }, [slider, v]); if (k === 'vortices') await p.evaluate(() => { const e = document.getElementById('seam'); e && e.dispatchEvent(new KeyboardEvent('keydown', { key: 'End', bubbles: true })); });
    await p.waitForTimeout(1500); await p.addStyleTag({ content: 'body.shot .s,body.shot #nav,body.shot #labels{visibility:hidden!important}body.shot .s *{visibility:hidden!important}.side::before{display:none!important}' }); await p.evaluate(() => document.body.classList.add('shot')); await p.waitForTimeout(400); await p.screenshot({ path: `${t}/${k}.png`, clip: { x, y, width: w, height: h } }); await p.evaluate(() => document.body.classList.remove('shot'));
  }
  await b.close(); const d = path.join(__dirname, 'data/'); run('ffmpeg', ['-y', '-loglevel', 'error', ...shots.flatMap(s => ['-i', `${t}/${s[0]}.png`]), '-filter_complex', 'hstack=inputs=4', '-quality', '86', d + 'four.webp']); run('ffmpeg', ['-y', '-loglevel', 'error', '-i', `${t}/vortices.png`, '-quality', '90', d + 'cells.webp']);
})();
