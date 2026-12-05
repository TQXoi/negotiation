"""Bundle the frontend and report for offline review; no research logs are included."""
from pathlib import Path
import json,zipfile
P=Path(__file__).resolve().parent
css=(P/'styles.css').read_text()
page=(P/'index.html').read_text().replace('<link rel="stylesheet" href="styles.css">','<style>'+css+'</style>')
page=page.replace('<script defer src="data.js"></script>','').replace('<script defer src="app.js"></script>','')
report=(P/'report.html').read_text().replace('<link rel="stylesheet" href="styles.css">','<style>'+css+'</style>')
# A report opened from a Blob has no relative directory. Its top bar only offers printing;
# the original frontend remains open with the Markdown download and source navigation.
start=report.index('<header class="report-top">');end=report.index('</header>',start)+len('</header>')
report=report[:start]+'<header class="report-top"><span>完整中文报告 · 关闭此标签可返回汇报</span><button onclick="window.print()">打印 / 保存 PDF</button></header>'+report[end:]
report=report.replace('<a href="index.html#evidence">','<span>').replace('</a>','</span>')
assets=json.dumps({'report.html':report,'REPORT_CN.md':(P/'REPORT_CN.md').read_text(),'evidence.json':(P/'evidence.json').read_text()},ensure_ascii=False).replace('</','<\\/')
js='''\nconst reviewAssets = ASSETS;
document.querySelectorAll('a[href]').forEach(a=>{const key=a.getAttribute('href');if(!(key in reviewAssets))return;const mime=key==='report.html'?'text/html':key.endsWith('.json')?'application/json':'text/markdown';a.href=URL.createObjectURL(new Blob([reviewAssets[key]],{type:mime+';charset=utf-8'}));if(key==='report.html'){a.target='_blank';a.rel='noopener';}else{a.download=key;}});
'''.replace('ASSETS',assets)
scripts=''.join('<script>'+s.replace('</script','<\\/script')+'</script>' for s in [(P/'data.js').read_text(),(P/'app.js').read_text(),js])
(P/'BPG_中文汇报.html').write_text(page.replace('</body>',scripts+'</body>'))
with zipfile.ZipFile(P/'BPG_理解汇报包.zip','w',zipfile.ZIP_DEFLATED) as z:
 for name in ['BPG_中文汇报.html','REPORT_CN.md','evidence.json','README.md','verification.json']:
  z.write(P/name,name)
print('Offline HTML and review ZIP created')
