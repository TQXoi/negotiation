"""Typeset the complete Markdown report as a self-contained, searchable Chinese PDF.

Uses local source/assets only. Install rendering dependencies in an isolated location:
  python -m pip install --target /tmp/bpg_pdf_deps_20261203 weasyprint pymupdf
  PYTHONPATH=/tmp/bpg_pdf_deps_20261203 python build_pdf.py
"""
from pathlib import Path
import hashlib, html, json, re, unicodedata
from urllib.parse import urlparse
from markdown_it import MarkdownIt
from bs4 import BeautifulSoup
from weasyprint import HTML
from weasyprint.urls import URLFetcher
from weasyprint.text.fonts import FontConfiguration
import pymupdf

HERE=Path(__file__).resolve().parent
SOURCE=HERE/'Dev16_零外部先验SLM_Harness_完整实验报告_CN.md'
PDF=HERE/'Dev16_零外部先验SLM_Harness_完整实验报告_CN.pdf'
FONT=Path('/tmp/bpg-NotoSansCJKsc-Regular.otf')
if not FONT.exists():FONT=Path('/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf')
raw=SOURCE.read_text()
rendered=MarkdownIt('commonmark',{'html':False}).enable('table').render(raw)
soup=BeautifulSoup(rendered,'html.parser')
headings=[]
for i,h in enumerate(soup.find_all(['h1','h2','h3'])):
    h['id']=f'heading-{i}'
    headings.append({'level':int(h.name[1]),'id':h['id'],'text':h.get_text()})
for p in list(soup.find_all('p')):
    img=p.find('img')
    if img:
        p['class']='figure'
        nxt=p.find_next_sibling()
        if nxt and nxt.name=='p' and nxt.find('em'):
            nxt['class']='caption'
            group=soup.new_tag('div',attrs={'class':'figure-group'})
            p.insert_before(group);group.append(p.extract());group.append(nxt.extract())
for h in soup.find_all('h3'):
    if h.get_text().startswith('3.2 '):h['class']='result-heading'
    if any(h.get_text().startswith('6.'+str(i)+' ') for i in range(1,5)):
        h['class']='result-heading'
        h.find_next('table')['class']='results-table'
for a in soup.find_all('a'):
    href=a.get('href','')
    if href.startswith('/'):a['href']=Path(href).as_uri()
toc=''.join(f'<li><a href="#{h["id"]}">{html.escape(h["text"])}</a></li>' for h in headings if h['level']==2)
css=r'''
@font-face {font-family:ReportCJK;src:url("FONT_URI");font-weight:normal;font-style:normal;}
@page {size:A4;margin:18mm 17mm 18mm;
  @top-left {content:"SLM Harness · Dev16 架构探索";font-family:ReportCJK;font-size:8pt;color:#6c7c8d;}
  @bottom-left {content:"实验完成 2026-12-05 · 开发集探索报告";font-family:ReportCJK;font-size:7pt;color:#6c7c8d;}
  @bottom-right {content:counter(page) " / " counter(pages);font-family:ReportCJK;font-size:8pt;color:#6c7c8d;}
}
@page cover {margin:24mm 22mm;@top-left{content:none;}@bottom-left{content:none;}@bottom-right{content:none;}}
* {box-sizing:border-box;}
html {font-family:ReportCJK,sans-serif;font-size:10pt;color:#20334b;line-height:1.65;}
body {margin:0;}
p {margin:0 0 8pt;orphans:3;widows:3;}
h1,h2,h3 {line-height:1.4;break-after:avoid;}
h1 {font-size:20pt;margin:0 0 15pt;color:#123957;bookmark-level:1;}
h2 {font-size:16pt;margin:22pt 0 12pt;padding-bottom:6pt;border-bottom:1.5pt solid #12828b;bookmark-level:2;}
h3 {font-size:12pt;margin:16pt 0 7pt;color:#126b78;bookmark-level:3;}
article h2:first-of-type {break-before:auto;margin-top:18pt;}
strong {font-weight:bold;color:#142d48;}
a {color:#156e92;text-decoration:none;overflow-wrap:anywhere;}
ul,ol {padding-left:19pt;margin:5pt 0 10pt;}
li {padding-left:2pt;margin-bottom:5pt;orphans:2;widows:2;}
code {font-family:ReportCJK,sans-serif;font-size:.91em;overflow-wrap:anywhere;background:#edf3f6;padding:0 2pt;}
pre {white-space:pre-wrap;overflow-wrap:anywhere;background:#edf3f6;padding:9pt;font-size:8pt;}
blockquote {margin:10pt 0;padding:10pt 12pt;border-left:3pt solid #12828b;background:#edf7f7;}
blockquote p:last-child {margin:0;}
table {width:100%;table-layout:fixed;border-collapse:collapse;font-size:8.0pt;line-height:1.45;margin:9pt 0 13pt;}
thead {display:table-header-group;}
th {background:#e4eef3;color:#123957;font-weight:bold;}
th,td {padding:5pt 4pt;border:0.5pt solid #ced9e1;text-align:left;vertical-align:top;overflow-wrap:anywhere;}
tr {break-inside:avoid;}
tbody tr:nth-child(even){background:#f6f9fb;}
.results-table {font-size:9pt;line-height:1.6;} .results-table td,.results-table th {padding:7pt 4pt;} .results-table th:first-child,.results-table td:first-child {width:19%;} .results-table th:nth-child(2),.results-table td:nth-child(2) {width:10%;} .results-table th:last-child,.results-table td:last-child {width:7%;} .result-heading {break-before:page;} .figure-group {break-inside:avoid;margin:12pt 0;}
.figure {margin:0;text-align:center;}
.figure img {width:100%;max-height:170mm;object-fit:contain;}
.caption {font-size:8.3pt;line-height:1.5;color:#52647b;margin:6pt 0 0;}
em {font-style:normal;}
.cover {page:cover;break-after:page;padding-top:28mm;}
.cover .kicker {font-size:12pt;letter-spacing:2pt;color:#12828b;margin-bottom:14pt;}
.cover h1 {font-size:35pt;line-height:1.35;margin-bottom:16pt;bookmark-level:none;}
.cover .subtitle {font-size:18pt;line-height:1.6;color:#405a74;margin-bottom:26pt;}
.cover .rule {border-top:3pt solid #12828b;width:55mm;margin:22pt 0;}
.cover .scope {background:#edf7f7;padding:14pt 16pt;margin-top:25pt;font-size:10pt;}
.cover .meta {font-size:9pt;line-height:1.9;color:#52647b;margin-top:23pt;}
.contents {break-after:page;}
.contents h1 {bookmark-level:1;}
.contents ol {list-style:none;padding:0;margin-top:18pt;}
.contents li {padding:5pt 0;border-bottom:.5pt solid #e3eaf0;margin:0;}
.contents a::after {content:leader('.') target-counter(attr(href),page);font-size:9pt;}
.contents p {font-size:9pt;color:#52647b;}
'''.replace('FONT_URI',FONT.as_uri())
cover="""<section class="cover"><p class="kicker">EXPERIMENT REPORT · 完整图文版</p>
<h1>零外部先验<br>SLM Harness</h1><p class="subtitle">Dev16 架构探索实验<br>方法、结果、机制诊断与下一阶段计划</p><div class="rule"></div>
<p>固定让步骨架 A · 候选与在线响应规划 B</p>
<div class="scope">16 件商品 · 18 个方法 · 2 种买方模型 · 2 种卖家性格<br>
1,152 局开发主结果 + 144 局 smoke 验证<br>
72 个分组结果单元 · 5 张研究配图 · 商品配对区间</div>
<div class="meta">实验完成：2026 年 12 月 5 日 00:26（北京时间）<br>
报告整理：2026 年 12 月 5 日<br><br>
原始记录复算；未新增模型调用。<br>
本轮用于结构筛选，不是 128 商品正式测试或性能上限结论。<br>
卖家低价报价、低价接受与监管后亏本成交分别统计。</div></section>"""
contents=f"""<section class="contents"><h1>阅读目录</h1>
<p>本文包含完整商品说明、全部 variant、分模型和性格结果表，以及可审计的机制分析。目录与 PDF 书签可点击跳转。</p>
<ol>{toc}</ol><p style="margin-top:18pt">第 1–5 节：背景、协议、商品集、方法和指标；第 6–7 节：完整结果与不确定性；第 8–10 节：A/B 机制诊断与计算开销；第 11–12 节：下一阶段建议与结论边界。</p>
<p>报告内容与图片全部嵌入本文件；原始记录路径仅供进一步核验，理解报告不依赖外部文件。</p></section>"""
document=f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<title>Dev16 零外部先验 SLM Harness 完整实验报告</title><meta name="author" content="BPG 研究项目">
<meta name="description" content="16 商品的完整结果、A/B 架构诊断与扩大实验建议。实验完成于 2026-12-05。">
<style>{css}</style></head><body>{cover}{contents}<article>{soup}</article></body></html>'''
(HERE/'pdf_print.html').write_text(document)
local_fetch=URLFetcher(allowed_protocols={'file','data'},fail_on_errors=True)
HTML(string=document,base_url=str(HERE)+'/',url_fetcher=local_fetch).write_pdf(
    PDF,font_config=FontConfiguration(),pdf_tags=True)

# Verify content presence and PDF structure, and prepare page images for visual inspection.
doc=pymupdf.open(PDF)
text='\n'.join(page.get_text() for page in doc)
(HERE/'pdf_extracted_text.txt').write_text(text)
def norm(s):return re.sub(r'\s+','',unicodedata.normalize('NFKC',s).replace('\u00ad',''))
all_text=norm(text)
missing=[]
for node in soup.find_all(['p','h1','h2','h3','li','th','td']):
    value=norm(node.get_text())
    if len(value)>=8 and value not in all_text:missing.append(value)
# WeasyPrint shares a document-wide resource dictionary across pages. Count
# actually painted images, rather than every image resource listed on each page.
images=[len(page.get_image_info()) for page in doc]
overflow=[]
for i,page in enumerate(doc):
    for b in page.get_text('dict')['blocks']:
        if b['type']!=0:continue
        for line in b['lines']:
            for span in line['spans']:
                x0,y0,x1,y1=span['bbox']
                if x0<0 or y0<0 or x1>page.rect.width+.5 or y1>page.rect.height+.5:
                    overflow.append({'page':i+1,'text':span['text'],'bbox':span['bbox']})
toc_pdf=doc.get_toc()
validation={'source_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
    'pdf_sha256':hashlib.sha256(PDF.read_bytes()).hexdigest(),'pages':len(doc),'bytes':PDF.stat().st_size,
    'pdf_outline_entries':len(toc_pdf),'report_sections':len([h for h in headings if h['level']==2]),
    'embedded_image_instances':sum(images),'figure_pages':[i+1 for i,n in enumerate(images) if n],
    'missing_text_blocks':missing,'out_of_page_text':overflow,'extracted_characters':len(text),
    'empty_pages':[i+1 for i,page in enumerate(doc) if not page.get_text().strip()],
    'export_date_shanghai':'2026-12-05','evidence_cutoff':'2026-12-05T00:26:24+08:00','new_model_calls':0}
(HERE/'pdf_validation.json').write_text(json.dumps(validation,ensure_ascii=False,indent=2)+'\n')
preview=HERE/'preview';preview.mkdir(exist_ok=True)
from PIL import Image, ImageDraw
thumbs=[]
for i,page in enumerate(doc):
    pix=page.get_pixmap(matrix=pymupdf.Matrix(.45,.45),alpha=False)
    im=Image.frombytes('RGB',[pix.width,pix.height],pix.samples)
    cell=Image.new('RGB',(290,410),'#dce4eb');cell.paste(im,((290-im.width)//2,10))
    ImageDraw.Draw(cell).text((10,393),str(i+1),fill='#142d48');thumbs.append(cell)
for offset in range(0,len(thumbs),16):
    batch=thumbs[offset:offset+16];sheet=Image.new('RGB',(4*290,((len(batch)+3)//4)*410),'#dce4eb')
    for j,im in enumerate(batch):sheet.paste(im,((j%4)*290,(j//4)*410))
    sheet.save(preview/f'contact_{offset//16+1}.png')
for i in sorted(set([0,1]+[j for j,n in enumerate(images) if n])):
    doc[i].get_pixmap(matrix=pymupdf.Matrix(1.3,1.3),alpha=False).save(preview/f'page_{i+1:02d}.png')
print(json.dumps(validation,ensure_ascii=False,indent=2))
assert sum(images)==5, 'Missing or duplicated report images'
assert not overflow, 'Text exceeds a page boundary'
assert not missing, 'Source text missing from searchable PDF'
