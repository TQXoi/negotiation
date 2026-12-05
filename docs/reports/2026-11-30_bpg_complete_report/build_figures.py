"""Rebuild report figures from saved results. No inference or network calls."""
from pathlib import Path
import os, json, hashlib, statistics
os.environ.setdefault('MPLCONFIGDIR', '/tmp/bpg_report_mpl_20261130')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
ASSETS = OUT / 'assets'
font_manager.fontManager.addfont('/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf')
plt.rcParams.update({'font.family': ['Droid Sans Fallback', 'DejaVu Sans'], 'font.size': 11,
    'axes.unicode_minus': False, 'axes.spines.top': False, 'axes.spines.right': False,
    'figure.facecolor': '#f8fafc', 'axes.facecolor': '#f8fafc', 'text.color': '#172b4d',
    'axes.labelcolor': '#172b4d', 'xtick.color': '#44546f', 'ytick.color': '#44546f',
    'savefig.facecolor': '#f8fafc', 'svg.fonttype': 'path'})
C = {'OG':'#8293a8', 'Z3':'#087f8c', 'F3':'#db9930', 'L3':'#8570b5', 'blue':'#3378b5', 'red':'#c65c53'}
sources = {}
checks = []
def read(path):
    p = ROOT / path
    sources[path] = hashlib.sha256(p.read_bytes()).hexdigest()
    return json.loads(p.read_text())
v3 = read('runs/simple/concession_20261125/persona_v3_r0/persona_v3_tables.json')
baseline = {s:read(f'runs/simple/baselines_20261126/baseline_table_{s}.json') for s in ['r0','r1']}
tracks = ['self14_neutral','self30_neutral','self14_unyielding']
ap = {s:read(f'runs/ap_simpleenv_selfplay_ceiling_20261125/r0/analysis_{s}.json') for s in tracks}
pilot = read('docs/reviews/2026-11-28_bpg_ablation_frontier/results.json')
personas = ['neutral','begging','insulting','unyielding']
persona_cn = ['neutral\n中性','begging\n恳求','insulting\n侮辱','unyielding\n强硬']
for persona in personas:
    for arm, variant in {'OG':'og_narrator_v2','Z3':'bpgCZ3','F3':'bpgCF3','L3':'bpgF_dt_reader'}.items():
        rel = f'runs/simple/concession_20261125/persona_v3_r0/{persona}/online/{variant}_episodes.jsonl'
        p=ROOT/rel; sources[rel]=hashlib.sha256(p.read_bytes()).hexdigest()
        rows=[json.loads(x) for x in p.read_text().splitlines()]
        assert len(rows)==(512 if persona=='neutral' else 256)
        assert len({x['scenario']['item_id'] for x in rows})==128
        assert abs(statistics.mean(x['reward'] for x in rows)-v3['summary'][persona][arm]['reward'])<.00051
        checks.append({'group':f'{persona}/{arm}','episodes':len(rows),'check':'raw mean and item count match v3 table'})

def save(fig, name):
    fig.savefig(ASSETS/f'{name}.png',dpi=180,bbox_inches='tight')
    fig.savefig(ASSETS/f'{name}.svg',bbox_inches='tight')
    plt.close(fig)
def canvas(title, subtitle, figsize=(14,8)):
    fig, ax=plt.subplots(figsize=figsize)
    ax.set(xlim=(0,100),ylim=(-3,100)); ax.axis('off')
    fig.suptitle(title,x=.05,ha='left',y=.97,fontsize=22,fontweight='bold')
    fig.text(.05,.91,subtitle,fontsize=12,color='#52647a')
    fig.subplots_adjust(top=.87,bottom=.04,left=.03,right=.97)
    return fig,ax
def box(ax,x,y,w,h,title,body='',color='#e9f4f4',fs=12):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.6,rounding_size=1.6',
        facecolor=color,edgecolor='#cbd5e1',linewidth=1))
    ax.text(x+w/2,y+h-4,title,ha='center',va='top',fontsize=fs+2,fontweight='bold')
    if body: ax.text(x+w/2,y+h/2-2,body,ha='center',va='center',fontsize=fs,linespacing=1.65)
def arrow(ax,x1,y1,x2,y2,label='',color='#5a718b'):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=15,color=color,lw=1.7))
    if label:ax.text((x1+x2)/2,(y1+y2)/2+2,label,ha='center',fontsize=10,color=color)

fig,ax=canvas('BPG：把对手判断、策略决策与公开表达分开',
    '概念框架图；各环境使用不同实现。卖家隐藏信息只允许进入评估器。')
box(ax,2,70,27,24,'公开状态 O','商品信息、公开对话\n动作 / 报价、当前轮次\n加上买方自己的预算', '#e8eef7')
box(ax,37,70,27,24,'外部知识 / 拟合产物','历史 L3、当前 Z3/F3 各不同\nZ3 仍有 elicited 成本估计\n纯 LLM 新路线关闭该输入','#fff2da',11)
box(ax,72,70,26,24,'当前实现的边界','Z3 的成本估计也直接影响 P\n包括开局、风险与报价边界\n消融需切断全部作用路径','#fff2da',10)
box(ax,2,29,27,29,'B · Belief','对手可能接受什么价？\n是否会退出？有多不确定？\n随公开证据更新')
box(ax,37,29,27,29,'P · Planner','比较报价、接受与等待\n平衡利润、成交率与时间\n锁定动作 / 价格 / 沟通意图','#e8eef7')
box(ax,72,29,26,29,'G · Generator','表达已锁定的决策\n生成卖家可见的话术\n不擅自修改动作与价格','#f0ebf8')
arrow(ax,15,70,15,59);arrow(ax,50,70,22,59);arrow(ax,50,70,50,59);arrow(ax,29,43,36,43);arrow(ax,64,43,71,43)
box(ax,72,0,26,20,'环境与卖家','执行动作、回复、成交或退出','#edf0f4',11)
arrow(ax,85,29,85,21)
arrow(ax,72,10,15,10,'公开反馈进入下一轮');arrow(ax,15,10,15,28)
ax.text(2,63,'O 同时提供给 P / G；图中省略重复连线',fontsize=10,color='#52647a')
ax.text(34,23,'共同协议层：格式、合法动作、预算校验',fontsize=11)
ax.text(34,16,'隐藏成本、卖家 Thought、未来结局不回流给买家',fontsize=10,color=C['red'])
save(fig,'01_bpg_architecture')

fig,ax=canvas('环境地图：同一种分工，不同的决策问题',
    '不能把不同分数尺度、对手设置、任务版本汇成一个“总排名”。',figsize=(14,9))
cards=[(2,56,'SimpleEnv','单商品价格 · 6 轮\n近期主结果：Z3 / F3 / L3\n归一化买家收益'),
       (36,56,'NegotiationArena','价格子任务 · 历史主实验\n候选计划搜索与对手预测\n本地买方价格效用'),
       (70,56,'AgenticPay','单 / 多商品及多卖家适配\n近期：uniform_online + guard\n原生 BuyerScore（不同版本分开）'),
       (2,12,'ANL2025','顺序、多议题、多笔合同\n组合效用与继续谈判价值\n无自然语言 G'),
       (36,12,'CaSiNo / Marketplace','资源分配 / 采购信息收集\n独立 chooser / 询问信息价值\n历史探索与失败边界'),
       (70,12,'AgoraBench','已准备适配与运行清单\n未找到完整结果产物\n不能记为完成的验证')]
for x,y,title,body in cards:box(ax,x,y,28,34,title,body,'#e9f4f4' if x==2 and y==56 else '#e8eef7',11)
save(fig,'02_environment_map')

fig,(a,b)=plt.subplots(1,2,figsize=(14,5.7),gridspec_kw={'width_ratios':[1.5,1]})
x=np.arange(4); w=.19
for j,arm in enumerate(['OG','Z3','F3','L3']):
    vals=[v3['summary'][p][arm]['reward'] for p in personas]
    bars=a.bar(x+(j-1.5)*w,vals,w,label=arm,color=C[arm])
    if arm=='Z3': a.bar_label(bars,fmt='%.3f',fontsize=10,padding=4,color=C['Z3'])
a.set_xticks(x,persona_cn);a.set_ylim(0,.73);a.set_ylabel('平均归一化收益（越高越好）');a.legend(ncol=4,frameon=False,loc='upper right');a.grid(axis='y',alpha=.15);a.set_axisbelow(True)
for j,p in enumerate(personas):
    m,lo,hi,_=v3['within_v3'][p]['Z3 - OG']
    b.errorbar(m,3-j,xerr=[[m-lo],[hi-m]],fmt='o',capsize=5,color=C['Z3'],ms=8)
    b.text(hi+.006,3-j,f'+{m:.3f}',va='center',fontsize=10)
b.set_yticks(range(4),['强硬','侮辱','恳求','中性']);b.axvline(0,color='#8293a8',ls='--');b.set_xlim(-.015,.27);b.set_ylim(-.6,3.6);b.set_xlabel('Z3 − OG：按商品配对的 95% CI');b.grid(axis='x',alpha=.15)
fig.suptitle('SimpleEnv：Z3 在四种 persona 上均高于 OG（11 月 25 日 v3）',fontsize=18,y=.98)
fig.text(.06,.025,'每组均为 128 商品；neutral 每商品 4 次，其他 persona 每商品 2 次。柱图是均值，右图是差值区间。',fontsize=10)
fig.subplots_adjust(top=.86,bottom=.2,wspace=.30)
save(fig,'03_simpleenv_results')

fig,(a,b)=plt.subplots(1,2,figsize=(14,6),gridspec_kw={'width_ratios':[1.2,1]})
names=list(baseline['r0']['overall'])
labels=['RLVR 提示（未训练）','Opponent simulation','ASTRA price','Boulware + LLM','Bayes + LLM','OG','Z3 / No-fit']
vals=[baseline['r0']['overall'][k]['reward'] for k in names]
bars=a.barh(range(len(names)),vals,color=[C['Z3'] if n=='No-fit' else C['OG'] for n in names])
a.bar_label(bars,fmt='%.3f',padding=4,fontsize=10);a.set_yticks(range(len(names)),labels);a.set_xlim(-.09,.4);a.axvline(0,color='#8293a8',lw=1);a.set_xlabel('r0：四种 persona 等权平均收益');a.grid(axis='x',alpha=.15);a.set_axisbelow(True)
for j,s in enumerate(['r0','r1']):
    vals=baseline[s]['vs_og']['No-fit']['overall']
    yy=1-j
    for offset,k,col,label in [(.22,'total',C['Z3'],'总收益差'),(0,'deal_rate_effect',C['OG'],'成交率项'),(-.22,'deal_quality_effect',C['F3'],'成交质量项')]:
        m,lo,hi=vals[k];b.errorbar(m,yy+offset,xerr=[[m-lo],[hi-m]],fmt='o',color=col,capsize=4,label=label if j==0 else None)
b.axvline(0,color='#8293a8',ls='--');b.set_yticks([0,1],['r1','r0']);b.set_ylim(-.55,1.55);b.set_xlim(-.06,.14);b.set_xlabel('Z3 − OG：收益差及统计分解（95% CI）');b.legend(frameon=False,fontsize=9,loc='upper center',bbox_to_anchor=(.5,1.10),ncol=3);b.grid(axis='x',alpha=.15)
fig.suptitle('SimpleEnv 扩展对照：收益主要与成交质量项相关',fontsize=18,y=.98)
fig.text(.05,.02,'11 月 26 日；r0 与 r1 的竞争方法不完全相同。分解是统计恒等式，不是因果机制识别；RLVR 行不是训练后的 RLVR。',fontsize=10)
fig.subplots_adjust(top=.87,bottom=.17,left=.17,right=.97,wspace=.32)
save(fig,'04_simpleenv_baselines')

fig,(a,b)=plt.subplots(1,2,figsize=(14,6),gridspec_kw={'width_ratios':[1.25,1]})
for j,t in enumerate(tracks):
    for k,(arm,col) in enumerate([('og',C['OG']),('uniform_online',C['Z3']),('oracle_rollout',C['F3'])]):
        if arm not in ap[t]['arms']:continue
        val=ap[t]['arms'][arm]['mean'];xx=j+(k-1)*.24
        a.bar(xx,val,.22,color=col,label={'og':'OG','uniform_online':'BPG','oracle_rollout':'Oracle（诊断）'}[arm] if j==0 else None)
        a.text(xx,val+1,f'{val:.2f}',ha='center',fontsize=9)
    d=ap[t]['arms']['uniform_online'];m=d['difference'];lo,hi=d['interval'];yy=2-j
    b.errorbar(m,yy,xerr=[[m-lo],[hi-m]],fmt='o',capsize=5,color=C['Z3'],ms=8)
    b.text(m,yy+.18,f'{m:+.2f} [{lo:.2f}, {hi:.2f}]',ha='center',fontsize=10)
a.set_xticks(range(3),['14B / neutral','30B / neutral','14B / unyielding']);a.set_ylim(0,110);a.set_ylabel('AgenticPay BuyerScore');a.legend(ncol=3,fontsize=9,frameon=False,loc='upper right');a.grid(axis='y',alpha=.15);a.set_axisbelow(True)
b.set_yticks(range(3),['14B 强硬','30B 中性','14B 中性']);b.set_ylim(-.5,2.6);b.set_xlim(-16,23);b.axvline(0,color='#8293a8',ls='--');b.set_xlabel('BPG − OG：情景簇 bootstrap 95% CI');b.grid(axis='x',alpha=.15)
fig.suptitle('AgenticPay 更硬卖家：有优化空间，但 BPG 优势尚未稳定',fontsize=18,y=.98)
fig.text(.05,.02,'改造环境，非原生官方主榜；每条件 27 任务 × 1 rollout，temperature=0。14B/30B 同时改变买卖双方；强硬 Oracle 未完成。',fontsize=10)
fig.subplots_adjust(top=.87,bottom=.17,wspace=.30)
save(fig,'05_agenticpay_results')

fig,axes=plt.subplots(1,2,figsize=(13,5.7),sharey=True)
arms=['z3_full','z3_no_action_signal','z3_frozen_belief','og_narrator_v2']
labels=['完整 Z3','去控制器\n动作反馈项','冻结 posterior\n更新','OG']
for ax,p,title in zip(axes,['neutral','unyielding'],['neutral：表面提升很大','unyielding：提升并不延续']):
    vals=[pilot['metrics'][p][s]['reward'] for s in arms]
    bars=ax.bar(range(4),vals,color=[C['Z3'],C['blue'],C['F3'],C['OG']],width=.65)
    ax.bar_label(bars,fmt='%.3f',padding=4);ax.set_xticks(range(4),labels);ax.set_title(title,pad=12);ax.set_ylim(0,1.07);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
axes[0].set_ylabel('平均收益；每柱仅 4 局')
fig.suptitle('工程 pilot：不能把高分直接归因于“去掉模块”',fontsize=18,y=.98)
fig.text(.06,.025,'只有前 4 个 automotive 商品 × 1 rollout；相同首轮买家消息的卖家回复已不同。此图只展示诊断现象，不作显著性结论。',fontsize=10)
fig.subplots_adjust(top=.83,bottom=.22,wspace=.15)
save(fig,'06_pilot_diagnostic')

fig,ax=canvas('新版主消融：删除清晰的模块接口',
    '设计稿，尚未运行。所有组同样获得公开输入 O；主表统一关闭外部 elicited prior。',figsize=(14,9))
rows=[('Full', ['B','P','G'], '显式建模 → 独立决策 → 公开表达'),
      ('−B', ['无 B','P','G'], '没有显式 belief；P 仍可读取全部公开历史'),
      ('−P', ['B','G joint','动作 + 话术'], '合并决策与表达；不是取消一切决策能力'),
      ('−G', ['B','P','中性固定句'], '同一 Plan；零语言生成调用，无战术模板'),
      ('Direct', ['公开输入 O','G joint','动作 + 话术'], '单次模型直接谈判的共同基线')]
for i,(name,stages,desc) in enumerate(rows):
    y=81-i*17
    ax.text(1,y+5,name,fontsize=15,fontweight='bold',va='center')
    for j,label in enumerate(stages):
        x=15+j*20
        ax.add_patch(FancyBboxPatch((x,y),16,11,boxstyle='round,pad=.5',facecolor=['#e0f0f0','#e8eef7','#f0ebf8'][j],edgecolor='#cbd5e1'))
        ax.text(x+8,y+5.5,label,ha='center',va='center',fontsize=12)
        if j<2:arrow(ax,x+16.8,y+5.5,x+19,y+5.5)
    ax.text(15,y-3,desc,fontsize=10,color='#52647a')
ax.text(75,72,'Z3 还需桥接组',fontsize=14,fontweight='bold')
ax.text(75,53,'B → P_LLM → G\n\n区分“手工控制器换 LLM”\n与“P / G 是否独立”',fontsize=11,linespacing=1.6)
ax.text(75,26,'另做机制 2 × 2',fontsize=14,fontweight='bold')
ax.text(75,9,'在线 / 冻结 belief 更新\n×\n保留 / 移除 posterior 硬边界',fontsize=11,linespacing=1.7)
save(fig,'07_ablation_redesign')

def clean(v):
    if isinstance(v,dict):return {k:clean(x) for k,x in v.items()}
    if isinstance(v,list):return [clean(x) for x in v]
    if isinstance(v,float) and not np.isfinite(v):return None
    return v
data={'simpleenv_v3':{'summary':v3['summary'],'within_v3':v3['within_v3']},
      'simpleenv_baselines':baseline,'agenticpay':{k:v['arms'] for k,v in ap.items()},
      'pilot':pilot['metrics'],'frontier_usage':pilot['usage']}
(OUT/'figure_data.json').write_text(json.dumps(clean(data),ensure_ascii=False,indent=2)+'\n')
(OUT/'figure_sources.json').write_text(json.dumps({'sources':sources,'verification':checks,
    'raw_episodes_checked':sum(c['episodes'] for c in checks),
    'scope':'v3 means/item counts recomputed; CIs retained from original analysis, AP analyses not recomputed; no inference'},ensure_ascii=False,indent=2)+'\n')
print(json.dumps({'figures':7,'raw_episodes_checked':sum(c['episodes'] for c in checks),'output':str(OUT)},ensure_ascii=False))
