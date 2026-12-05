from pathlib import Path
import json,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
HERE=Path(__file__).resolve().parent;d=json.loads((HERE/'analysis.json').read_text());OUT=HERE/'assets'
FONT=FontProperties(fname='/tmp/bpg-NotoSansCJKsc-Regular.otf');plt.rcParams.update({'font.family':FONT.get_name(),'axes.unicode_minus':False,'figure.dpi':150,'savefig.dpi':180,'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
from matplotlib import font_manager
font_manager.fontManager.addfont('/tmp/bpg-NotoSansCJKsc-Regular.otf')
A=d['arms'];lookup={(r['model'],r['persona'],r['arm']):r for r in d['summaries']}
labels=['RLVR 原提示','Direct','CoT','OG 适配','Boulware','OS5','A1: .3 / .5','A2: .3 / 1','A3: .3 / 2','A4: .5 / .5','A5: .5 / 1','A6: .5 / 2','B1: 固定候选','B2: LLM 候选','B3: 混合候选','B4: 语义变化','B5: H6+还价价值','B6: 冻结响应']
def save(name):
 plt.savefig(OUT/(name+'.png'),bbox_inches='tight',facecolor='white');plt.savefig(OUT/(name+'.pdf'),bbox_inches='tight');plt.close()
fig,ax=plt.subplots(figsize=(9.5,8));vals=np.array([[lookup[m,p,a]['reward'] for m in ['buyer','buyer30'] for p in ['neutral','unyielding']] for a in A]);im=ax.imshow(vals,cmap='RdYlBu',vmin=-.35,vmax=.65,aspect='auto');ax.set_xticks(range(4),['9B · 中立','9B · 强硬','30B · 中立','30B · 强硬']);ax.set_yticks(range(18),labels)
for i in range(18):
 for j in range(4):ax.text(j,i,f'{vals[i,j]:.3f}',ha='center',va='center',fontsize=9,color='#15263e')
for n in [5.5,11.5]:ax.axhline(n,color='white',lw=2)
fig.colorbar(im,ax=ax,fraction=.03,pad=.03,label='平均 Reward');ax.set_title('Dev16：18 个方法 × 2 模型 × 2 卖家性格\n每格 16 件商品、每件 1 次 rollout',pad=15);save('01_reward_matrix')
fig,axes=plt.subplots(1,2,figsize=(11,4.5));u=np.linspace(0,1,101)
for x in [.3,.5]:
 for beta in [.5,1,2]:axes[0].plot(u,x+(1-x)*u**beta,label=f'x0={x}, β={beta}',lw=2,linestyle='-' if x==.3 else '--')
axes[0].set(xlabel='谈判进度 u',ylabel='计划报价 / 买方预算',title='A：报价骨架');axes[0].legend(fontsize=8,ncol=2);axes[0].grid(alpha=.18)
pos=np.arange(6);axes[1].bar(pos-.18,[lookup['buyer','all',a]['reward'] for a in A[6:12]],.36,label='9B',color='#2865c7');axes[1].bar(pos+.18,[lookup['buyer30','all',a]['reward'] for a in A[6:12]],.36,label='30B',color='#169b9c');axes[1].set_xticks(pos,[f'A{i+1}' for i in pos]);axes[1].set(ylabel='两种性格等权平均 Reward',title='A：六种参数的开发集结果');axes[1].legend();axes[1].grid(axis='y',alpha=.18);fig.tight_layout();save('02_a_curves')
fig,axes=plt.subplots(2,2,figsize=(11,7.5),sharey=True)
for i,m in enumerate(['buyer','buyer30']):
 for j,p in enumerate(['neutral','unyielding']):
  r=lookup[m,p,'b_bank'];ax=axes[i,j];pos=np.arange(4)
  ax.bar(pos-.18,100*np.array(r['predicted_response']),.36,color='#2865c7',label='行动前预测');ax.bar(pos+.18,100*np.array(r['observed_response']),.36,color='#e69e3d',label='实际监管后响应')
  ax.set_xticks(pos,['接受','还价','拒绝','退出']);ax.set_title(f'{"9B" if m=="buyer" else "30B"} · {"中立" if p=="neutral" else "强硬"}，N={r["prediction_n"]} 次报价');ax.set_ylim(0,100);ax.set_ylabel('概率 / 频率（%）');ax.grid(axis='y',alpha=.18)
axes[0,0].legend(fontsize=8);fig.suptitle('B1：已执行报价上的响应预测诊断（非候选反事实评测）',y=1.01);fig.tight_layout();save('03_b_calibration')
selected=[('a_x3_b10','og_rlvr_shared','A2 − OG'),('a_x3_b5','og_rlvr_shared','A1 − OG'),('b_bank_h6','b_bank','B5 − B1'),('b_bank','b_bank_frozen','B1 − B6'),('b_llm','b_bank','B2 − B1'),('b_bank_delta','b_bank','B4 − B1')]
fig,axes=plt.subplots(1,2,figsize=(10.5,4.5),sharey=True)
for ax,m in zip(axes,['buyer','buyer30']):
 for i,(a,b,label) in enumerate(selected):
  r=next(r for r in d['comparisons'] if r['model']==m and r['persona']=='all' and r['a']==a and r['b']==b);ax.errorbar(r['delta'],i,xerr=[[r['delta']-r['ci'][0]],[r['ci'][1]-r['delta']]],fmt='o',color='#245de5',capsize=4)
 ax.axvline(0,color='#8593a5',lw=1);ax.set_title('9B' if m=='buyer' else '30B');ax.set_xlabel('Reward 差及 95% bootstrap 区间');ax.set_yticks(range(len(selected)),[r[2] for r in selected]);ax.grid(axis='x',alpha=.2)
axes[0].invert_yaxis();fig.tight_layout();save('04_paired_intervals')
fig,axes=plt.subplots(1,2,figsize=(10.5,4.3))
for m,col in [('buyer','#2865c7'),('buyer30','#169b9c')]:
 rr=[lookup[m,'all',a] for a in ['b_bank','b_llm','b_hybrid','b_bank_delta','b_bank_h6','b_bank_frozen']];pos=np.arange(6)+(-.18 if m=='buyer' else .18);axes[0].bar(pos,[r['calls_per_ep'] for r in rr],.36,color=col,label='9B' if m=='buyer' else '30B')
axes[0].set_xticks(range(6),['B1','B2','B3','B4','B5','B6']);axes[0].set(ylabel='逻辑模型调用 / 对局',title='候选提议和语义读取的额外开销');axes[0].legend()
for i,m in enumerate(['buyer','buyer30']):
 rr=[lookup[m,'all',a] for a in A if a.startswith(('a_','b_')) or a in ['og_rlvr_shared','boulware_rlvr_shared']];n=sum(r['buyer_turns'] for r in rr);k=sum(r['narrator_fallbacks'] for r in rr);axes[1].bar(i,100*k/n,color=['#2865c7','#169b9c'][i]);axes[1].text(i,100*k/n+1,f'{k}/{n}\n{100*k/n:.1f}%',ha='center')
axes[1].set_xticks([0,1],['9B','30B']);axes[1].set(ylabel='话术回退回合占比（%）',title='共享 Narrator 的模型差异',ylim=(0,65));fig.tight_layout();save('05_cost_and_fallback')
print('Generated five figures')
