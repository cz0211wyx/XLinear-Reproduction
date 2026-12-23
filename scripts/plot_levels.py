"""Draw a compact comparison from the audited scores only."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D

OUT=Path(__file__).resolve().parents[1]/'artifacts/level_experiments'


def main():
    macro=pd.read_csv(OUT/'summary.csv').query("delay==24").set_index(['scope','arm'])
    table=pd.read_csv(OUT/'tasks.csv').query("delay==24 and arm=='week_target' and H in [96,336]")
    table=table.set_index(['scope','dataset','H'])
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','Noto Sans CJK SC','SimHei','DejaVu Sans'],
                         'axes.unicode_minus':False,'font.size':11,'text.color':'#152d40'})
    fig=plt.figure(figsize=(13.5,7.5),facecolor='white')
    fig.text(.035,.922,'XLinear   /   延迟 24 步时，哪些校正能降低预测误差？',fontsize=19,weight='bold')
    fig.text(.035,.865,'指标为相对同一冻结主干的 MSE 降幅，正数表示改善。每个数据集与预测长度组合等权。',color='#456076',fontsize=11)
    fig.text(.035,.765,'开发段与预留段的表现',fontsize=14,weight='bold')
    ax=fig.add_axes([.183,.208,.316,.48])
    names=[('age','显式迟报时长'),('blend','等权组合'),('support_zero','回退到原预测'),('week_target','周均值校正')]
    ax.set_ylim(3.55,-.55)
    ax.set_xlim(-2.8,7.6)
    ax.axvline(0,color='#7c8c99',lw=1)
    ax.set_yticks(range(4),[r[1] for r in names])
    ax.set_xticks([-2,0,2,4,6],['−2%','0','+2%','+4%','+6%'])
    ax.grid(axis='x',color='#dae2e9',lw=.75)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=6,colors='#1c354a')
    colors=['#2f65a2','#b7551f']
    for i,(code,_) in enumerate(names):
        for j,stage in enumerate(['development','confirmation']):
            val=macro.loc[(stage,code),'gain_pct']
            y=i+(.127 if j else -.127)
            ax.barh(y,val,height=.185,color=colors[j],zorder=3)
            ax.text(val+(.13 if val>=0 else -.13),y,f'{val:+.2f}%',va='center',
                    ha='left' if val>=0 else 'right',fontsize=10,weight='bold',color=colors[j])
    ax.legend(handles=[Line2D([],[],lw=6,color=c,label=l) for c,l in zip(colors,['开发段 6 个任务','ETT 预留段 4 个任务'])],
              loc='upper center',bbox_to_anchor=(.43,1.15),ncol=2,fontsize=10,frameon=False,handlelength=1.25)
    fig.text(.555,.765,'周均值校正的逐任务结果',fontsize=14,weight='bold')
    bx=fig.add_axes([.555,.177,.415,.547])
    bx.set(xlim=(0,1),ylim=(10.7,-1))
    bx.axis('off')
    for x,label in zip([.0,.204,.640,.880],['评估阶段','数据集','预测 96 步','预测 336 步']):
        bx.text(x,-.48,label,ha='left' if x<.5 else 'center',va='center',weight='bold',fontsize=10.5)
    groups=[('development','开发段',['DO425012','ETTh1','Weather']),
            ('confirmation','预留段',['ETTh1','ETTh2']),
            ('transfer','迁移复核',['DO409215','ETTm1','ETTm2']),
            ('weekly','补充对照',['Electricity','Traffic'])]
    y=0
    for stage,name,ds in groups:
        bx.plot([0,1],[y,y],lw=1,color='#ccd8e2')
        bx.text(0,y+.5,name,va='center',color='#486077')
        for dataset in ds:
            bx.text(.204,y+.5,dataset,va='center')
            for x,h in [(.64,96),(.88,336)]:
                v=table.loc[(stage,dataset,h),'gain_pct']
                c='#086156' if v>=0 else '#a73c1d'
                bx.add_patch(Rectangle((x-.114,y+.055),.228,.89,
                                       fc=c,alpha=min(.39,.08+.036*abs(v)),ec='none'))
                bx.text(x,y+.5,f'{v:+.3f}%',ha='center',va='center',color=c,fontsize=10.3,weight='bold')
            y+=1
    fig.text(.035,.110,'预留段和开发段的数据集不同。周均值校正使用额外的目标历史，属于探索性对照。',fontsize=10,color='#486077')
    fig.text(.035,.062,'前两个阶段每任务 3 个种子，后两个阶段每任务 1 个种子。ETT 两种频率覆盖相同站点与时段。',fontsize=10,color='#486077')
    fig.savefig(OUT/'levels.png',dpi=150,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    main()
