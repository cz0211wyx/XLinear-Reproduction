"""Plot the saved delay review. Does not load a trained model."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter


def main():
    root=Path(__file__).resolve().parents[1]/'artifacts/delay_review'
    pairs=pd.read_csv(root/'paired_effects.csv').query('delay==24')
    val=pd.read_csv(root/'val_by_task.csv').set_index(['dataset','H'])
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','Noto Sans CJK SC','SimHei','DejaVu Sans'],
                         'axes.unicode_minus':False, 'font.size':11,'text.color':'#182d42',
                         'xtick.color':'#485e73','ytick.color':'#182d42'})
    fig,(left,right)=plt.subplots(1,2,figsize=(12.0,5.6),gridspec_kw=dict(width_ratios=[1.55,1]))
    fig.subplots_adjust(left=.162,right=.966,top=.76,bottom=.205,wspace=.19)
    fig.text(.033,.918,'XLinear  |  外生变量延迟 24 步时，固定衰减的效果',fontsize=17,weight='bold')
    fig.text(.033,.86,'各行对应一个数据集和预测长度 H。两图均使用常规训练的 3 个随机种子。',fontsize=10.5,color='#48647b')
    names=[]
    for i, (ds,h) in enumerate(val.index):
        names.append(f'{ds}   ·   {h}')
        gains=pairs.query('dataset==@ds and H==@h').MSE_gate_pct.values
        assert len(gains)==3
        for ax in [left,right]:
            if i in (2,3):
                ax.axhspan(i-.5,i+.5,color='#f2f6f8',zorder=-2)
        left.plot([min(gains),max(gains)],[i,i],lw=1.7,color='#a4b7c6')
        left.scatter(gains,[i]*3,s=40,facecolor='white',edgecolor='#547492',lw=1.25,zorder=3)
        left.scatter(gains.mean(),i,s=62,marker='D',color='#087969' if gains.mean()>0 else '#c24d28',zorder=4)
        share=val.loc[(ds,h),'level_share_pct']
        right.barh(i,share,color='#2d6882',height=.47,zorder=1)
        right.text(share+1,i,f'{share:.1f}%',va='center',fontsize=10.5)
    for ax in (left,right):
        ax.set_ylim(5.55,-.55)
        ax.grid(axis='x',color='#dae2e9',lw=.85,zorder=-1)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=6)
    left.set_yticks(range(6),names)
    right.set_yticks([])
    left.set_title('测试集  ·  衰减带来的 MSE 降幅',loc='left',fontsize=12.5,pad=12,weight='bold')
    right.set_title('验证集  ·  均值偏差占总平方误差的比例',loc='left',fontsize=12.5,pad=12,weight='bold')
    left.set_xlim(-.225,.286)
    left.set_xticks([-.2,-.1,0,.1,.2])
    left.xaxis.set_major_formatter(FuncFormatter(lambda v,pos:'0' if v==0 else f'{v:+.1f}%'))
    left.axvline(0,color='#476075',lw=1.15)
    right.set_xlim(0,67)
    right.set_xticks([0,20,40,60],['0','20%','40%','60%'])
    handles=[Line2D([],[],marker=m,color='none',markeredgecolor=c,markerfacecolor=f,markersize=7,label=t)
             for m,c,f,t in [('o','#547492','white','单个种子'),('D','#087969','#087969','平均改善'),
                             ('D','#c24d28','#c24d28','平均退化')]]
    left.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,-.123),frameon=False,ncol=3,
                handletextpad=.25,columnspacing=1.15,fontsize=10)
    fig.text(.65,.071,'均值偏差的占比不等于可实现的降幅。',fontsize=10,color='#48647b')
    fig.savefig(root/'diagnosis.png',dpi=165,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    main()
