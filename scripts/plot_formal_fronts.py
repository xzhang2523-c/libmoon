"""Show every final population from the complete synthetic grid; no seed selection."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from scripts.formal_metrics import reference_front
from scripts.formal_problems import independent_objectives

ROOT=Path(__file__).resolve().parents[1]
METHODS=['ls','tche','mgda','epo','pmgda','nsga2']
LABELS=['LS','Tche','MGDA','EPO','PMGDA','NSGA-II']
COLORS=['#0072B2','#009E73','#D55E00','#CC79A7','#E69F00','#56B4E9']


def render(output):
    base=ROOT/'benchmarks/formal-synthetic-evaluation'
    protocol=json.loads((base/'protocol.json').read_text())
    tasks=protocol['plan']['synthetic']['evaluation_tasks']
    seeds=protocol['plan']['synthetic']['evaluation_seeds']
    data={};sources={}
    for path in sorted((base/'runs').glob('*/result.json')):
        record=json.loads(path.read_text());key=(record['task'],record['method'],record['seed'])
        if key in data or record['status']!='completed':raise ValueError('Complete unique trial required')
        array_path=path.parent/'arrays.npz';raw=array_path.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=record['artifacts']['arrays.npz']:raise ValueError('Raw array identity differs')
        task=next(t for t in tasks if t['id']==record['task'])
        with np.load(array_path,allow_pickle=False) as arrays:
            points=arrays['y'].copy()
            np.testing.assert_allclose(points,independent_objectives(task,arrays['x']),rtol=1e-10,atol=1e-10)
        if points.shape!=(16,2) or not np.isfinite(points).all():raise ValueError('Complete final populations required')
        data[key]=points
        sources[path.relative_to(ROOT).as_posix()]=hashlib.sha256(path.read_bytes()).hexdigest()
        sources[array_path.relative_to(ROOT).as_posix()]=hashlib.sha256(raw).hexdigest()
    if set(data)!={(t['id'],m,s) for t in tasks for m in METHODS for s in seeds}:raise ValueError('Full grid required')
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,
                         'pdf.fonttype':42,'savefig.facecolor':'white'})
    fig,axes=plt.subplots(len(tasks),6,figsize=(15,10),sharex='row',sharey='row')
    panel_info=[]
    for row,task in enumerate(tasks):
        front=reference_front(task['name'],501)
        all_points=np.concatenate([data[task['id'],m,s] for m in METHODS for s in seeds])
        maximum=np.maximum(all_points.max(0),front.max(0))*1.05
        for col,(method,label,color) in enumerate(zip(METHODS,LABELS,COLORS)):
            ax=axes[row,col];points=np.concatenate([data[task['id'],method,s] for s in seeds])
            ax.plot(front[:,0],front[:,1],color='#333333',linestyle='--',linewidth=1,zorder=1)
            ax.scatter(points[:,0],points[:,1],s=13,color=color,alpha=.48,edgecolors='none',zorder=2)
            unique=len(np.unique(points,axis=0))
            ax.text(.5,1.025,f'{len(points)} endpoints / {unique} distinct',transform=ax.transAxes,ha='center',fontsize=8)
            ax.set_xlim(-.03,maximum[0]);ax.set_ylim(-.03*maximum[1],maximum[1])
            ax.grid(alpha=.18);ax.set_axisbelow(True)
            if row==0:ax.set_title(label,fontweight='bold',color=color,pad=25)
            if col==0:ax.set_ylabel(f'{task["name"]}\n$f_2$')
            ax.set_xlabel('$f_1$')
            panel_info.append(dict(task=task['id'],method=method,endpoints=len(points),distinct_endpoints=unique,
                                   seeds=seeds,all_endpoints_shown=True))
    fig.suptitle('Final solution sets: all 10 evaluation seeds, all 16 solutions per run',fontsize=15,y=.98)
    fig.text(.5,.015,'Dashed: analytic Pareto front. Identical axis limits within each problem. All endpoints retained, including dominated points.\nPooling is for display only; quality statistics use each seed separately.',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.065,1,.955))
    fig.savefig(output/'all-final-fronts.png',dpi=160);fig.savefig(output/'all-final-fronts.pdf');plt.close(fig)
    task=next(t for t in tasks if t['name']=='ZDT1');front=reference_front('ZDT1',501)
    zoom,axes=plt.subplots(1,6,figsize=(15,3.5),sharex=True,sharey=True)
    for ax,method,label,color in zip(axes,METHODS,LABELS,COLORS):
        points=np.concatenate([data[task['id'],method,s] for s in seeds])
        outside=int(np.any((points<-.03)|(points>1.1),axis=1).sum())
        ax.plot(front[:,0],front[:,1],'--',color='#333333',linewidth=1)
        ax.scatter(points[:,0],points[:,1],s=14,color=color,alpha=.5,edgecolors='none')
        ax.set(xlim=(-.03,1.1),ylim=(-.03,1.1),xlabel='$f_1$',title=label)
        ax.text(.03,.95,f'{outside}/160 outside view',transform=ax.transAxes,va='top',fontsize=8)
        ax.grid(alpha=.18)
    axes[0].set_ylabel('$f_2$')
    zoom.suptitle('ZDT1 close-up: same raw endpoints; off-screen counts explicitly shown',fontsize=13)
    zoom.tight_layout(rect=(0,0,1,.92));zoom.savefig(output/'zdt1-closeup.png',dpi=160);zoom.savefig(output/'zdt1-closeup.pdf');plt.close(zoom)
    evidence=dict(runs=len(data),endpoints=sum(len(p) for p in data.values()),panel_info=panel_info,
                  sources_sha256=sources,plot_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  interpretation='All final populations across seeds; not a best seed, averaged front, or a single pooled quality evaluation.')
    (output/'evidence.json').write_text(json.dumps(evidence,indent=2)+'\n',encoding='utf-8')
    print(f'Plotted {len(data)} runs / {evidence["endpoints"]} verified final endpoints: {output}')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'reports/formal-synthetic-fronts')
    render(parser.parse_args().output)
