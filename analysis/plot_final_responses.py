"""Reproduce final report figures from saved artifacts; no model inference.

Run: .venv-plots/bin/python -m analysis.plot_final_responses
"""
from __future__ import annotations

import csv
import json
import math
import os
import textwrap
from collections import Counter,deque
from pathlib import Path
from importlib.metadata import version

ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'tmp/matplotlib-final'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from src.common import sha256,read_jsonl,write_json,write_csv
from experiments.bertscore.run import aggregate,verify_score_alignment
from experiments.final_test.score import load_inputs

OUT=ROOT/'results/figures/final_response'
PDF=ROOT/'output/pdf/11967-HW12-Ashley-Sah-Problem4-Figures.pdf'
NAMES=['qwen15b/guided_shots1','qwen15b/generalist','qwen15b/tfidf_specialists']
LABELS=['ICL (12 examples)','Generalist LoRA','TF-IDF specialists']
COLORS=['#B76B26','#24699A','#168379']
GROUPS=['orders','delivery','refunds','escalation']
GROUP_LABELS=['Orders','Delivery','Refunds','Human help']


def load():
    provenance={}
    def get(path):
        p=ROOT/path;provenance[path]=sha256(p);return json.loads(p.read_text())
    test=ROOT/'results/responses/test_gpu/v1'
    state,inputs=load_inputs(test)
    scoring=get('results/responses/test_gpu/v1/metrics/bertscore-v1/run.json')
    assert scoring['status']=='complete'
    for name,h in scoring['outputs_sha256'].items():assert sha256(test/'metrics/bertscore-v1'/name)==h,name
    scores={};summaries={};generation={}
    for name in NAMES:
        source=test/'metrics/bertscore-v1'/name/'scores.jsonl'
        values=read_jsonl(source);verify_score_alignment(values,inputs[name]);scores[name]=values
        provenance[str(source.relative_to(ROOT))]=sha256(source)
        source=test/name/'predictions.jsonl';provenance[str(source.relative_to(ROOT))]=sha256(source)
        summaries[name]=aggregate(values)
        generation[name]=get(f'results/responses/test_gpu/v1/{name}/summary.json')
        assert math.isclose(sum(r['generation_seconds'] for r in inputs[name]),generation[name]['generation_seconds'],abs_tol=1e-6)
    train={}
    for group in ['generalist',*GROUPS]:
        prefix='results/responses/generalist/20261209T033945611809Z' if group=='generalist' else 'results/responses/specialists/sequential-v1/'+group
        meta=get(prefix+'/run.json');best=get(prefix+'/best_validation.json')
        path=ROOT/prefix/'training_log.jsonl'
        assert sha256(path)==meta['outputs_sha256']['training_log.jsonl']
        assert sha256(ROOT/prefix/'best_validation.json')==meta['outputs_sha256']['best_validation.json']
        provenance[str(path.relative_to(ROOT))]=sha256(path)
        train[group]={'meta':meta,'best':best,'events':read_jsonl(path)}
    screen=get('reports/examples/problem2_screen_summary.json')
    val=get('reports/examples/validation_reported_scores.json')
    diagnostic=get('reports/examples/routing_reported_scores.json')
    intervals=list(csv.DictReader((test/'metrics/bertscore-v1/paired_differences.csv').open()))
    wrong=[r for r in inputs[NAMES[2]] if r['routing']['selected_specialist']!=r['gold_specialist']]
    assert {r['example_id'] for r in wrong}=={r['example_id'] for r in diagnostic['rows']}
    old={r['example_id']:r['bertscore_f1'] for r in scores[NAMES[2]]}
    for row in diagnostic['rows']:assert abs(old[row['example_id']]-row['original_f1'])<1e-6
    return {'state':state,'inputs':inputs,'scores':scores,'summaries':summaries,'generation':generation,
        'train':train,'screen':screen,'validation':val,'diagnostic':diagnostic,'intervals':intervals,'provenance':provenance}


def save(fig,name,title,note,pages,top=.91):
    fig.suptitle(title,fontsize=14,fontweight='bold',y=.985)
    fig.tight_layout(rect=(0,.105,1,top),pad=1.3)
    fig.text(.02,.025,textwrap.fill(note,width=140),ha='left',va='bottom',fontsize=8,color='#394653')
    fig.text(.98,.008,'Ashley Sah | HW12',ha='right',fontsize=7,color='#66717B')
    for ext in ['png','pdf','svg']:
        fig.savefig(OUT/(name+'.'+ext),dpi=220,bbox_inches='tight')
    pages.savefig(fig)
    plt.close(fig)


def screen_plot(data,pages):
    fig,ax=plt.subplots(figsize=(9,5))
    records={r['condition']:r for r in data['screen']['conditions']}
    for model,color in [('qwen05b','#B76B26'),('qwen15b','#24699A')]:
        for variant,style,marker in [('plain','--','o'),('guided','-','s')]:
            values=[records[f'{model}/{variant}_shots{shot}']['bertscore_f1'] for shot in [0,1]]
            ax.plot([0,1],values,style,marker=marker,color=color,label=f"{'0.5B' if model=='qwen05b' else '1.5B'} / {variant}")
    ax.scatter([1],[records['qwen15b/guided_shots1']['bertscore_f1']],s=140,facecolors='none',edgecolors='#142E42',zorder=6)
    ax.set(xticks=[0,1],xticklabels=['No training examples','12 fixed training examples'],ylabel='Mean BERTScore F1',ylim=(.83,.90),xlim=(-.12,1.12))
    ax.legend(loc='upper left',ncol=2,fontsize=9);ax.grid(axis='y',alpha=.22)
    save(fig,'01_icl_prompt_comparison','ICL prompt development: 24 validation messages',
        'Eight settings; two messages per intent. BERTScores are from the supplied EC2 summary. The circled setting is the chosen 1.5B guided baseline; the highest point is 0.5B/plain.',pages)


def training_plot(data,pages):
    fig,axes=plt.subplots(2,3,figsize=(11,7),sharex=True,sharey=True)
    groups=['generalist',*GROUPS];labels=['Generalist',*GROUP_LABELS]
    for ax,group,label,color in zip(axes.flat,groups,labels,['#24699A','#168379','#9867AB','#B76B26','#7B7985']):
        item=data['train'][group];n=item['meta']['example_counts']['train'];steps=math.ceil(n/16)
        events=[r for r in item['events'] if r['event']=='train'];validation=[r for r in item['events'] if r['event']=='validation']
        x=np.array([r['optimizer_step']/steps for r in events]);raw=np.array([r['response_nll'] for r in events])
        window=deque(maxlen=25);smooth=[];previous=0
        for event in events:
            tokens=event['response_tokens_seen']-previous;previous=event['response_tokens_seen']
            window.append((event['response_nll']*tokens,tokens));smooth.append(sum(v for v,t in window)/sum(t for v,t in window))
        ax.plot(x,raw,color=color,alpha=.22,lw=.65,label='Training updates')
        ax.plot(x,smooth,color=color,lw=1.6,label='Training: 25-update average')
        vx=[r['optimizer_step']/steps for r in validation];vy=[r['response_nll'] for r in validation]
        ax.plot(vx,vy,'o--',color='#B74645',lw=1.2,markersize=4,label='Validation after each epoch')
        best=item['best'];ax.scatter([best['optimizer_step']/steps],[best['response_nll']],marker='*',s=145,color='#F0B635',edgecolors='#473516',zorder=6,label='Selected checkpoint')
        ax.set_title(f'{label} (train n={n:,})',fontsize=10)
        ax.set(yscale='log',ylim=(.008,4),xlim=(0,3.05),xticks=[0,1,2,3]);ax.grid(alpha=.16)
    axes[1,2].axis('off');handles,labels_=axes[0,0].get_legend_handles_labels()
    axes[1,2].legend(handles,labels_,loc='upper left',fontsize=9,frameon=False)
    axes[1,2].text(0,.55,'All models: 3 epochs, seed 42.\nHuman help selects epoch 2.\nOther models select epoch 3.\n\nValidation subsets differ by model;\ncompare curves within each panel.',va='top',fontsize=9,transform=axes[1,2].transAxes)
    fig.supxlabel('Passes through each model\'s training data (epochs)',y=.10,fontsize=10)
    fig.supylabel('Reply-token loss (log scale)',x=.006,fontsize=10)
    save(fig,'02_training_curves','Training and validation loss for all five adapters',
        'Training averages are weighted by scored reply tokens. Faint lines show individual updates. Validation uses each model\'s own partition; these losses do not measure free-generated answer accuracy.',pages)


def quality_plot(data,pages):
    fig,axes=plt.subplots(1,2,figsize=(10,5),sharey=True)
    for ax,key,title in zip(axes,['mean_f1','intent_macro_f1'],['Average over messages','Equal-weight average over 12 intents']):
        for i,name in enumerate(NAMES):
            v=data['validation']['systems'][name][key];t=data['summaries'][name][key]
            ax.plot([v,t],[i-.06,i+.06],color='#9CA7AF',lw=1)
            ax.scatter([v],[i-.06],s=50,facecolors='white',edgecolors='#B76B26',label='Validation (1,019)' if i==0 else None,zorder=3)
            ax.scatter([t],[i+.06],s=45,color='#24699A',label='Test (1,020)' if i==0 else None,zorder=3)
            ax.annotate(f'{v:.6f}',(v,i-.06),xytext=(0,9),textcoords='offset points',ha='center',fontsize=8,color='#94521B')
            ax.annotate(f'{t:.6f}',(t,i+.06),xytext=(0,-15),textcoords='offset points',ha='center',fontsize=8,color='#175A88')
        ax.set(title=title,xlabel='BERTScore F1',yticks=range(3),yticklabels=LABELS,xlim=(.85,1.005),ylim=(2.5,-.5))
        ax.grid(axis='x',alpha=.2)
    axes[1].legend(loc='lower left',fontsize=9)
    save(fig,'03_validation_test_quality','Response similarity on validation and held-out test',
        'Validation values: supplied EC2 aggregate table (six decimals). Test values: verified per-example scores. BERTScore measures reference similarity, not factual accuracy. Points, not zero-based bars.',pages)


def interval_plot(data,pages):
    fig,axes=plt.subplots(1,2,figsize=(10,5),gridspec_kw={'width_ratios':[1.45,1]})
    labels=['Generalist − ICL','Specialists − ICL','Specialists − generalist']
    for ax,indices in [(axes[0],range(3)),(axes[1],[2])]:
        for j,i in enumerate(indices):
            row=data['intervals'][i]
            for off,prefix,color,lab in [(-.09,'mean_f1','#24699A','Mean F1'),(.09,'intent_macro_f1','#B76B26','Per-intent mean F1')]:
                value=float(row[prefix+'_difference']);lo=float(row[prefix+'_ci_low']);hi=float(row[prefix+'_ci_high'])
                ax.errorbar(value,j+off,xerr=[[value-lo],[hi-value]],fmt='o',capsize=4,color=color,label=lab if j==0 else None)
        ax.axvline(0,color='#687785',ls='--',lw=1);ax.grid(axis='x',alpha=.2)
        ax.set(yticks=range(len(list(indices))),yticklabels=[labels[i] for i in indices],xlabel='BERTScore F1 difference')
        ax.invert_yaxis()
    axes[0].set_xlim(-.006,.12);axes[0].set_title('All three paired comparisons')
    axes[1].set(xlim=(-.001,.0032),ylim=(.6,-.6),yticklabels=['Specialists\n− generalist']);axes[1].set_title('Small difference: enlarged scale')
    axes[0].legend(loc='lower right',fontsize=9)
    save(fig,'04_paired_confidence_intervals','Held-out test: uncertainty in paired score differences',
        '95% percentile intervals from 2,000 paired resamples of duplicate groups, seed 42. The specialization interval includes zero. Panels use different horizontal scales. One training seed; no human quality claim.',pages)


def intent_plot(data,pages):
    intents=sorted(data['summaries'][NAMES[0]]['by_intent'])
    fig,axes=plt.subplots(1,2,figsize=(11,7),sharey=True,gridspec_kw={'width_ratios':[1.35,1]})
    y=np.arange(len(intents))
    for k,(name,label,color) in enumerate(zip(NAMES,LABELS,COLORS)):
        values=[data['summaries'][name]['by_intent'][x]['mean_f1'] for x in intents]
        axes[0].scatter(values,y+(k-1)*.14,s=32,color=color,label=label)
    names=[x.replace('_',' ')+f" (n={data['summaries'][NAMES[0]]['by_intent'][x]['examples']})" for x in intents]
    axes[0].set(yticks=y,yticklabels=names,xlim=(.84,1.005),xlabel='Mean BERTScore F1',title='Each system on the same messages')
    axes[0].invert_yaxis()
    handles,legend_labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,legend_labels,loc='upper center',bbox_to_anchor=(.59,.93),ncol=3,fontsize=9,frameon=False)
    differences=[data['summaries'][NAMES[2]]['by_intent'][x]['mean_f1']-data['summaries'][NAMES[1]]['by_intent'][x]['mean_f1'] for x in intents]
    axes[1].barh(y,differences,color=['#168379' if v>=0 else '#B76B26' for v in differences],height=.52)
    for yi,v in zip(y,differences):axes[1].annotate(f'{v:+.4f}',(v,yi),xytext=(4 if v>=0 else -4,0),textcoords='offset points',va='center',ha='left' if v>=0 else 'right',fontsize=8)
    axes[1].axvline(0,color='#65727D',lw=.9);axes[1].set(xlim=(-.010,.024),xticks=[-.01,0,.01,.02],xlabel='Specialists − generalist F1',title='Where specialization helps or hurts')
    for ax in axes:ax.grid(axis='x',alpha=.18)
    save(fig,'05_test_scores_by_intent','Held-out test response similarity by request type',
        'Point estimates from verified per-example scores; per-intent differences are exploratory and have no separate intervals here. Requesting a refund shows the largest specialization gain. F1 is not factual accuracy.',pages,top=.85)


def routing_plot(data,pages):
    rows=data['inputs'][NAMES[2]];cm=np.zeros((4,4),dtype=int)
    for r in rows:cm[GROUPS.index(r['gold_specialist']),GROUPS.index(r['routing']['selected_specialist'])]+=1
    fig,axes=plt.subplots(1,2,figsize=(9,5),gridspec_kw={'width_ratios':[1.4,1]})
    axes[0].imshow(cm,cmap='Blues',vmin=0,vmax=cm.max())
    for i in range(4):
        for j in range(4):axes[0].text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=12,color='white' if cm[i,j]>cm.max()/2 else '#A52D2D' if i!=j and cm[i,j] else '#233440')
    axes[0].set(xticks=range(4),xticklabels=GROUP_LABELS,yticks=range(4),yticklabels=GROUP_LABELS,xlabel='Selected specialist',ylabel='Correct specialist')
    axes[0].tick_params(axis='x',labelrotation=20)
    axes[1].axis('off')
    correct=sum(r['routing']['predicted_intent']==r['gold_intent'] for r in rows)
    wrong_group=sum(r['routing']['selected_specialist']!=r['gold_specialist'] for r in rows)
    same_group=len(rows)-correct-wrong_group
    for y,count,label in zip([.83,.53,.23],[correct,same_group,wrong_group],['Correct intent','Wrong intent, correct specialist','Wrong specialist']):
        axes[1].text(.02,y,f'{count:,} / {len(rows):,} ({count/len(rows):.2%})',fontsize=13,fontweight='bold',transform=axes[1].transAxes)
        axes[1].text(.02,y-.09,label,fontsize=10,transform=axes[1].transAxes)
    save(fig,'06_test_routing','TF-IDF routing on the held-out test set',
        'Original customer message only; no gold label or evidence used as router features. Eight wrong intents produce only three wrong specialists. All three wrong-group cases should use delivery.',pages)
    return cm


def correction_plot(data,pages):
    rows=data['diagnostic']['rows'];fig,ax=plt.subplots(figsize=(9,5))
    for i,row in enumerate(rows):
        a,b=row['original_f1'],row['corrected_f1'];ax.plot([a,b],[i,i],color='#8C9DA9',lw=1.8)
        ax.scatter([a],[i],color='#B76B26',s=60,label='Originally selected specialist' if i==0 else None,zorder=3)
        ax.scatter([b],[i],color='#168379',marker='s',s=55,label='Correct delivery specialist' if i==0 else None,zorder=3)
        ax.text((a+b)/2,i-.16,f'{row["reported_difference"]:+.6f}',ha='center',fontsize=10)
    ax.set(yticks=range(3),yticklabels=[r['example_id']+'\n'+r['original_specialist']+' → delivery' for r in rows],xlabel='BERTScore F1',xlim=(.84,1.003),ylim=(2.5,-.55))
    ax.legend(loc='lower left',fontsize=9);ax.grid(axis='x',alpha=.2)
    save(fig,'07_routing_correction','Correcting the specialist on the three misrouted messages',
        'Post-test diagnostic; original test results are unchanged. Corrected values are rounded scores from the supplied EC2 table; original values match saved scores. Only 3/1,020 messages changed; overall F1 gain is about 0.00027.',pages)


def compute_plot(data,pages):
    train=data['train']
    hours=[0,train['generalist']['meta']['total_recorded_session_seconds']/3600,
        sum(train[g]['meta']['total_recorded_session_seconds'] for g in GROUPS)/3600]
    seconds=[data['generation'][name]['generation_seconds']/1020 for name in NAMES]
    fig,axes=plt.subplots(1,2,figsize=(10,5))
    for ax,values,label,title in [(axes[0],hours,'Recorded GPU-instance hours','One-time adapter training'),
        (axes[1],seconds,'Mean seconds per reply','Test generation on the same A10G')]:
        ax.barh(range(3),values,color=COLORS,height=.5)
        for i,v in enumerate(values):ax.text(v+.05,i,f'{v:.2f}' if v else 'No adapter training',va='center',fontsize=10)
        ax.set(yticks=range(3),yticklabels=LABELS,xlabel=label,title=title,xlim=(0,max(values)*1.27),ylim=(2.6,-.6));ax.grid(axis='x',alpha=.18)
    save(fig,'08_training_and_generation_time','Measured compute for the implemented systems',
        'Training includes loading, optimization, validation and saving. Generation seconds cover CUDA-timed prefill/decoding only, excluding loading, routing and reference scoring. Specialists are grouped offline; these are not production end-to-end latency or dollar-cost estimates.',pages)
    return hours,seconds


def compact_test_plot(data,pages):
    fig,ax=plt.subplots(figsize=(6.7,2.5))
    for i,(name,color) in enumerate(zip(NAMES,COLORS)):
        value=data['summaries'][name]['mean_f1']
        ax.scatter([value],[i],s=36,color=color,zorder=3)
        ax.annotate(f'{value:.6f}',(value,i),xytext=(5,0),textcoords='offset points',va='center',fontsize=9)
    ax.set(yticks=range(3),yticklabels=LABELS,xlim=(.855,1.008),ylim=(2.4,-.4),xticks=[.86,.90,.94,.98,1.00])
    ax.grid(axis='x',alpha=.2)
    save(fig,'09_test_scores_report','Held-out test: mean BERTScore F1',
        '1,020 paired test messages. Reference similarity, not factual accuracy.',pages)


def main():
    OUT.mkdir(parents=True,exist_ok=True);PDF.parent.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,
        'axes.titleweight':'semibold','pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','axes.axisbelow':True})
    data=load()
    with PdfPages(PDF,metadata={'Title':'Homework 12: Problem 4 Figures','Author':'Ashley Sah'}) as pages:
        screen_plot(data,pages);training_plot(data,pages);quality_plot(data,pages);interval_plot(data,pages)
        intent_plot(data,pages);cm=routing_plot(data,pages);correction_plot(data,pages);hours,seconds=compute_plot(data,pages)
        compact_test_plot(data,pages)
    rows=[]
    for i,name in enumerate(NAMES):
        predictions=data['inputs'][name]
        rows.append({'system':name,'test_examples':1020,'validation_mean_f1_reported':data['validation']['systems'][name]['mean_f1'],
            'validation_intent_macro_f1_reported':data['validation']['systems'][name]['intent_macro_f1'],
            **{k:v for k,v in data['summaries'][name].items() if k!='by_intent'},
            'test_reference_nll':data['generation'][name]['reference_nll'],'test_reference_ppl':data['generation'][name]['reference_ppl'],
            'test_generation_seconds':data['generation'][name]['generation_seconds'],'mean_generation_seconds':seconds[i],
            'median_generation_seconds':float(np.median([r['generation_seconds'] for r in predictions])),
            'p95_generation_seconds':float(np.percentile([r['generation_seconds'] for r in predictions],95)),
            'mean_prompt_tokens':float(np.mean([r['prompt_tokens'] for r in predictions])),
            'mean_generated_tokens':float(np.mean([r['generated_tokens'] for r in predictions])),
            'length_limited':data['generation'][name]['length_limited'],'training_instance_hours':hours[i]})
    write_csv(OUT/'system_summary.csv',rows,list(rows[0]))
    write_csv(OUT/'routing_confusion.csv',[{'correct_specialist':GROUPS[i],**dict(zip(GROUPS,cm[i].tolist()))} for i in range(4)],['correct_specialist',*GROUPS])
    write_json(OUT/'manifest.json',{'script_sha256':sha256(Path(__file__)),'source_files_sha256':data['provenance'],
        'packages':{p:version(p) for p in ['numpy','matplotlib','Pillow']},'model_inference_performed':False,
        'test_metric_artifacts_verified':True,'training_logs_verified':True,
        'summary_only_sources':['ICL screen BERTScores','full-validation BERTScores','corrected-routing BERTScores'],
        'human_review':'not performed','dollar_price':'not verified; hours and seconds reported instead',
        'figures':sorted(p.name for p in OUT.glob('*.pdf')),'booklet':str(PDF.relative_to(ROOT)),
        'outputs_sha256':{p.name:sha256(p) for p in OUT.iterdir() if p.is_file() and p.name!='manifest.json'}})
    print(json.dumps({'figures':9,'booklet':str(PDF),'output_dir':str(OUT),'test_examples':1020},indent=2))


if __name__=='__main__':main()
