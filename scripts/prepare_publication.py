"""Curate local experiment evidence and regenerate six portfolio figures."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import re
import tempfile
import shutil

import pandas as pd

ENGINES = ('pandas', 'dask', 'spark')
COLORS = {'pandas':'#526477', 'dask':'#C47C16', 'spark':'#087E83'}
QUERIES = ('q1_total','q2_region','q3_grouped','q4_high_usage')
KNOWN = {
    'collection_scaling':'results/data_scaling/20261204T010031_622734Z',
    'collection_10x_failure':'results/data_scaling/20261204T011249_330486Z',
    'parquet_main':'results/parquet_output/20261204T022921_234116Z',
    'parquet_pandas_5x_repeat':'results/parquet_output/20261204T024313_947625Z',
    'parquet_20x_smoke':'results/parquet_output/20261204T031343_486399Z',
    'parquet_20x_dask_adjusted':'results/parquet_output/20261204T031819_294674Z',
    'parquet_20x_pandas_spark':'results/parquet_output/20261204T032139_271225Z',
}
META_KEYS = set('scales engine_order seed cores dask_memory_limit spark_driver_memory shuffle_partitions warmups timed_runs runs sample_interval sample_interval_seconds validation_batch_size python platform visible_cpus system_ram_bytes versions timing_scope memory_scope output_layout cache_policy duckdb_version threads region high_usage_threshold_kwh queries timing cache aggregate_validation compaction caveat settings upstream_run upstream'.split())
SETTINGS_KEYS = set('scale scales engine cores dask_memory_limit spark_driver_memory shuffle_partitions duckdb_threads duckdb_memory_limit compact row_group_size batch_size region threshold sample_interval threads warmups runs compaction_runs seed'.split())
PIPE_KEYS = set('status started_utc completed_utc settings engine_settings scale expected_bills input_rows versions python platform timings_seconds compute_write_memory initial_storage final_storage analytics elapsed_before_publication_seconds timing_note memory_note'.split())


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def clean_text(text, root):
    # The original paths were rooted in the local project. Remove that prefix.
    text = text.replace(str(root.resolve())+'/', '').replace(str(root.resolve()), '.')
    # Fail closed for other common machine-specific absolute paths.
    if re.search(r'(?i)(?:/home/|/users/|/mnt/|/tmp/|/var/|/private/|/opt/|[A-Z]:\\\\)', text):
        raise ValueError('Unrecognized machine-specific path; review source before publication')
    return text


def metadata(source, root, pipeline=False):
    raw = load(source)
    out = {k:v for k,v in raw.items() if k in (PIPE_KEYS if pipeline else META_KEYS)}
    if 'settings' in out:
        out['settings'] = {k:v for k,v in out['settings'].items() if k in SETTINGS_KEYS}
    return json.loads(clean_text(json.dumps(out), root))


def copy_table(source, destination):
    # Exclude filesystem paths; never copy entire directories or raw logs.
    table = pd.read_csv(source)
    table = table.drop(columns=[c for c in table if c.lower() in {'path','source','dataset_root','retained_output','filename','file_name'}])
    table.to_csv(destination, index=False)


def select_unique(parent, predicate, explicit=None):
    if explicit is not None:
        if not predicate(explicit):
            raise ValueError(f'Run does not match requested experiment: {explicit}')
        return explicit
    candidates = [p for p in sorted(parent.glob('*')) if p.is_dir() and predicate(p)]
    if len(candidates)!=1:
        raise ValueError(f'Expected one matching run in {parent}; found {len(candidates)}: {candidates}. Use --run NAME=PATH.')
    return candidates[0]


def complete_summary(path, keys, expected, runs):
    try:
        df = pd.read_csv(path/'summary.csv')
        actual = set(df[keys].itertuples(index=False,name=None))
        return (len(df)==len(expected) and actual==expected and df.runs.eq(runs).all()
                and ('status' not in df or df.status.eq('ok').all()) and not (path/'failure.json').exists())
    except (OSError, ValueError, KeyError, AttributeError):
        return False


def same_upstream(path, key, upstream):
    try:
        return Path(load(path/'metadata.json')[key]).resolve()==upstream.resolve()
    except (OSError, KeyError, ValueError):
        return False


def curated_row(source, scale, engine, limit, label):
    df = pd.read_csv(source/'summary.csv')
    rows = df[(df.scale==scale)&(df.engine==engine)]
    if len(rows)!=1 or rows.iloc[0].status!='ok' or rows.iloc[0].runs!=5:
        raise ValueError(f'Expected five successful runs: {source} {scale} {engine}')
    row = rows.iloc[0].to_dict()
    if int(row['bills'])!=222613*scale or int(row['input_rows'])!=1170992*scale+30:
        raise ValueError('Unexpected dataset cardinality')
    row.update(run_id=source.name, selection=label, dask_memory_limit=limit if engine=='dask' else '')
    return row


def collect(root, out, overrides):
    resolved = {k:root/v for k,v in KNOWN.items()}
    resolved.update({k:p for k,p in overrides.items() if k in KNOWN})
    # Preserve the actual sessions and their configurations; don't select by timestamp alone.
    for k,p in resolved.items():
        if not (p/'summary.csv').is_file():
            raise FileNotFoundError(f'{k}: {p}/summary.csv')
    upstream=resolved['parquet_main']
    for cores in (1,2,4):
        key=f'strong_{cores}'
        expected={(10,e) for e in ('dask','spark')}
        resolved[key]=select_unique(root/f'results/strong_scaling/cores_{cores}',
            lambda p: complete_summary(p,['scale','engine'],expected,5) and load(p/'metadata.json').get('cores')==cores,
            overrides.get(key))
    expected={(s,e,q) for s in (1,5,10) for e in ENGINES for q in QUERIES}
    resolved['duckdb']=select_unique(root/'results/duckdb_queries',
        lambda p: complete_summary(p,['scale','layout','query'],expected,10) and same_upstream(p,'upstream_run',upstream),overrides.get('duckdb'))
    expected={(10,e,q) for e in ('dask_original','dask_compacted','pandas','spark') for q in QUERIES}
    resolved['compaction']=select_unique(root/'results/parquet_compaction',
        lambda p: complete_summary(p,['scale','layout','query'],expected,20) and same_upstream(p,'upstream',upstream),overrides.get('compaction'))
    # Baseline run has no scale column; do not infer it from other benchmarks.
    resolved['baseline']=select_unique(root/'results/end_to_end',
        lambda p: complete_summary(p,['engine'],{(e,) for e in ENGINES},5),overrides.get('baseline'))
    bench=out/'benchmarks'; bench.mkdir(parents=True)
    plans=out/'execution_plans'; plans.mkdir()
    pipe=out/'pipeline_run'; pipe.mkdir()
    for key,source in resolved.items():
        dest=bench/key; dest.mkdir()
        for name in ('summary.csv','runs.csv','status.csv','layout_inventory.csv','comparison.csv','compaction_runs.csv'):
            if (source/name).is_file(): copy_table(source/name,dest/name)
        if (source/'metadata.json').is_file(): write_json(dest/'metadata.json',metadata(source/'metadata.json',root))
        for f in sorted(source.glob('validation_*.csv')): copy_table(f,dest/f.name)
        if key in ('duckdb','compaction'):
            folder=plans/key; folder.mkdir()
            for f in sorted((source/'plans').glob('*.txt')):
                (folder/f.name).write_text(clean_text(f.read_text(encoding='utf-8'),root),encoding='utf-8')
    selected=[]
    for s in (1,5,10,20):
        for e in ENGINES:
            key='parquet_main'; label='original'; limit='1GiB'
            if (s,e)==(5,'pandas'): key='parquet_pandas_5x_repeat'; label='documented repeat'
            if s==20:
                key='parquet_20x_dask_adjusted' if e=='dask' else 'parquet_20x_pandas_spark'
                label='memory-adjusted' if e=='dask' else 'formal stress test'
                limit='2GiB'
            source=resolved[key]
            m=load(source/'metadata.json')
            if e=='dask' and m['dask_memory_limit']!=limit: raise ValueError('Dask memory configuration mismatch')
            row=curated_row(source,s,e,limit,label); row['experiment']=key
            selected.append(row)
    df=pd.DataFrame(selected)
    # Recompute cross-session speedups, not the stale within-session values.
    df['speedup_vs_pandas']=df.scale.map(df[df.engine=='pandas'].set_index('scale').median_seconds)/df.median_seconds
    df.to_csv(bench/'parquet_selected.csv',index=False)
    frames=[]
    for cores in (1,2,4):
        frame=pd.read_csv(resolved[f'strong_{cores}']/'summary.csv'); frame['cores']=cores
        frame['dask_memory_limit']=f'{4//cores}GiB'; frames.append(frame)
    strong=pd.concat(frames,ignore_index=True)
    strong['speedup']=strong.engine.map(strong[strong.cores==1].set_index('engine').median_seconds)/strong.median_seconds
    strong['parallel_efficiency']=strong.speedup/strong.cores
    strong.to_csv(bench/'strong_scaling_selected.csv',index=False)
    # Retain the intervention measurements (when present) as separate observations.
    diag=root/'results/diagnostics'
    for name in ('dask_10x_2gib','dask_10x_1gib_partitions','spark_10x_2gib','spark_10x_2gib_arrow','spark_10x_arrow_32parts'):
        source=diag/name
        if (source/'runs.csv').is_file():
            dest=bench/name; dest.mkdir(); copy_table(source/'runs.csv',dest/'runs.csv')
            if (source/'settings.json').is_file():
                raw=load(source/'settings.json'); write_json(dest/'settings.json',json.loads(clean_text(json.dumps(raw),root)))
    source=root/'output/billing_20x'
    run=metadata(source/'run_metadata.json',root,pipeline=True)
    val=load(source/'validation.json')
    if (run['status']!='ok' or run['scale']!=20 or run['settings']['engine']!='dask' or val['status']!='passed'
        or val['actual_bills']!=4452260 or val['expected_bills']!=4452260 or not val['full_record_batch_validation']
        or sum(r['bills'] for r in val['compaction_exact_validation'])!=4452260
        or any(r['missing'] or r['extra'] for r in val['compaction_exact_validation'])):
        raise ValueError('Flagship run failed validation checks')
    write_json(pipe/'run_metadata.json',run); write_json(pipe/'validation.json',val)
    write_json(out/'provenance.json',{'runs':{k:clean_text(str(v.resolve()),root) for k,v in resolved.items()},
        'flagship':'output/billing_20x','notes':['Pandas 5x repeat selected explicitly; original retained.',
        'Dask 20x uses 2 GiB per worker; 1 GiB failure retained in smoke run.',
        'Raw logs, generated data and account-level results are excluded.','Figures use observed summary values; no synthetic performance numbers.']})


def figures(evidence, assets):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white','axes.labelcolor':'#263747','text.color':'#263747','axes.titleweight':'bold','axes.grid':True,'grid.alpha':.18,'axes.axisbelow':True})
    assets.mkdir(parents=True,exist_ok=True)
    bench=evidence/'benchmarks'; df=pd.read_csv(bench/'parquet_selected.csv'); strong=pd.read_csv(bench/'strong_scaling_selected.csv')
    comp=pd.read_csv(bench/'compaction/comparison.csv'); run=load(evidence/'pipeline_run/run_metadata.json')
    def save(fig,name):
        fig.savefig(assets/name,dpi=180,bbox_inches='tight',facecolor='white'); plt.close(fig)
    def foot(fig,text): fig.text(.12,.015,text,fontsize=8,color='#526477',wrap=True); fig.tight_layout(rect=(0,.075,1,1))
    for column,title,ylabel,name,divisor in [('median_seconds','Billing computation and Parquet writing','Median runtime (s)','runtime_scaling.png',1),('median_peak_rss_mib','Memory footprint across workloads','Median peak sampled RSS (GiB)','memory_scaling.png',1024)]:
        fig,ax=plt.subplots(figsize=(9,5.2))
        for engine in ENGINES:
            g=df[df.engine==engine].sort_values('scale'); x=g.scale.to_numpy(); y=g[column].to_numpy()/divisor
            n=3 if engine=='dask' else 4
            ax.plot(x[:n],y[:n],'-o',color=COLORS[engine],label=engine.title(),lw=2.4)
            if engine=='dask': ax.plot(x[2:],y[2:],'--o',color=COLORS[engine],lw=2.4)
        ax.set(title=title,xlabel='Synthetic workload multiplier',ylabel=ylabel,xticks=[1,5,10,20]); ax.set_ylim(bottom=0); ax.legend(frameon=False)
        foot(fig,'Five timed runs per successful configuration. Pandas 5x: documented repeat. Dask 20x: 2 GiB/worker; 1 GiB failed.\nLocal execution; RSS sums process memory and can double-count shared pages.' if divisor!=1 else 'Five timed runs per successful configuration. Pandas 5x: documented repeat. Dask 20x: 2 GiB/worker; 1 GiB failed.\nTiming excludes runtime startup and read-back validation; dashed segment denotes changed Dask memory setting.')
        save(fig,name)
    fig,ax=plt.subplots(figsize=(8.5,5.1)); ax.plot([1,4],[1,4],'--',color='#9CA3AF',label='Ideal linear')
    for e in ('dask','spark'):
        g=strong[strong.engine==e].sort_values('cores'); ax.plot(g.cores,g.speedup,'-o',lw=2.4,color=COLORS[e],label=e.title())
    ax.set(title='Strong scaling at 10x',xlabel='Workers / local Spark execution slots',ylabel='Speedup relative to one worker/slot',xticks=[1,2,4],ylim=(0,4.2)); ax.legend(frameon=False)
    foot(fig,'Fixed workload and native Parquet output; five timed runs. Dask total worker limit fixed at 4 GiB;\nper-worker limits change. Spark heap fixed at 2 GiB. Slots are not CPU quotas.'); save(fig,'strong_scaling.png')
    q=comp[comp['query'].isin(QUERIES)].set_index('query').loc[list(QUERIES)]; fig,ax=plt.subplots(figsize=(9,5.2)); x=list(range(4))
    for col,label,offset,color in [('original_ms','Original Dask',-.19,COLORS['dask']),('compacted_ms','Compacted Dask',.19,COLORS['spark'])]:
        bars=ax.bar([v+offset for v in x],q[col],width=.36,label=label,color=color); ax.bar_label(bars,fmt='%.1f',padding=3,fontsize=9)
    ax.set(title='DuckDB query latency after Parquet compaction (10x)',ylabel='Median latency (ms)',xticks=x,xticklabels=['Global','Region 3','Grouped','High usage']); ax.set_ylim(0,max(q.original_ms)*1.22); ax.legend(frameon=False)
    foot(fig,'20 timed repetitions per query/layout. Rewrite changes file count, row groups, encoding and potentially ordering.\nExact record preservation checked; repeated local queries, not cold-cache tests.'); save(fig,'parquet_compaction.png')
    t=pd.Series(run['timings_seconds']).sort_values(); fig,ax=plt.subplots(figsize=(9,5.5)); labels=[s.removesuffix('_seconds').replace('_',' ').title() for s in t.index]; bars=ax.barh(labels,t.values,color=[COLORS['spark'] if 'validation' in s else COLORS['pandas'] for s in t.index]); ax.bar_label(bars,fmt='%.2f s',padding=3,fontsize=9); ax.set(title='Integrated pipeline stage timings (20x)',xlabel='Seconds',xlim=(0,max(t)*1.2)); ax.grid(axis='y',visible=False)
    foot(fig,f"Single successful run; {run['elapsed_before_publication_seconds']:.2f} s before publication, including unallocated overhead.\n4.45 million validated synthetic bills; not a benchmark median."); save(fig,'pipeline_stage_runtime.png')
    fig,ax=plt.subplots(figsize=(10,7)); ax.set(xlim=(0,10),ylim=(0,10)); ax.axis('off'); ax.set_title('Scalable electricity billing pipeline',fontsize=17,pad=12)
    nodes=[(8.8,'Eight relational CSV/GZIP tables','23.42M input records at 20x'),(7.25,'Configurable billing computation','Pandas | Dask | Spark'),(5.7,'Staged region-partitioned Parquet','Native writes; Snappy compression'),(4.15,'Full-record validation','Compare with remapped reference; check completeness'),(2.6,'Optional DuckDB compaction + exact validation','200 to 10 files in flagship run'),(1.05,'Reports and validated publication','Parquet | CSV reports | validation | metadata')]
    for i,(y,title,sub) in enumerate(nodes):
        ax.add_patch(FancyBboxPatch((1.15,y-.54),7.7,1.08,boxstyle='round,pad=0.02,rounding_size=0.12',fc='#EAF4F4' if i in (3,5) else '#F2F5F8',ec='#72949A',lw=1.2)); ax.text(5,y+.13,title,ha='center',va='center',fontsize=12,weight='bold'); ax.text(5,y-.23,sub,ha='center',va='center',fontsize=9)
        if i<len(nodes)-1: ax.annotate('',xy=(5,nodes[i+1][0]+.58),xytext=(5,y-.58),arrowprops={'arrowstyle':'->','color':'#526477','lw':1.5})
    save(fig,'architecture.png')


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',type=Path,default=Path('.')); p.add_argument('--run',action='append',default=[],metavar='NAME=PATH'); p.add_argument('--figures-only',action='store_true'); a=p.parse_args(argv); root=a.root.resolve(); evidence=root/'evidence'; assets=root/'assets'
    if a.figures_only:
        figures(evidence,assets); return 0
    overrides={}
    for item in a.run:
        k,sep,v=item.partition('=')
        if not sep or k not in set(KNOWN)|{'baseline','duckdb','compaction','strong_1','strong_2','strong_4'}: p.error(f'Invalid run override: {item}')
        overrides[k]=(root/v).resolve()
    if evidence.exists() and any(p.is_file() for p in evidence.rglob('*')): p.error('evidence/ is not empty; preserve or move it before curating again')
    with tempfile.TemporaryDirectory(prefix='.publication-',dir=root) as temp:
        stage=Path(temp); collect(root,stage/'evidence',overrides); figures(stage/'evidence',stage/'assets')
        # Empty directories from the earlier setup are safe to merge into.
        evidence.mkdir(exist_ok=True); assets.mkdir(exist_ok=True)
        shutil.copytree(stage/'evidence',evidence,dirs_exist_ok=True)
        shutil.copytree(stage/'assets',assets,dirs_exist_ok=True)
    print('Curated evidence and six figures saved. Review evidence and Git diff before staging.')
    return 0

if __name__=='__main__': raise SystemExit(main())
