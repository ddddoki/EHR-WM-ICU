"""Regenerate the heatmap and appendix rows from the released aggregate scores."""
from paper_plot import HERE, INK, AX, canvas, frame, text, rect, export, mpl
import csv,math
from pathlib import Path

def one(path, **kw):
    with path.open(encoding="utf-8-sig",newline="") as fp:
        [row]=[r for r in csv.DictReader(fp) if all(r[k]==str(value) for k,value in kw.items())]
    return row

TASKS = (
    ('mimic_new',  'MIMIC-IV', '30–60 min',   6679,1420, 7101,1420),
    ('mimic_late', 'MIMIC-IV', '2–4 h',      22789,1707,66671,1707),
    ('eicu_common','eICU',     '2–4 h',       6712, 690,33000,  48),
    ('eicu_late',  'eICU',     '2–4 h',       6877, 709,33661,  49),
)
MODELS = ('ResiWorld','GRU','TFT','Health-WM','EHR-WM','Chronos-2','LOCF')


def make_cells(root):
    cells,all_scores=[],[]
    for key,cohort,window,n,patients,slots,clusters in TASKS:
        file=root/'scores.csv'
        methods=MODELS if key!='eicu_late' else MODELS[:-1]
        rows={m:one(file,endpoint=key,model=m) for m in methods}
        scores={m:float(row['mae']) for m,row in rows.items()}
        best=min(scores.values())
        for m,row in rows.items():
            assert tuple(int(row[k]) for k in ('events','patients','observed_slots','clusters'))==(n,patients,slots,clusters)
            assert row['cluster']==('hospital' if key.startswith('eicu') else 'patient') and int(row['draws'])==5000
            assert math.isclose(float(row['gain_mmHg']),scores[m]-scores['ResiWorld'],abs_tol=1.e-8)
            excess=scores[m]-best
            assert math.isfinite(scores[m]) and excess>=0
            all_scores.append(row)
            if key!='eicu_late':
                cells.append(dict(endpoint=key,cohort=cohort,horizon=window,model=m,
                     prediction='fixed' if m in ('Chronos-2','LOCF') else 'ensemble',
                     n=n,mae_mmHg=scores[m],above_best_mmHg=excess,source=file.relative_to(root).as_posix()))
    assert len(cells)==21 and len(all_scores)==27
    return cells,all_scores



def interval_table(scores):
    """Appendix table. Use ResiWorld minus comparator as in the transfer table."""
    by_key={(r['endpoint'],r['model']):r for r in scores}
    def show(key,model):
        if (key,model) not in by_key:
            assert key=='eicu_late' and model=='LOCF'
            return r'\textemdash'
        v=by_key[key,model]
        if model=='ResiWorld':
            return f"{float(v['mae']):.3f}"
        mid,lo,hi=[-float(v[k]) for k in ('gain_mmHg','gain_hi95','gain_lo95')]
        assert lo<=mid<=hi
        return f'${mid:.3f}\\,[{lo:.3f},{hi:.3f}]$'
    parts=[]
    for model in MODELS:
        title=model if model=='ResiWorld' else 'vs. '+model
        parts.append(title+' & '+' & '.join(show(task[0],model) for task in TASKS)+r'\\')
        if model=='ResiWorld':
            parts.append(r'\midrule')
    (HERE/'clinical_intervals.tex').write_text('\\newcommand{\\MatchedMapRows}{%\n'+'\n'.join(parts)+'%\n}\n',encoding='utf-8')


def heatmap(f,cells):
    # Use a shared physical scale, preserving small differences between close methods.
    palette=mpl.colors.LinearSegmentedColormap.from_list('blue_mae', [
        (0.,'#064689'),(.04,'#2063A3'),(.12,'#518EC3'),(.28,'#96C5E7'),
        (.48,'#BDDDF2'),(.75,'#DBECF9'),(1.,'#EFF6FC')])
    upper=max(2.5,math.ceil(max(c['above_best_mmHg'] for c in cells)*2)/2)
    norm=mpl.colors.Normalize(0,upper)
    left=140
    widths=(53,44,45,58,54,61,48)
    y0,dy=21,22.5
    def start(j):
        return left+sum(widths[:j])
    lookup={(r['endpoint'],r['model']):r for r in cells}
    for x,txt,anchor in [(1,'Cohort','left'),(73,'Horizon','center'),(131,'Events','right')]:
        text(f,x,9.5,txt,9.6,AX,False,anchor)
    for j,model in enumerate(MODELS):
        text(f,start(j)+widths[j]/2,9.5,model,10.15, '#0A467E' if model=='ResiWorld' else INK,
             model=='ResiWorld','center')
    for i,(key,cohort,window,n,*_) in enumerate(TASKS[:3]):
        y=y0+i*dy
        cy=y+dy/2
        text(f,1,cy,cohort,9.65,INK)
        text(f,73,cy,window,9.55,INK,False,'center')
        text(f,131,cy,f'{n:,}',9.9,INK,False,'right')
        for j,model in enumerate(MODELS):
            entry=lookup[key,model]
            delta=entry['above_best_mmHg']
            x,dx=start(j),widths[j]
            rgb=palette(norm(delta))
            rect(f,x+.57,y+.57,dx-1.14,dy-1.14,rgb)
            linear=[v/12.92 if v<=.04045 else ((v+.055)/1.055)**2.4 for v in rgb[:3]]
            lum=sum(c*t for c,t in zip(linear,[.2126,.7152,.0722]))
            text(f,x+dx/2,cy,f"{entry['mae_mmHg']:.3f}",11.3,
                 '#FFFFFF' if lum<.18 else '#03101C',delta==0,'center')
    text(f,239,103.5,'MAE above row minimum (mmHg)',9.3,INK,False,'right')
    bar=frame(f,253,97,166,6.4)
    cb=mpl.colorbar.ColorbarBase(bar,cmap=palette,norm=norm,orientation='horizontal',
                                ticks=[i*.5 for i in range(int(2*upper)+1)])
    cb.solids.set_rasterized(False)
    cb.solids.set_edgecolor("face")
    cb.solids.set_linewidth(.45)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=AX,labelsize=8.9,length=2,pad=2)



if __name__=='__main__':
    cells,scores=make_cells(HERE)
    fig=canvas(120)
    heatmap(fig,cells)
    export(fig,'clinical_comparison','Final MAP forecast errors after titration in MIMIC-IV and eICU')
    interval_table(scores)
