"""Shared physical sizes and vector exports for the clinical heatmap."""
import csv
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
W = 504
INK, AX, MID, RULE = '#101923', '#566475', '#75808C', '#E0E5EB'
BLUE, RED = '#215FA7', '#C75236'
BASELINES = ('GRU','Health-WM','EHR-WM')

def canvas(height):
    mpl.rcParams.update({
        'font.family':'serif', 'font.serif':['Times New Roman','STIXGeneral','DejaVu Serif'],
        'mathtext.fontset':'stix', 'axes.unicode_minus':True,
        'font.size':8, 'text.color':INK, 'axes.spines.top':False,'axes.spines.right':False,
        'axes.spines.left':True, 'axes.edgecolor':AX,'axes.linewidth':.55,'axes.axisbelow':True,
        'axes.labelcolor':AX,'axes.labelsize':8, 'xtick.color':AX,'ytick.color':AX,
        'xtick.labelsize':7.5,'ytick.labelsize':7.5, 'xtick.major.size':2.4,'ytick.major.size':2.4,
        'xtick.major.pad':2.4,'ytick.major.pad':2.4, 'xtick.major.width':.55,'ytick.major.width':.55,
        'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none',
        'savefig.facecolor':'white','savefig.transparent':False, 'svg.hashsalt':'resiworld',
    })
    fig=plt.figure(figsize=(W/72,height/72),dpi=216)
    return fig

# The coordinates below are points from the upper left at final print size.
def frame(f,x,y,w,h):
    H=f.get_figheight()*72
    return f.add_axes([x/W,1-(y+h)/H,w/W,h/H])

def text(f,x,y,s,size=8,c=INK,bold=False,ha='left',**kwargs):
    return f.text(x/W,1-y/(f.get_figheight()*72),s,fontsize=size,va='center',
        color=c,weight='bold' if bold else 'normal',ha=ha,**kwargs)

def rect(f,x,y,w,h,c):
    H=f.get_figheight()*72
    f.add_artist(Rectangle((x/W,1-(y+h)/H),w/W,h/H,
                           transform=f.transFigure,facecolor=c,edgecolor='none',lw=0,zorder=1))

def export(f,name,title):
    f.canvas.draw()
    for label in f.findobj(mpl.text.Text):
        if label.get_visible() and label.get_text():
            b=label.get_window_extent().transformed(f.transFigure.inverted())
            if min(b.x0,b.y0)<-1e-4 or max(b.x1,b.y1)>1.0001:
                raise RuntimeError(f'{label.get_text()} outside figure: {b}')
    for ext in ('pdf','svg','png'):
        kw={'metadata':{'Title':title}} if ext=='pdf' else {}
        f.savefig(HERE/f'{name}.{ext}',dpi=600,**kw)
    plt.close(f)

def csv_out(stem,rows):
    with (HERE/(stem+'.csv')).open('w',newline='',encoding='utf-8-sig') as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
