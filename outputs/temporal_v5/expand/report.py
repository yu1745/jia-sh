"""Only report completed scales and evaluate both models at the final scale."""
from corpus import *
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
def main():
    rows=[json.loads(f.read_text()) for f in SAVE.glob('w*_*/metrics.json')]
    for r in rows:
        folder=SAVE/(r['stage']['name']+'_'+r['size'])
        if (folder/'direct_eval.json').exists():
            r['real']['student_tiny13']=json.loads((folder/'direct_eval.json').read_text())['real']['tiny13']['macro']
    rows.sort(key=lambda r:(r['stage']['independent'],r['size']!='S'))
    small=[r for r in rows if r['size']=='S']
    assert small
    dump(LOG/'results.json',rows)
    fig,axes=plt.subplots(1,3,figsize=(13,4.4),layout='constrained')
    direct=all('student_tiny13' in r['real'] for r in rows)
    for ax,domain,metric,title in zip(axes,['indoor','indoor','real'],['token_mae','retrieval_top1','student_tiny13' if direct else 'macro'],
        ['Motion code MAE · indoor','Retrieval top 1 · 65 dances','Real macro F1 · student readout' if direct else 'Real macro F1 · teacher readout']):
        ax.set_title(title,fontsize=11,loc='left')
        xs=[r['stage']['multiple'] for r in small]
        ax.plot(xs,[r[domain][metric] for r in small],marker='o',label='S',c='#14735a')
        for r in rows:
            if r['size']=='M':ax.scatter(r['stage']['multiple'],r[domain][metric],marker='D',label='M',c='#b45c2b')
        ax.grid(axis='y',alpha=.3)
        ax.set_xticks(xs);ax.set_xlabel('Non-overlapping VMD duration (x)')
        ax.legend()
    fig.savefig(LOG/'scaling.png',dpi=136)
    plt.close(fig)
    print([(r['stage']['name'],r['size'],r['indoor']['token_mae'],r['real']['macro']) for r in rows],flush=True)
if __name__=='__main__':main()
