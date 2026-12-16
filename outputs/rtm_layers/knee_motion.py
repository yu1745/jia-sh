"""Motion sensitivity follow-up. Screen only on validation, keep the S candidate as fallback."""
from knee_eval import load,restore,predict,SEEDS,depth,A,save,np,json
def screen():
    x,t,meta,ids=load()
    j=ids['dev']
    rows=[]
    for m in 'SWFB':
        pred=np.stack([predict(restore(m,s),x,j).cpu().numpy() for s in SEEDS])
        metrics=depth(pred,t[j].cpu().numpy())
        rows.append(dict(model=m,**metrics,passed=bool(metrics['loss']<=.4914 and metrics['hit']>=72.93 and metrics['false']<=17.45)))
        print(m,{k:round(float(v),5) for k,v in rows[-1].items() if k!='model'})
    save('motion_dev.csv',rows)
    passed=[r for r in rows if r['passed']]
    chosen=min(passed,key=lambda r:r['loss'])['model'] if passed else 'S'
    (A/'motion_selection.json').write_text(json.dumps(dict(model=chosen)))
    if chosen!='S':
        j=ids['test'];sel=np.array([meta[k]['bottom']==192 for k in j.tolist()])
        pred=np.stack([predict(restore(chosen,s),x,j).cpu().numpy() for s in SEEDS])
        save('motion_full.csv',[dict(model=chosen,**depth(pred[:,sel],t[j].cpu().numpy()[sel]))])
if __name__=='__main__':screen()
