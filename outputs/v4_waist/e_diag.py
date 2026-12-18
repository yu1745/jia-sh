from d_train import *
from sklearn.metrics import average_precision_score,roc_auc_score
y=targets()[0][test]
for tag in ['D','D_synth']:
 p=torch.load(dest/f'{tag}_pred.pt',weights_only=True).numpy()[:159]
 for k in [13,4,35,36]:
  a=y[:,:,k];h=abs(a)>=.35;v=p[:,:,k];r=abs(v)
  print(tag,k,h.sum(),np.round([h.mean(),abs(a[h]).mean(),r[h].mean(),r[~h].mean(),np.percentile(r[h],95),roc_auc_score(h.ravel(),r.ravel()),average_precision_score(h.ravel(),r.ravel()),(a[h]*v[h]>0).mean()],3))
