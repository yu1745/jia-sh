from decoder import *
if __name__=='__main__':
 with torch.cuda.stream(torch.cuda.Stream()):
  if sys.argv[1]=='visual':
   from rgbdata import load
   train(50000,H/'visual',visual=load)
  else:
   for name,width,layers in [('long',192,4),('large',288,6)]:
    train(50000,H/name,width,layers)
