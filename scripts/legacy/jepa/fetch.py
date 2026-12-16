from pathlib import Path
import requests,hashlib
D=Path('work/jepa')
for host in ['huggingface.co','hf-mirror.com']:
 try:
  r=requests.get('https://'+host+'/mnmly/vjepa2.1-vit-base-384/resolve/ee3ee8b2a67ed07ca2aa0eb1b95593e1bc16613d/model.safetensors',stream=True,timeout=40)
  r.raise_for_status()
  with (D/'tmp.safetensors').open('wb') as f:
   for i,x in enumerate(r.iter_content(1024**2)):
    f.write(x)
    if i%50==0:print(i,flush=True)
  assert hashlib.sha256((D/'tmp.safetensors').read_bytes()).hexdigest()=='e89509a1d64dbd117b17d5c32a1d0b1892d3698d75249e4a001cb490ca7e4017'
  (D/'tmp.safetensors').replace(D/'model.safetensors')
  print('verified');break
 except Exception as e: print(str(e)[:100])
