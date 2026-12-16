import urllib.request,json,concurrent.futures as cf,urllib.parse,pathlib
p=pathlib.Path('work/mining_round2')
def run(i):
 try:
  b=urllib.request.urlopen('https://raw.githubusercontent.com/Carlutic/motions'+str(i)+'/main/README.md',timeout=12).read()
  (p/f'readme{i}.txt').write_bytes(b)
  print(i,b.decode('utf8')[:95].replace('\n',' '))
 except Exception as e: print(i,e)
with cf.ThreadPoolExecutor(4) as pool:list(pool.map(run,[18,20,31,32,33,35,36,37,40,41,42,43,44,45,46,47,50,51,52,53,54]))
