from pathlib import Path
import time,sys,subprocess,csv
H=Path(__file__).resolve().parent
last=0
while True:
    rows=list(csv.DictReader((H/'spatial26.csv').open()))
    step=int(rows[-1]['step'])
    if step>=2000 and step>last:
        subprocess.run([sys.executable,'-B',str(H/'compare.py')],check=True)
        last=step
    if step>=10000:break
    time.sleep(5)
