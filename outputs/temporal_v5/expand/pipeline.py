"""One GPU at a time. Resume feature rows and finished EMA stages after interruptions."""
from corpus import *
import subprocess,time
def execute(name,script,*args):
    print(time.strftime('%Y-%m-%d %H:%M:%S'),name,*args,flush=True)
    file=LOG/(name+'.log')
    with file.open('a',encoding='utf8') as f:
        subprocess.run([sys.executable,'-u','-B',str(HERE/script),*map(str,args)],
                       cwd=PROJECT,stdout=f,stderr=subprocess.STDOUT,check=True)
def main():
    if not (BASE/'C/0.npy').exists() or not (BASE/'C_pure_final.json').exists():
        raise RuntimeError('Finish indoor reference first')
    for file,name,script in [('teacher.json','teacher','discover.py'),('screened.json','screen','screen.py'),
                             ('schedule.json','selection','selection.py')]:
        if not (LOG/file).exists():execute(name,script)
    if not (LOG/'codes.npy').exists():execute('codes','student.py','codes')
    if not (SAVE/'readout.pt').exists():execute('readout','readout.py')
    stages=[dict(name='w1342',count=0)]+json.loads((LOG/'schedule.json').read_text())
    for i,stage in enumerate(stages):
        name=stage['name']
        if (SAVE/(name+'_S')/'metrics.json').exists():continue
        if stage['count']:execute(name+'_cache','encode_more.py',stage['count'])
        execute(name+'_S','student.py',i,'S')
        execute('report','report.py')
    if not (SAVE/(stages[-1]['name']+'_M')/'metrics.json').exists():
        execute(stages[-1]['name']+'_M','student.py',len(stages)-1,'M')
        execute('report','report.py')
    print(time.strftime('%Y-%m-%d %H:%M:%S'),'complete',flush=True)
if __name__=='__main__':main()
