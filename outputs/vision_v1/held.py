from pathlib import Path
import os,subprocess,sys
os.chdir(Path(__file__).resolve().parents[2]/'work')
def edit(src,dst,*pairs):
    text=Path(src).read_text(encoding='utf8')
    for a,b in pairs:
        assert a in text
        text=text.replace(a,b)
    Path(dst).write_text(text,encoding='utf8')
edit('vis1.js','held.js',("wear==='08'","wear==='07'"),('0x394857','0x839d89'),('0xffd5a5','0xb6d5ff'),('?.6:1.35','?1.25:.65'))
edit('visbuild.cjs','heldbuild.cjs',('vis1','held'))
edit('vis1.cjs','held.cjs',('vis1.html','held.html'),('[12,11,1,3,4,5,6,7,8,9,10]','[12]'),('view=id===12?0:1','view=1'),("'08'","'07'"),("'.135'","'.087'"),("'.54'","'.665'"))
edit('vis1extract.py','heldextract.py',('vis1','held'))
subprocess.run(['node','heldbuild.cjs'],check=True)
subprocess.run([sys.executable,'-B','heldextract.py'],check=True)
