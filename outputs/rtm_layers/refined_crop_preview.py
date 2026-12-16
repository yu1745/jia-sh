from refine import Q,selection
from refined_real import cases
from preview import render

if __name__=='__main__':
    chosen=min('EFG',key=lambda m:sum(selection(m).values()))
    print('dev choice',chosen)
    labels=['第一段  /  整圈转身','第二段  /  整圈转身','新视频  /  低姿态','新视频  /  侧身']
    reel=[(c[0],c[1]+2.5,l) for c,l in zip(cases,labels)]
    render(directory=Q,cases=reel,cut=60,modes=['D100','D60',chosen+'100',chosen+'60'],
           titles=['D   完整画面','D   上方 60%',chosen+'   完整画面',chosen+'   上方 60%'])
