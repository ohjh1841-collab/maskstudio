"""Research baseline: greedy one-pixel moves of axis-aligned boundary strips.
Not commercial OPC. Scores supplied by the same full-field optical evaluator as ILT.
"""
import numpy as np
from workspace_core import binary

def runs(line):
    p=np.pad(np.asarray(line,dtype=np.int8),(1,1));d=np.diff(p)
    return list(zip(np.flatnonzero(d==1),np.flatnonzero(d==-1)))

def proposals(mask,chunk=8):
    a=binary(mask);seen=set()
    # Current exposed horizontal/vertical boundary runs, split into <=chunk pixels.
    for axis in (0,1):
        m=a if axis==0 else a.T
        for y in range(81):
            for direction in (-1,1):
                yn=y+direction
                if not 0<=yn<81:continue # never wrap mask edits across the periodic field
                edge=(m[y]>0)&(m[yn]==0)
                for left,right in runs(edge):
                    for x in range(int(left),int(right),chunk):
                        end=min(x+chunk,int(right))
                        for outward in (True,False):
                            c=m.copy();c[yn if outward else y,x:end]=1 if outward else 0
                            candidate=c if axis==0 else c.T.copy();key=candidate.tobytes()
                            if key in seen or candidate.sum() in (0,6561):continue
                            seen.add(key)
                            yield candidate,dict(axis='horizontal' if axis==0 else 'vertical',edge=y,start=x,end=end,direction=direction,operation='outward' if outward else 'inward')

def solve(initial,evaluate,initial_score,budget=60,stop=lambda:False,on_accept=lambda *a:None,on_progress=lambda *a:None):
    if budget not in (20,60,120):raise ValueError('후보 평가 예산은 20/60/120입니다.')
    current=binary(initial).copy();quality=tuple(initial_score);cache={current.tobytes()};evaluations=0;accepted=0;trace=[]
    while evaluations<budget and not stop():
        improved=False
        for candidate,move in proposals(current):
            if evaluations>=budget or stop():break
            signature=candidate.tobytes()
            if signature in cache:continue
            cache.add(signature);evaluations+=1
            candidate_score=tuple(evaluate(candidate,evaluations,move))
            adopted=candidate_score>quality
            trace.append(dict(evaluation=evaluations,accepted=adopted,worst_iou=candidate_score[0],nominal_iou=candidate_score[1],**move))
            if adopted:
                current=candidate.copy();quality=candidate_score;accepted+=1;improved=True
                on_accept(current,evaluations,quality)
            on_progress(evaluations,quality,adopted)
            if adopted:break # regenerate boundaries around the accepted mask
        if not improved:break
    return dict(mask=current,score=quality,evaluations=evaluations,accepted=accepted,stopped=bool(stop()),trace=trace)
