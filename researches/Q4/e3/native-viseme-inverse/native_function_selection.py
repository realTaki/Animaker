"""Role-free discrete selection from already measured source-observation hypotheses.
This exact post-freeze helper does not render, fit, or consume a target shape/weight.
The score and hypothesis roster are externally declared; ambiguity margin is in score units."""
from math import isfinite
from numbers import Real

def select_native_function_bank(rows, ambiguity_margin=.001):
    if isinstance(ambiguity_margin,bool) or not isinstance(ambiguity_margin,Real) or not isfinite(ambiguity_margin) or ambiguity_margin<0:
        raise ValueError('finite nonnegative ambiguity margin required')
    best_by_mode={}
    seen=set()
    for j,r in enumerate(rows):
        if not isinstance(r,dict):raise ValueError('expected mapping per hypothesis')
        mode=r.get('mode');w=r.get('strength');v=r.get('dataScore')
        if mode is not None and (not isinstance(mode,str) or not mode.strip()):raise ValueError('mode must be nonempty string or neutral None')
        if isinstance(w,bool)or not isinstance(w,Real)or not isfinite(w)or not 0<=w<=1:raise ValueError('finite native strength in [0,1]')
        if mode is None and w!=0:raise ValueError('neutral strength must be zero')
        if isinstance(v,bool)or not isinstance(v,Real)or not isfinite(v)or v<0:raise ValueError('finite nonnegative data score')
        key=(mode,float(w))
        if key in seen:raise ValueError('same mode/strength duplicate')
        seen.add(key)
        q={'mode':mode,'strength':float(w),'dataScore':float(v),'rosterIndex':j}
        if mode not in best_by_mode or q['dataScore']<best_by_mode[mode]['dataScore']:best_by_mode[mode]=q
    if len(best_by_mode)<2:raise ValueError('need two distinct modes to evaluate ambiguity')
    ranked=sorted(best_by_mode.values(),key=lambda q:q['dataScore'])
    gap=ranked[1]['dataScore']-ranked[0]['dataScore']
    return {'best':ranked[0],'second':ranked[1],'distinctModeMargin':gap,'eligible':gap>=ambiguity_margin,'rankedDistinctModes':ranked}
