
import sys, json, numpy as np
sys.path.insert(0, sys.argv[1])
from engine import Engine
from core import PRESETS
e = Engine(sys.argv[2])
job = json.load(open(sys.argv[3]))
out = {}
for item in job:
    m = np.load(item['mask'])
    p = next(x for x in PRESETS if x['id'] == item['source'])
    np.save(item['save'], e.simulate(m, p, item['focus']))
print('exposure engine ok', len(job))
