# Pool states dumped by the native rollouts (test cases 0-99, every 4th step) of all 10 models; K per model.
# usage: pool_states.py K OUT.pkl IN1.pkl IN2.pkl ...
import sys, pickle, numpy as np
K, out, ins = int(sys.argv[1]), sys.argv[2], sys.argv[3:]
rng = np.random.RandomState(0)
P = dict(rob=[], hum=[], src=[], taken=[])
for f in ins:
    d = pickle.load(open(f, 'rb'))
    for j in sorted(rng.choice(len(d['dumps']), min(K, len(d['dumps'])), replace=False)):
        i, t, rob, hum = d['dumps'][j]
        P['rob'].append(rob); P['hum'].append(hum); P['src'].append(d['model_dir']); P['taken'].append(d['eps'][i]['act'][t])
P['taken'] = np.array(P['taken'])
pickle.dump(P, open(out, 'wb')); print(out, len(P['rob']))
