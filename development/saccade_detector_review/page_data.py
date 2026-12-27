"""Fills the triage page (triage_page.html) with the real examples and the speed distribution."""
import json,numpy as np,pandas as pd,sys
from data import *; from proposed import mins
x=json.load(open('out/examples.json')); E=np.geomspace(.25,16,19); h={a:(np.histogram(pd.read_pickle(f'out/seg_{a}.pkl').pk,E)[0]/2/mins(get(a))).round(2).tolist() for a in('PV_288','PV_143')}; print(np.round(E,2),h)
D=dict(head=x['heads'][1],missed=x['missed'],size=x['size'],edges=E.round(4).tolist(),d288=h['PV_288'],d143=h['PV_143'])
open(sys.argv[1],'w').write(open('triage_page.html').read().replace('/*DATA*/',json.dumps(D)))
P=np.c_[x['size']['phi'],x['size']['theta']]; print('size from before crossing to last fast',np.hypot(*(P[6]-P[4])),'incl. slow frame before',np.hypot(*(P[6]-P[3])),'gaps short share see slow.txt')
