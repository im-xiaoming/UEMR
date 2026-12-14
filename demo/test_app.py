"""Self-check: the demo reproduces run24's val_seen predictions for one video (python demo/test_app.py)."""
import time
import pandas as pd
from fastapi.testclient import TestClient
from demo import app as A

c = TestClient(A.app)
t0 = time.time()
r = c.post('/predict', files={'file': ('4rrIFuQ1vgI.mp4', b'')}).json()
print('%.2f s' % (time.time() - t0), r['recipes'][0]['recipe'], r['recipes'][0]['prob'])
for s in r['recipes'][0]['segments'][:5]:
    print(s)
ref = pd.read_csv('ckpt/run24/model_best_val_seen.csv').query("`video-id` == '4rrIFuQ1vgI'").head(5)
print(ref.to_string(index=False))
assert r['recipes'][0]['recipe'].startswith('Make Wonton Soup')
assert abs(r['recipes'][0]['segments'][0]['start'] - ref['t-start'].iloc[0]) < 0.2
assert c.post('/predict', files={'file': ('khong_co.mp4', b'')}).status_code == 404
print('ok')
others = [o for g in r['recipes'][0]['guide'] if g['seg'] for o in g['seg']['others']]
assert others and all(o['video'] != '4rrIFuQ1vgI' for o in others)   # other videos only
print('ok: recommendations')
