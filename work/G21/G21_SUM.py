import pandas as pd, glob, json
R = pd.DataFrame([json.loads(l) for f in sorted(glob.glob('G21_*.jsonl')) for l in open(f)]); R.to_csv('G21_results.csv', index=False)
M = R.groupby(['network', 'days', 'strength'])[['events', 'F1_vs_Dg', 'order_acc', 'disp_roots', 'disp_nonroots']].mean().reset_index()
open('G21_DISP.md', 'w').write('# G21: sample complexity of the dispersion-ordering estimator (simulation, mean of 3 seeds)\n\n' + M.round(3).to_markdown(index=False) + '\n'); print(M.round(3).to_string(index=False))
