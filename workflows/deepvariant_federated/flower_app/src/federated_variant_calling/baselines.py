from pathlib import Path
import pandas as pd
from .adapters import ToyModelAdapter
from .data import load_site_data
from .train import set_seed

def run_baselines(data_root, output_dir, config):
    # Synthetic benchmark only: centralized is explicitly allowed to pool data.
    import numpy as np
    def merged(sites):
        loaded = [load_site_data(s, data_root) for s in sites]
        return ((np.concatenate([x['train'][0] for x in loaded]), np.concatenate([x['train'][1] for x in loaded])),
                (np.concatenate([x['test'][0] for x in loaded]), np.concatenate([x['test'][1] for x in loaded])))
    def train_eval(sites):
        train, test = merged(sites); model = ToyModelAdapter(train[0].shape[1], config['experiment']['seed'])
        model.train(train, config['training']); return model.evaluate(test)
    rows = []
    sites = list(range(int(config.get('federation', {}).get('num_clients', 5))))
    for name, selected in [('single_site', [sites[0]]), ('centralized', sites)]:
        m = train_eval(selected); rows.append({'method': name, **{k: m[k] for k in ('accuracy','precision','recall','f1')}})
    # Federated result is already computed by the caller and read from its summary.
    import json
    summary = json.loads((Path(output_dir) / 'summary' / 'experiment_summary.json').read_text())
    rows.append({'method': 'federated', **summary['final_metrics']})
    path = Path(output_dir) / 'summary' / 'comparison.csv'; pd.DataFrame(rows).to_csv(path, index=False); return path
