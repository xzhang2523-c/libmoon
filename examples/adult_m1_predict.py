"""Inference-only raw Adult CSV consumption; no fitting or training."""
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
from libmoon.model.adult_m1_predictor import AdultM1Predictor

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle',type=Path,required=True);p.add_argument('--csv',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--batch-size',type=int,default=128)
    a=p.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.backends.mkldnn.enabled=False;torch.backends.nnpack.set_flags(False)
    a.output.mkdir(parents=True,exist_ok=False)
    predictor=AdultM1Predictor.load(a.bundle);result=predictor.predict(pd.read_csv(a.csv),batch_size=a.batch_size)
    np.savez(a.output/'predictions.npz',**{k:result[k] for k in ['logits','probabilities','predicted_labels','row_positions']})
    (a.output/'RESULT.json').write_text(json.dumps(dict(status='inference_complete',rows=len(result['logits']),
        case=predictor.metadata['case'],batch_size=a.batch_size,unknown_categories=result['unknown_category_counts'],
        training_updates=0,preprocessor_fits=0,labels_required=False,sensitive_attribute_required=False),indent=2),encoding='utf-8')

if __name__=='__main__':main()
