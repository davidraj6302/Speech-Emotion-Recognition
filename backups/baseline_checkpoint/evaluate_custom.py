from pathlib import Path
import argparse
import pandas as pd
import joblib
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from src_features import extract_features
from dataset_utils import load_custom_manifest
ROOT=Path(__file__).resolve().parent

def main():
    parser=argparse.ArgumentParser(description='Evaluate EmoDB model on labelled English/Telugu clips')
    parser.add_argument('--csv',default=str(ROOT/'data'/'custom_audio'/'labels.csv'))
    args=parser.parse_args()
    model_path=ROOT/'models'/'best_model.joblib'
    if not model_path.exists(): raise SystemExit('Train first: python train.py')
    rows=load_custom_manifest(args.csv); model=joblib.load(model_path)
    X=[extract_features(audio_path=p) for p,_ in rows]; y=[lab for _,lab in rows]; pred=model.predict(X)
    print('Custom recordings:',len(y),'Accuracy:',round(accuracy_score(y,pred),4))
    print(classification_report(y,pred,zero_division=0)); labels=sorted(set(y)|set(pred)); print('Labels:',labels); print(confusion_matrix(y,pred,labels=labels))
    pd.DataFrame({'filepath':[str(p) for p,_ in rows],'true_emotion':y,'predicted_emotion':pred}).to_csv(ROOT/'reports'/'custom_language_evaluation.csv',index=False)
    print('Saved reports/custom_language_evaluation.csv')
if __name__=='__main__': main()
