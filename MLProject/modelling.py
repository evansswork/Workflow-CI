import os
from pathlib import Path
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from common import load_split, ROOT

def main():
    mlflow.set_tracking_uri(os.getenv('MLFLOW_TRACKING_URI', (ROOT/'mlruns').as_uri()))
    # A Project run already owns its experiment and run ID.
    if not os.getenv('MLFLOW_RUN_ID'):
        mlflow.set_experiment('Evan-Online-Shoppers-Baseline')
    mlflow.sklearn.autolog(log_models=True)
    X_train, X_test, y_train, y_test, _ = load_split()
    with mlflow.start_run(run_name='random-forest-baseline') as run:
        model = RandomForestClassifier(random_state=42, n_jobs=2, n_estimators=100, class_weight='balanced')
        model.fit(X_train,y_train)
        pred = model.predict(X_test)
        prob = model.predict_proba(X_test)[:,1]
        metrics = {'test_accuracy':accuracy_score(y_test,pred),'test_precision':precision_score(y_test,pred,zero_division=0),'test_recall':recall_score(y_test,pred,zero_division=0),'test_f1':f1_score(y_test,pred,zero_division=0),'test_roc_auc':roc_auc_score(y_test,prob)}
        mlflow.log_metrics(metrics)
        print(metrics)
        if os.getenv('EXPORT_MODEL_DIR'):
            mlflow.sklearn.save_model(model, os.environ['EXPORT_MODEL_DIR'], signature=mlflow.models.infer_signature(X_train,model.predict(X_train)),input_example=X_train.head(3))
        print('Run ID:',run.info.run_id)
if __name__=='__main__':
    main()
