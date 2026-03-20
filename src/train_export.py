from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

from src.preprocess import carregar_base, preparar_dados_modelo


def main() -> None:
    df = carregar_base()
    df_ml, x_cols = preparar_dados_modelo(df)

    treino = df_ml[df_ml["ano"] == 2022].copy()
    teste = df_ml[df_ml["ano"] == 2023].copy()

    X_train = treino[x_cols]
    y_train = treino["alvo_risco_queda"]

    X_test = teste[x_cols]
    y_test = teste["alvo_risco_queda"]

    imputer = SimpleImputer(strategy="median")
    X_train_imputed = imputer.fit_transform(X_train)
    X_test_imputed = imputer.transform(X_test)

    modelo_rf = RandomForestClassifier(
        n_estimators=150,
        max_depth=10,
        random_state=42,
        class_weight={0: 1, 1: 5},
    )
    modelo_rf.fit(X_train_imputed, y_train)

    limiar = 0.2
    y_prob = modelo_rf.predict_proba(X_test_imputed)[:, 1]
    y_pred_ajustado = (y_prob >= limiar).astype(int)

    print("\n=== AVALIAÇÃO - PREVISÃO DE QUEDA DE DESEMPENHO ===")
    print(classification_report(
        y_test,
        y_pred_ajustado,
        target_names=["Estável/Melhorou (0)", "Queda no Desempenho (1)"]
    ))
    print("ROC AUC:", round(roc_auc_score(y_test, y_prob), 4))
    print("Matriz de confusão:")
    print(confusion_matrix(y_test, y_pred_ajustado))

    bundle = {
        "model": modelo_rf,
        "imputer": imputer,
        "threshold": limiar,
        "feature_names": x_cols,
        "metrics": {
            "accuracy_threshold_0_2": float((y_pred_ajustado == y_test).mean()),
            "roc_auc": float(roc_auc_score(y_test, y_prob)),
        },
    }

    joblib.dump(bundle, ROOT / "modelo_risco.pkl")
    joblib.dump(x_cols, ROOT / "colunas_modelo.pkl")
    print("\nArquivos exportados com sucesso:")
    print("-", ROOT / "modelo_risco.pkl")
    print("-", ROOT / "colunas_modelo.pkl")


if __name__ == "__main__":
    main()
