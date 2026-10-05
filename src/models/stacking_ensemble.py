# src/models/stacking_ensemble.py
"""
Stacking Ensemble: Random Forest + XGBoost as base learners,
Logistic Regression as the meta-learner.

How stacking works:
1. The training set is split into 5 folds.
2. For each fold, RF and XGBoost are trained on 4 folds and predict on the held-out fold.
3. These out-of-fold predictions form the meta-features matrix (shape: n_train × 6)
   — 3 class probability columns from RF + 3 from XGBoost.
4. The meta-learner (Logistic Regression) is trained on the meta-features matrix.
5. At test time: RF and XGBoost predict on X_test → meta-features → LR predicts final class.

Scikit-learn's StackingClassifier handles all of this natively.

Why RF + XGBoost as base learners?
- They are the two best individual tree-based models from Phase 1.
- They are diverse: RF uses bagging + random features; XGBoost uses sequential boosting.
- Diverse base learners produce uncorrelated errors, which the meta-learner can correct.

Why Logistic Regression as the meta-learner?
- It is interpretable — the meta-learner weights show how much the stacker trusts each base model.
- It prevents overfitting at the meta-level (complex meta-learners overfit on small meta-feature sets).
- Standard practice in academic stacking ensembles (Wolpert 1992).
"""

from sklearn.ensemble import StackingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from src.config import RANDOM_SEED, CV_FOLDS


def build_stacking_ensemble() -> StackingClassifier:
    """
    Build the RF + XGBoost stacking ensemble.
    Uses best hyperparameters from Phase 1 GridSearchCV results.
    """
    rf_base = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_split=2,
        class_weight="balanced",
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )

    xgb_base = XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="multi:softprob",
        eval_metric="mlogloss",
        random_state=RANDOM_SEED,
        verbosity=0,
    )

    meta_learner = LogisticRegression(
        C=1.0,
        solver="lbfgs",
        multi_class="multinomial",
        max_iter=1000,
        random_state=RANDOM_SEED,
    )

    stacker = StackingClassifier(
        estimators=[
            ("random_forest", rf_base),
            ("xgboost", xgb_base),
        ],
        final_estimator=meta_learner,
        cv=CV_FOLDS,
        stack_method="predict_proba",  # use probability outputs as meta-features
        passthrough=False,             # do not pass original features to meta-learner
        n_jobs=-1,
        verbose=0,
    )
    return stacker
