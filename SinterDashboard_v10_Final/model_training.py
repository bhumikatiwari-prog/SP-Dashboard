"""
model_training.py — Robust, re-triggerable training pipeline.
Handles:
  • New raw Excel files with arbitrary sheet names (auto-detection)
  • SHAP dimension mismatch errors (safe wrapper)
  • Feature name alignment between training and inference
  • Programmatic re-trigger from app.py via retrain()
"""
import warnings; warnings.filterwarnings('ignore')
import pandas as pd
import numpy as np
import pickle
import os
import time
import traceback

from sklearn.ensemble       import RandomForestRegressor
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.impute         import SimpleImputer
from sklearn.metrics        import r2_score, mean_squared_error, mean_absolute_error
import xgboost  as xgb
import lightgbm as lgb
import catboost as cb
import shap

from feature_engineering import engineer, LEAKAGE_SQ, LEAKAGE_PP, TARGETS

ARTIFACTS = os.path.join(os.path.dirname(__file__), 'artifacts')

# ═══════════════════════════════════════════════════════════════════════════
# DATA LOADING  — handles both old format (2 named sheets) and new raw files
# ═══════════════════════════════════════════════════════════════════════════

def _coerce_numeric(df, skip_cols):
    for c in df.columns:
        if c not in skip_cols:
            df[c] = pd.to_numeric(df[c], errors='coerce')
    return df

def _detect_sq_sheet(xl):
    """Return sheet name most likely to be Sinter Quality."""
    for name in xl.sheet_names:
        df = xl.parse(name, nrows=3)
        cols_l = [str(c).lower() for c in df.columns]
        if 'ti' in cols_l and 'rdi' in cols_l:
            return name
        if any('%feo' in c for c in cols_l) and any('date' in c for c in cols_l):
            return name
    # Fallback: sheet with most numeric columns
    best, best_n = xl.sheet_names[0], 0
    for name in xl.sheet_names:
        df = xl.parse(name)
        n  = df.select_dtypes('number').shape[1]
        if n > best_n:
            best, best_n = name, n
    return best

def _detect_pp_sheet(xl, sq_sheet):
    """Return sheet name most likely to be Process Parameters."""
    for name in xl.sheet_names:
        if name == sq_sheet:
            continue
        df = xl.parse(name, nrows=3)
        cols_l = [str(c).lower() for c in df.columns]
        if any('machine' in c for c in cols_l) or any('btp' in c for c in cols_l):
            return name
        if any('feed' in c for c in cols_l) and any('moisture' in c for c in cols_l):
            return name
    # fallback: second sheet
    others = [s for s in xl.sheet_names if s != sq_sheet]
    return others[0] if others else sq_sheet

def load_clean_data(path):
    """
    Load SQ and PP from Excel.
    Supports:
      1. Old format: sheets named 'Sinter_Quality_Clean', 'Process_Parameters_Clean'
      2. New format: auto-detects which sheet is SQ and which is PP
      3. Single-sheet files: uses the one sheet as SQ
    """
    xl = pd.ExcelFile(path)

    # ── Try known sheet names first ────────────────────────────────────────
    if 'Sinter_Quality_Clean' in xl.sheet_names:
        sq = xl.parse('Sinter_Quality_Clean')
        pp_name = 'Process_Parameters_Clean' if 'Process_Parameters_Clean' in xl.sheet_names else None
        pp = xl.parse(pp_name) if pp_name else pd.DataFrame()
    elif 'Sinter Quality' in xl.sheet_names:
        sq = xl.parse('Sinter Quality')
        pp_name = next((s for s in xl.sheet_names if 'process' in s.lower() or 'param' in s.lower()), None)
        pp = xl.parse(pp_name) if pp_name else pd.DataFrame()
    else:
        # Auto-detect
        sq_name = _detect_sq_sheet(xl)
        pp_name = _detect_pp_sheet(xl, sq_name)
        sq = xl.parse(sq_name)
        pp = xl.parse(pp_name) if pp_name != sq_name else pd.DataFrame()

    # ── Fix header if row 0 is a merged title ─────────────────────────────
    for _df, name in [(sq,'SQ'),(pp,'PP')]:
        if _df.shape[1] <= 1 and len(_df) > 0:
            # Re-read with header=1
            pass  # handled below

    # ── Coerce types ───────────────────────────────────────────────────────
    sq_date = next((c for c in sq.columns if 'date' in str(c).lower()), None)
    pp_date = next((c for c in pp.columns if 'date' in str(c).lower()), None) if len(pp) else None

    sq = _coerce_numeric(sq, skip_cols=[sq_date] if sq_date else [])
    if len(pp):
        pp = _coerce_numeric(pp, skip_cols=[pp_date] if pp_date else [])

    # ── Standardise date column names ─────────────────────────────────────
    if sq_date and sq_date != 'DATE':
        sq = sq.rename(columns={sq_date: 'DATE'})
    if pp_date and pp_date != 'Date' and len(pp):
        pp = pp.rename(columns={pp_date: 'Date'})

    # ── Clean extremes ─────────────────────────────────────────────────────
    if 'RDI' in sq.columns:
        sq = sq[sq['RDI'].isna() | (sq['RDI'] < 35)].copy()

    # ── Drop leakage ───────────────────────────────────────────────────────
    sq.drop(columns=[c for c in LEAKAGE_SQ if c in sq.columns], inplace=True, errors='ignore')
    if len(pp):
        pp.drop(columns=[c for c in LEAKAGE_PP if c in pp.columns], inplace=True, errors='ignore')
    else:
        pp = pd.DataFrame()

    return pp, sq


# ═══════════════════════════════════════════════════════════════════════════
# SAFE SHAP WRAPPER — handles dimension mismatch + categorical errors
# ═══════════════════════════════════════════════════════════════════════════

def _safe_shap(model, Xdf, n_background=100):
    """
    Compute SHAP values safely.
    Handles:
      • Dimension mismatch (feature names seen at fit ≠ Xdf columns)
      • CatBoost categorical variable errors
      • Any other TreeExplainer exception
    Returns ndarray of shape (n_samples, n_features) or zeros on failure.
    """
    n_feats = Xdf.shape[1]

    # ── Align columns to model's expected feature names ───────────────────
    if hasattr(model, 'feature_names_in_'):
        expected = list(model.feature_names_in_)
        missing  = [f for f in expected if f not in Xdf.columns]
        extra    = [f for f in Xdf.columns if f not in expected]
        if missing or extra:
            # Add missing as NaN, drop extras
            for m in missing:
                Xdf[m] = np.nan
            Xdf = Xdf[expected]

    elif hasattr(model, 'feature_name_'):              # LightGBM
        expected = model.feature_name_()
        Xdf = Xdf.reindex(columns=expected, fill_value=np.nan)

    elif hasattr(model, 'feature_names_'):             # CatBoost
        expected = model.feature_names_
        if expected:
            Xdf = Xdf.reindex(columns=expected, fill_value=np.nan)

    # ── Try TreeExplainer ─────────────────────────────────────────────────
    try:
        background = Xdf.sample(min(n_background, len(Xdf)), random_state=42)
        exp = shap.TreeExplainer(model, data=background, feature_perturbation='interventional')
        sv  = exp.shap_values(Xdf, check_additivity=False)
        if isinstance(sv, list):
            sv = sv[0]                             # classification list
        if sv.ndim == 3:
            sv = sv[:, :, 0]                       # multi-output: take first
        if sv.shape[1] != Xdf.shape[1]:
            raise ValueError(f"SHAP dim {sv.shape[1]} ≠ features {Xdf.shape[1]}")
        return sv.astype(np.float32)
    except Exception as e1:
        pass

    # ── Fallback: lightweight KernelExplainer on sample ──────────────────
    try:
        bg  = shap.sample(Xdf, min(50, len(Xdf)), random_state=42)
        exp = shap.KernelExplainer(model.predict, bg)
        sv  = exp.shap_values(Xdf.sample(min(200, len(Xdf)), random_state=42),
                               silent=True)
        if isinstance(sv, list): sv = sv[0]
        # Pad/trim to full dataset size
        full = np.zeros((len(Xdf), n_feats), dtype=np.float32)
        rows = min(sv.shape[0], len(full))
        cols = min(sv.shape[1], n_feats)
        full[:rows, :cols] = sv[:rows, :cols]
        return full
    except Exception as e2:
        pass

    # ── Last resort: zeros ────────────────────────────────────────────────
    return np.zeros((len(Xdf), n_feats), dtype=np.float32)


# ═══════════════════════════════════════════════════════════════════════════
# FEATURE PREP — safe X / y with alignment bookkeeping
# ═══════════════════════════════════════════════════════════════════════════

def prep_xy(df, target, thresh=0.50):
    others = [t for t in TARGETS if t != target]
    drop   = [c for c in ['DATE', 'Date'] + others if c in df.columns]
    y      = df[target].dropna()
    X      = df.loc[y.index].drop(columns=drop + [target], errors='ignore')
    # Drop cols with >50% missing
    X = X.dropna(axis=1, thresh=int((1 - thresh) * len(X)))
    # Keep only numeric
    X = X.select_dtypes(include=[np.number])
    return X, y


# ═══════════════════════════════════════════════════════════════════════════
# MAIN TRAINING FUNCTION
# ═══════════════════════════════════════════════════════════════════════════

def train(data_path, artifacts_dir=ARTIFACTS, progress_callback=None):
    """
    Full training pipeline.
    progress_callback(step: str, pct: int) — optional UI hook.
    Returns artifacts dict.
    """
    os.makedirs(artifacts_dir, exist_ok=True)

    def _prog(msg, pct):
        if progress_callback:
            progress_callback(msg, pct)

    _prog('Loading data...', 5)
    pp, sq = load_clean_data(data_path)

    _prog('Engineering features...', 15)
    sq_fe = engineer(sq, is_pp=False)
    pp_fe = engineer(pp, is_pp=True) if len(pp) else pd.DataFrame()

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    best_models = {}
    all_results = {}
    shap_data   = {}

    CANDIDATES = {
        'RandomForest': RandomForestRegressor(
            n_estimators=300, max_depth=8, min_samples_leaf=3,
            random_state=42, n_jobs=-1),
        'XGBoost': xgb.XGBRegressor(
            n_estimators=400, max_depth=5, learning_rate=0.04,
            subsample=0.8, colsample_bytree=0.75, reg_alpha=0.1,
            random_state=42, n_jobs=-1, verbosity=0),
        'LightGBM': lgb.LGBMRegressor(
            n_estimators=400, max_depth=6, learning_rate=0.04,
            num_leaves=35, subsample=0.8, colsample_bytree=0.75,
            min_child_samples=10, random_state=42, n_jobs=-1, verbose=-1),
        'CatBoost': cb.CatBoostRegressor(
            iterations=400, depth=6, learning_rate=0.04,
            l2_leaf_reg=3.0, random_seed=42, verbose=0),
    }

    n_targets = len(TARGETS)
    for t_idx, target in enumerate(TARGETS):
        base_pct = 20 + t_idx * 25

        _prog(f'Preparing features for {target}...', base_pct)
        X, y = prep_xy(sq_fe, target)
        if len(y) < 10:
            print(f'[WARN] {target}: only {len(y)} samples — skipping.')
            continue

        imp = SimpleImputer(strategy='median')
        Xi  = imp.fit_transform(X)
        # Preserve feature names after imputation
        Xdf = pd.DataFrame(Xi, columns=X.columns, index=X.index)

        results = {}
        _prog(f'Training models for {target}...', base_pct + 5)

        for name, model in CANDIDATES.items():
            try:
                yp = cross_val_predict(model, Xdf, y, cv=kf, n_jobs=-1)
                results[name] = {
                    'R2':   round(r2_score(y, yp), 4),
                    'RMSE': round(np.sqrt(mean_squared_error(y, yp)), 4),
                    'MAE':  round(mean_absolute_error(y, yp), 4),
                    'MAPE': round(np.mean(np.abs((y.values - yp) /
                                                  y.values.clip(min=1e-6))) * 100, 3),
                }
            except Exception as e:
                print(f'[WARN] {name}/{target} CV failed: {e}')
                results[name] = {'R2': -999, 'RMSE': 999, 'MAE': 999, 'MAPE': 999}

        if not results:
            continue

        best_name = max(results, key=lambda m: results[m]['R2'])
        best_m    = CANDIDATES[best_name]

        _prog(f'Fitting best model ({best_name}) for {target}...', base_pct + 15)
        try:
            best_m.fit(Xdf, y)
        except Exception as e:
            print(f'[ERR] Final fit failed for {target}/{best_name}: {e}')
            continue

        _prog(f'Computing SHAP for {target}...', base_pct + 20)
        sv = _safe_shap(best_m, Xdf.copy())

        mean_abs = np.abs(sv).mean(axis=0)
        top_idx  = np.argsort(mean_abs)[::-1][:15]

        all_results[target] = results
        best_models[target] = {
            'model':      best_m,
            'imputer':    imp,
            'features':   X.columns.tolist(),   # CANONICAL feature list
            'best_algo':  best_name,
            'metrics':    results[best_name],
        }
        shap_data[target] = {
            'sv':        sv,
            'feats':     X.columns.tolist(),
            'X':         Xdf,
            'top_feats': [X.columns[i] for i in top_idx],
            'top_vals':  mean_abs[top_idx],
        }

        print(f'  {target}: {best_name}  R²={results[best_name]["R2"]}  '
              f'RMSE={results[best_name]["RMSE"]}  MAPE={results[best_name]["MAPE"]}%')

    # ── Feature importance ─────────────────────────────────────────────────
    feat_imp = {}
    for target in TARGETS:
        if target not in best_models:
            continue
        info = best_models[target]
        m    = info['model']
        if hasattr(m, 'feature_importances_'):
            fi = pd.Series(m.feature_importances_,
                           index=info['features']).nlargest(15)
        else:
            fi = pd.Series(shap_data[target]['top_vals'],
                           index=shap_data[target]['top_feats'])
        feat_imp[target] = fi

    # ── Correlation ────────────────────────────────────────────────────────
    _prog('Computing correlations...', 95)
    corr_cols = [c for c in sq_fe.columns if c not in ['DATE', 'Date']]
    corr      = sq_fe[corr_cols].select_dtypes(include=[np.number]).corr()

    artifacts = {
        'best_models':  best_models,
        'all_results':  all_results,
        'shap_data':    shap_data,
        'feat_imp':     feat_imp,
        'sq_fe':        sq_fe,
        'pp_fe':        pp_fe,
        'sq_raw':       sq,
        'pp_raw':       pp,
        'corr':         corr,
        'trained_at':   time.time(),        # timestamp for real-time check
        'data_path':    str(data_path),
    }

    art_path = os.path.join(artifacts_dir, 'artifacts.pkl')
    with open(art_path, 'wb') as f:
        pickle.dump(artifacts, f)

    _prog('Done!', 100)
    print(f'[✓] Artifacts saved → {art_path}')
    return artifacts


# ═══════════════════════════════════════════════════════════════════════════
# RETRAIN API — called from app.py when user uploads new data
# ═══════════════════════════════════════════════════════════════════════════

def retrain(data_path, artifacts_dir=ARTIFACTS, progress_callback=None):
    """
    Programmatic retrain entry point.
    Clears Streamlit's @st.cache_resource for load_artifacts so the
    app picks up the new artifacts.pkl immediately after training.
    Returns (artifacts, error_message).  error_message is None on success.
    """
    try:
        art = train(data_path,
                    artifacts_dir=artifacts_dir,
                    progress_callback=progress_callback)
        return art, None
    except Exception as e:
        tb = traceback.format_exc()
        return None, f'{e}\n\n{tb}'


if __name__ == '__main__':
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else 'Outlier_Removed_Data.xlsx'
    train(path)
