"""Independent, file-based reproducibility checks for Bank Marketing Part 2.

Run after executing Bank_Marketing_Part2_Revised.ipynb on the real UCI data.
Does not connect to MySQL: the notebook already executes and verifies live SQL JOINs.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED = [
    'part2_logistic_coefficient_summary.csv',
    'part2_figure_07_logistic_coefficients.png',
    'part2_figure_08_validation_ap_and_lift.png',
    'part2_figure_09_threshold_tradeoff.png',

    'part2_financial_history_parameter_tests.csv', 'part2_data_splits.csv',
    'part2_validation_model_comparison.csv', 'part2_validation_with_baseline.csv',
    'part2_tuning_validation_comparison.csv','part2_original_models_validation.csv',
    'part2_hyperparameter_search.csv','part2_validation_threshold_comparison.csv',
    'part2_holdout_threshold_comparison.csv',
    'part2_holdout_metrics.csv', 'part2_holdout_model_comparison.csv',
    'part2_budget_scenarios.csv', 'part2_validation_permutation_importance.csv',
    'part2_demographic_sensitivity_validation.csv', 'part2_hypothesis_results.csv',
    'part2_holdout_hypothesis_details.csv', 'part2_model_test_predictions.csv',
    'part2_selected_model.joblib', 'part2_model_metadata.json', 'part2_quality_gate.json'
] + [
    f'part2_figure_{i:02d}_{label}.png'
    for i, label in enumerate([
        'validation_roc_pr', 'holdout_confusion', 'holdout_roc_pr',
        'holdout_calibration', 'budget_gains_lift', 'validation_importance'
    ], start=1)
]

missing = [name for name in REQUIRED if not Path(name).is_file()]
if missing:
    raise SystemExit('Missing generated outputs. Rerun the Part 2 notebook. Missing: ' + ', '.join(missing))

for name in REQUIRED:
    if Path(name).stat().st_size == 0:
        raise AssertionError(f'Output is empty: {name}')

with open('part2_quality_gate.json', encoding='utf-8') as handle:
    gate = json.load(handle)
with open('part2_model_metadata.json', encoding='utf-8') as handle:
    metadata = json.load(handle)

splits = pd.read_csv('part2_data_splits.csv')
assert splits['split'].tolist() == ['train', 'validation', 'test']
assert int(splits['records'].sum()) == 45211
assert int(splits['subscriptions'].sum()) == 5289
assert np.isclose(float(metadata['primary_budget_fraction']), 0.20)

predictions = pd.read_csv('part2_model_test_predictions.csv')
budgets = pd.read_csv('part2_budget_scenarios.csv')
metrics = pd.read_csv('part2_holdout_metrics.csv')
validation = pd.read_csv('part2_validation_model_comparison.csv')
tests = pd.read_csv('part2_hypothesis_results.csv')

assert len(predictions) == int(splits.loc[splits['split'].eq('test'), 'records'].iloc[0])
assert predictions['record_id'].is_unique
assert set(predictions['subscription_flag'].unique()) <= {0,1}
assert predictions['predicted_probability'].between(0, 1).all()
assert (predictions['predicted_subscription'] == predictions['predicted_probability'].ge(0.50).astype(int)).all()
assert set(predictions['baseline_prediction'].unique()) == {0}
assert len(budgets) == 3
assert set(budgets['budget_fraction_requested'].round(2)) == {.10,.20,.30}

n = len(predictions)
num_positive = int(predictions['subscription_flag'].sum())
for row in budgets.itertuples():
    share_pct = int(round(row.budget_fraction_requested*100))
    flag = f'selected_top_{share_pct}pct'
    k = int(np.ceil(row.budget_fraction_requested*n))
    assert int(row.selected_observations) == k
    assert int(predictions[flag].sum()) == k
    caught = int(predictions.loc[predictions[flag].eq(1), 'subscription_flag'].sum())
    assert caught == int(row.captured_historical_subscriptions)
    assert np.isclose(row.precision_at_k, caught/k)
    assert np.isclose(row.recall_at_k, caught/num_positive)
    assert np.isclose(row.lift_at_k, (caught/k)/(num_positive/n))

assert tests['hypothesis'].tolist() == ['H1','H2','H3','H4']
assert tests['p_value'].between(0,1).all()
assert tests['p_holm'].between(0,1).all()
assert (tests['p_holm'] >= tests['p_value']-1e-12).all()
assert metadata['selected_model'] == validation.iloc[0]['model']
assert 'Gradient Boosting (Tuned)' in validation['model'].values
assert len(pd.read_csv('part2_original_models_validation.csv')) == 3
search = pd.read_csv('part2_hyperparameter_search.csv')
assert len(search) == 7 and int(search['rank_test_score'].min()) == 1
assert len(metadata['tuned_gradient_boosting_parameters']) == 5
assert 'Gradient Boosting' in validation['model'].values
assert np.isclose(float(metadata['classification_threshold']), 0.50)
assert 0 < float(metadata['secondary_threshold_train_oof_f1']) < 1
assert (predictions['predicted_subscription_secondary_threshold'] ==
        predictions['predicted_probability'].ge(float(metadata['secondary_threshold_train_oof_f1'])).astype(int)).all()
assert metadata['selected_model'] in metrics['model'].values
assert (np.diff(validation['average_precision']) <= 1e-12).all()
assert gate['input_source_mode'] in {'mysql', 'csv'}
if gate['input_source_mode'] == 'csv':
    assert gate['mysql_publishing_reconciliation'] is False
else:
    assert isinstance(gate['mysql_publishing_reconciliation'], bool)
assert gate['holdout_rows'] == n
assert gate['selected_model'] == metadata['selected_model']

print(f"Source mode: {gate['input_source_mode']} | MySQL publish reconciled: {gate['mysql_publishing_reconciliation']}")
print('PASS: source splits, model selection, holdout scores, hypothesis p-values,')
print('      10/20/30% budget selections, output files and MySQL-audit metadata.')
print(f"Selected model: {metadata['selected_model']} | Test observations: {n:,} | Positive outcomes: {num_positive:,}")
print('Note: File integrity checks cannot independently certify modelling assumptions or causal impact.')
