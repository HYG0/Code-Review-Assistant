# Final test evaluation — Hurdle Model (HybridCodeAuthorship)

**One-shot test evaluation** (результаты зафиксированы в `docs/validation/final_evaluation.json`). Frozen config sha256: `6e99a62642429b9e3ea8870b25ebace06142012043dca55333cd8cdb6ed37850`; headline population **clean_available**; bootstrap 2000 by independent groups.


## 1. Фактический состав обучения

| Компонент | Данные |
|---|---|
| Классификатор | HCA **V2_no_dup**, clean_available train+val: **10 147** строк (6 808 positives) |
| Условный регрессор | HCA **V1 positives**, clean_available train+val: **6 808** строк |
| Внешние датасеты | **не использовались** (SemEval-A Python, DroidCollection, HumanVsAICode, CodeMirage — только исследование) |
| Feature Schema | `hca-file-features-v2`, 43 признака (hash `a240d1a1…`) |
| Модели | LogReg L1 C=1.0, class_weight=None, calibration=none; FractionalLogit alpha=0 (L2 slopes, intercept без штрафа) |
| Порог | 0.44469561254735784 (только диагностика) |

## 2. Популяции оценки (test)

| Population | n | prevalence | coverage | Dummy median MAE | Dummy mean MAE | Исключения |
|---|---:|---:|---:|---:|---:|---|
| full | 2 680 | 0.6399 | 100 % | 0.1790 | 0.1864 | — |
| admissible_100k | 2 639 | 0.6442 | 98.5 % | 0.1796 | 0.1866 | 41 (parse/size/significance) |
| **clean_available** | **2 544** | **0.6682** | **94.9 %** | **0.1816** | **0.1873** | +95 generation_skip_suspect; NaN исключены |

## 3. Validation vs Test

| Метрика | Validation | Test (clean_available) |
|---|---:|---:|
| Classifier ROC-AUC | 0.7032 | **0.7082** |
| Classifier PR-AUC | 0.7916 (base 0.6347) | **0.8181** (base 0.6682) |
| Classifier Brier | 0.2022 | **0.1955** |
| Classifier LogLoss | 0.5883 | **0.5742** |
| Classifier ECE | 0.0300 | **0.0337** |
| Regressor MAE | 0.1398 | **0.1439** |
| Regressor R² | 0.3148 | **0.2489** |
| Hurdle MAE | 0.1497 | **0.1552** |
| Hurdle R² | 0.2824 | **0.2436** |
| Hurdle uplift vs Dummy median | 15.04 % | **14.54 % (C1 FAIL)** |

## 4. Классификатор p (n=2 544; positives 1 700 / negatives 844)

- ROC-AUC **0.7082**, CI 0.7082 [0.6915, 0.7242]
- PR-AUC **0.8181** (baseline 0.6682, uplift +0.1499); CI 0.8181 [0.8042, 0.8327]
- Brier **0.1955**, CI 0.1955 [0.1909, 0.2002]; LogLoss **0.5742**; ECE **0.0337**; slope 1.047, intercept -0.0467
- Confusion @ 0.4447: TP=1622, FP=695, TN=149, FN=78; recall 0.9541, precision 0.7000, F1 0.8076
- Dummy const-prior LogLoss 0.6354 (model 0.5742, −9.6 %); mean p 0.6712 vs ref prior 0.6709 (bias +0.0030); Brier dummy baseline 0.2217 (model 0.1955).

## 5. Условный регрессор r (positives n=1 700)

- MAE **0.1439** vs const-median **0.1708** (−15.7 %), const-mean 0.1723; paired ΔMAE −0.0269, CI n/a
- MSE 0.0334, RMSE 0.1827, R² **0.2489**, Spearman 0.4970, std ratio 0.520
- Continuous calibration: slope 0.961, intercept 0.0127, ECE 0.0172, bias -0.00077 CI [-0.0093; 0.0106]
- **B5 FAIL**: bucket (20,40 %] MAE 0.0784 vs const 0.0510 (хуже >10 %); остальные бакеты не хуже.

## 6. Hurdle q=p·r (n=2 544)

- MAE **0.1552** vs Dummy median **0.1816** (uplift 14.54 %), Dummy mean 0.1869; paired ΔMAE -0.0264 [-0.0306, -0.0222]
- MSE 0.0380, RMSE 0.1950, R² **0.2436** CI 0.2436 [0.2126, 0.2739], Spearman 0.4649, std ratio 0.481
- Декомпозиция: MAE classifier 0.1059, regressor 0.0962; sq shares 0.419/0.586; identity err 1.11e-16
- Ablations MAE: p·mean **0.1710** vs full **0.1552** (r-only и oracle-p — в `final_evaluation.json`)
- **C1 FAIL** (14.54 % < 15 %), **C5 FAIL** (A7), **C6 FAIL** (mean(q−ai_ratio) на ai_ratio<5 % = +0.1288).

## 7. Supplementary populations

- **full**: n=2680, prev=0.6399; CLF AUC 0.7188, AP 0.7937 (base 0.6399), Brier 0.1978; REG MAE 0.1440, R² 0.2489; Hurdle MAE 0.1541, R² 0.2241
- **admissible**: n=2639, prev=0.6442; CLF AUC 0.7166, AP 0.8014 (base 0.6442), Brier 0.1981; REG MAE 0.1439, R² 0.2489; Hurdle MAE 0.1542, R² 0.2419

## 8. Полностью человеческий / смешанный / почти полностью сгенерированный код (test headline)

| Тип | n | mean true ai_ratio | mean p | mean r | mean q | share p≥threshold | MAE q |
|---|---:|---:|---:|---:|---:|---:|---:|
| полностью человеческий (HumanCode) | 583 | 0.0000 | 0.5991 | 0.2598 | 0.1630 | 0.827 | 0.1630 |
| смешанный (<90 %) | 1692 | 0.3018 | 0.7090 | 0.3036 | 0.2246 | 0.954 | 0.1506 |
| почти полностью (≥90 %) | 8 | 0.9236 | 0.7339 | 0.3974 | 0.2979 | 1.000 | 0.6256 |

Полностью сгенерированных файлов в HCA практически нет (n=8 ≥0.9). На человеческих файлах mean p=0.599 и 82.7 % выше порога (систематическое завышение, prior-зависимость); q на почти полностью сгенерированных занижен (0.298 vs 0.924).

## 9. Acceptance gates

**Итог: PASS 22 / FAIL 7 / UNKNOWN 0 из 29; failed: A7_ai_ratio_lt_5pct, A7_ai_ratio_lt_10pct, B5, C1, C5, C6, D2.**

| Gate | Статус | Значение | Порог |
|---|---|---|---|
| A1 | PASS | 0.7082272790632841 | 0.65 |
| A2 | PASS | 0.1498873760444389 | 0.05 |
| A3 | PASS | 0.11832516939315119 | 0.1 |
| A4 | PASS | 0.0963543503720499 | 0.05 |
| A5 | PASS | 0.033743603166231005 | 0.05 |
| A6 | PASS | {'fold_wins': 5, 'delta_auc': 0.15938597713967106} | >=4/5 + CI>0 |
| A7_lt1pct | PASS | 0.635261509817197 | n/a |
| A7_ai_ratio_lt_5pct | FAIL | 0.5283568003967817 | 0.6 |
| A7_ai_ratio_lt_10pct | FAIL | 0.5656357247916326 | 0.6 |
| A8 | PASS | 0.15938597713967106 | 0.05 |
| A9 | PASS | 3 | 2 |
| A10 | PASS | {'threshold_frozen': True, 'selection_val_only': True} | both true |
| B1 | PASS | 0.1574118186869147 | 0.1 |
| B2 | PASS | 0.24893757558081586 | 0.0 |
| B3 | PASS | 0.4969680340400599 | 0.2 |
| B4 | PASS | {'std_ratio': 0.5196975796623727, 'slope': 0.9608739874195449, 'residual_bias': -0.0007675919914804902, 'bias_ | all |
| B5 | FAIL | False | PASS/FAIL |
| B6 | PASS | 3 | 2 |
| B7 | PASS | [0.02053371520523115, 0.8205465629935909, 0.03839052318612262, 0.7595198130640045] | (0,1) |
| C1 | FAIL | 0.14540519234047866 | 0.15 |
| C2 | PASS | 0.2436159375933138 | 0.0 |
| C3 | PASS | {'full': 0.15522447726990873, 'identity': True} | both |
| C4 | PASS | 2 | 2 |
| C5 | FAIL | False | A must pass |
| C6 | FAIL | {'classifier_calibrated': True, 'small_share_bias': 0.12879228027667752} | mean over-estimate <= 0 |
| D1 | PASS | {'static_slowdown': 0.08804857408785646, 'worker_e2e_s': 0.07451424602186307, 'latency_us': 694.229900254868,  | all |
| D2 | FAIL | {'passed': False, 'status_code': 200, 'analysis_status': 'insufficient_code', 'numbers_all_null': True} | 200/model_unavailable/null |
| D3 | PASS | {'passed': True, 'returncode': 0, 'passed_count': 364, 'method': 'subprocess python -m unittest discover -s te | returncode 0 |
| D4 | PASS | {'hash_ok': True, 'deps_ok': True, 'schema_ok': True, 'hashes': {'dataset': {'expected': 'fc9db012a248ed81ae4a | all hashes match |

## 10. Leave-one-model-out

- **gpt-oss-120b**: CLF AUC 0.5554 CI [0.4982; 0.6120], AP 0.8292; REG MAE 0.2071 (const-median 0.2314), R² -0.1557; Hurdle MAE 0.2386 (dummy median 0.2842), R² -0.4129
- **llama-4-scout**: CLF AUC 0.6565 CI [0.6013; 0.7144], AP 0.7938; REG MAE 0.1659 (const-median 0.1785), R² -1.8510; Hurdle MAE 0.1188 (dummy median 0.1101), R² -0.6256
- **llama-3.3-70b**: CLF AUC 0.7066 CI [0.6482; 0.7617], AP 0.9201; REG MAE 0.1326 (const-median 0.1345), R² 0.0020; Hurdle MAE 0.1617 (dummy median 0.2289), R² -0.2218

Перенос на невидимый генератор не гарантирован (gpt-oss CI включает 0.5).

## 11. Графики
- ROC/PR: `docs/validation/plots/final_test_roc_pr.png`
- Calibration: `docs/validation/plots/final_test_calibration.png`
- Confusion: `docs/validation/plots/final_test_confusion.png`
- Predicted vs actual: `docs/validation/plots/final_test_pred_vs_actual.png`
- Error by ai_ratio: `docs/validation/plots/final_test_error_by_ratio.png` (+ CSV)

## 12. Ограничения

1. **A7 FAIL:** ROC-AUC positives <5 % = 0.5284, <10 % = 0.5656 (порог 0.60) — не обещать детекцию малой доли.
2. **C1/B5/C6 FAIL:** Hurdle uplift 14.54 % < 15 %; bucket (20,40 %] хуже константы >10 %; q переоценивает малые доли на +0.129.
3. **Человеческий код:** mean p=0.599 на 583 HumanCode-строках, 82.7 % выше порога; вероятности prior-зависимы.
4. **Почти полностью сгенерированный код:** 8 строк ≥0.9 в test; q занижен (0.298 vs 0.924); полностью сгенерированных файлов в обучении нет.
5. **LOMM слабый:** gpt-oss AUC 0.555 [0.498; 0.612].
6. **Length proxy:** size-only AUC 0.549; без size-признаков −0.04 AUC.
7. **D2 FAIL** — фикстура <10 значимых строк даёт insufficient_code вместо model_unavailable (инфраструктура проверки, не модель; final не перезапускали).
8. **D1 proxy:** examples/lab.py; worker 74.5 мс, warm predict 694 µs, static slowdown 8.8 %.

## 13. Вывод

Классификатор: AUC 0.708, AP 0.818, Brier 0.195, ECE 0.034; условный регрессор: MAE 0.144 (−15.7 % к const), R² 0.249; Hurdle: MAE 0.155 (−14.5 % к Dummy median), R² 0.244. Однако **7/29 согласованных gates не выполнены** (A7×2, B5, C1, C5, C6, D2). Модель и пороги после test не менялись. Production-решение (полный Hurdle / только вероятность / доработка) — за пользователем.
