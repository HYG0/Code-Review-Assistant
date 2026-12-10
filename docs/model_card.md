# Модель оценки AI-авторства кода — Model Card

**Версия:** 1.0.0 (`hca-classifier-v1` + `hca-fractional-logit-v1`, Hurdle `hca-hurdle-v1`)
**Статус:** baseline V1. Финальная оценка выполнена один раз; модель **не готова к production-релизу**.
Дальнейшая доработка ведётся в ветке `feature/ai-slop-ml-v2`; текущая ветка — зафиксированный baseline.

## 1. Назначение

Статическая (без выполнения кода) оценка для Python-файла:

- `ai_probability = p = P(есть хотя бы одна AI-размеченная строка)` — основной показатель;
- `conditional_ai_ratio = r = E[ai_ratio | есть AI-строки]` — только API, исследовательское поле;
- `estimated_ai_ratio = q = p · r` — вторичный показатель отчёта.

Модель не определяет авторство, не доказывает использование ИИ и не должна использоваться для
автоматических обвинений, штрафов или оценки качества работы.

## 2. Данные

| Компонент | Данные |
| --- | --- |
| Источник | HybridCodeAuthorship (Capital One Research, Apache-2.0 на репозиторий) |
| Классификатор | V2_no_dup, clean_available, train+val: 10 147 строк (6 808 positives) |
| Условный регрессор | V1 positives, clean_available, train+val: 6 808 строк |
| Полностью сгенерированные файлы | практически отсутствуют в HCA (в test 8 строк с ai_ratio ≥ 0.9) |
| Внешние датасеты | **не использовались**: SemEval-A Python, DroidCollection, HumanVsAICode, CodeMirage исследованы, но в обучение не входили |

## 3. Признаки

Feature Schema `hca-file-features-v2` — 43 числовых признака (AST, Ruff/Radon-метрики, лексика,
структура, комментарии, энтропия идентификаторов, однородность стиля функций), рассчитанные общим
экстрактором offline/online. Schema hash: `a240d1a19c2b6b8d5152249593187718f9c56f2797f52fc660bc73bbec760f7b`.

## 4. Модели и конфигурация

| Компонент | Конфигурация |
| --- | --- |
| Классификатор | LogisticRegression, L1, C=1.0, class_weight=None, calibration=none |
| Условный регрессор | Fractional Logistic Regression, alpha=0, L2 только на slopes, intercept без штрафа, file-level |
| Hurdle | `q = p · r`, клип [0,1] |
| Порог классификации | 0.444695 (только диагностика; продукт возвращает вероятность) |
| Random seed | 42 |
| Frozen config | `docs/validation/frozen_config.json`, sha256 `6e99a626…` |
| Артефакты | `models/classifier.joblib`, `models/regressor.joblib`, `models/metadata.json` |

## 5. Результаты финальной оценки (test, headline population clean_available, n=2 544)

| Метрика | Значение |
| --- | ---: |
| Classifier ROC-AUC | 0.7082 (CI 0.6915–0.7242) |
| Classifier PR-AUC | 0.8181 (baseline 0.6682) |
| Classifier Brier | 0.1955 |
| Classifier LogLoss | 0.5742 |
| ECE / calibration slope | 0.0337 / 1.047 |
| Confusion @0.4447 | TP 1622, FP 695, TN 149, FN 78 |
| **FPR / Specificity** | **82.35 % / 17.65 %** |
| **Balanced Accuracy / MCC** | **56.53 % / 0.216** |
| Regressor MAE (positives) | 0.1439 (const-median 0.1708) |
| Regressor R² | 0.2489 |
| Hurdle MAE / R² | 0.1552 / 0.2436 |
| Hurdle uplift vs Dummy median | 14.54 % |

Acceptance gates: **PASS 22 / FAIL 7 / UNKNOWN 0 из 29**. Не выполнены: A7 (<5 % AUC 0.5284;
<10 % AUC 0.5656), B5 (bucket 20–40 % хуже константы >10 %), C1 (uplift <15 %), C5 (A7),
C6 (переоценка малых долей +0.1288), D2 (инфраструктурная фикстура). D1: static slowdown 8.8 %,
worker E2E 74.5 мс, warm predict 694 µs. Подробно — `docs/validation/final_report.md`.

## 6. Известные проблемы (решаются в V2)

1. **Высокий FPR при рабочем пороге** — 82.35 % (balanced accuracy 56.53 %, MCC 0.216);
   вероятности плохо разделяют human/mixed на выбранном пороге.
2. **A7 не выполнен** — надёжное обнаружение малой доли AI-кода отсутствует; не обещать в продукте.
3. **Hurdle систематически переоценивает малые доли и недооценивает большие** (`q − ai_ratio`:
   на <5 % в среднем +0.129; на 8 почти полностью сгенерированных объектах q=0.298 vs 0.924).
4. **Нет полностью сгенерированных файлов в обучении** (HCA — смешанное авторство), из-за чего
   крайние значения ai_ratio плохо покрыты.
5. **LOMM слабый:** для held-out gpt-oss ROC-AUC 0.555 (CI 0.498–0.612); перенос на новые LLM
   не гарантирован.
6. **Внешние датасеты не использованы** — SemEval-A Python и др. исследованы, но обучение только на HCA.
7. **Длина файла — частичный прокси** (size-only ROC-AUC ≈0.549; удаление size-коррелированных
   признаков снижает AUC ~0.04).
8. **Prior-зависимая калибровка:** на 583 полностью человеческих HumanCode mean p=0.599,
   82.7 % выше порога; абсолютные вероятности зависят от распределения HCA.
9. **Технические:** 5 all-NaN/20 any-NaN строк исключены из clean_available; D2-проверка деградации
   требует исправления фикстуры; D1 измерен на `examples/lab.py` (proxy).
10. Smoke-тест на полностью AI-файлах (вне test) показал широкий разброс:
    p 0.25–0.77, q 0.03–0.38 — модель чувствительна к стилю.

## 7. Ограничения применения

- Только Python, file-level; статические признаки, без семантики/эмбеддингов.
- Оценка вероятности зависит от приора обучающей выборки; для другого распределения кода
  абсолютная калибровка не гарантируется.
- Не использовать как доказательство AI-авторства или основание для санкций.

## 8. Воспроизведение

```bash
python -m training.download_dataset
python -m training.prepare_dataset
python -m training.prepare_features
python -m training.train_classifier
python -m training.train_regressor
python -m training.evaluate --split val
```

Финальная one-shot оценка воспроизводится только при наличии исходного frozen config и артефактов;
**не переобучать и не подбирать параметры на старом test**.

## 9. Дальнейшая работа

- Ветка `feature/ai-slop-ml-v2`: использование SemEval-2026 Task 13 Subtask A Python как источника
  обучения, исследование Subtask C (mixed authorship), добавление полностью AI-объектов с target=1
  для регрессора после проверки семантики, новые признаки (локальные/функциональные, TF-IDF,
  n-grams), сравнение нелинейных моделей, метрики с приоритетом FPR/specificity/BA/MCC,
  новая независимая финальная выборка.
- Существующая production-интеграция не меняется до согласования результатов V2.
