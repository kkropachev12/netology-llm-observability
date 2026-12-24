# netology-llm-observability

Учебный репозиторий курса «Инженерия больших языковых моделей».

- [3608721 — Наблюдаемость LLM с Langfuse](3608721-langfuse/README.md)

## Результат живого запуска 23 декабря 2026 года

Langfuse 3.227.1, SDK 5.3.0. Ноутбук выполнил все пять заданий, 9 из 9 кодовых ячеек, 0 ошибок. API подтвердил 111/111 трасс, шесть из шести версий пяти промптов, 2/2 нативных запуска датасета по 8 элементов и 86/86 оценок.

Учтено 127 вызовов моделей, 16155 входных и 29167 выходных токенов; расчётная стоимость **$0.010951990** при лимите $0.10. По учёту сумма расходов без подтверждения составляет $0.000000000.

| Модель | Задание 1: средняя задержка, мс | Задание 1: USD за 10 вызовов | Задание 5: формат / implicit / судья | Проход |
|---|---:|---:|---|---:|
| `gpt-6-luna` | 3933.7 | 0.001973800 | 0.937500 / 0.953560 / 0.753125 | 75% |
| `deepseek/deepseek-v4.1-flash-1214` | 1516.4 | 0.000293581 | 0.937500 / 1.000000 / 0.736875 | 50% |

- Задание 2. Среднее качество логических версий v1/v2/v3 — 0.92 / 1.00 / 1.00, по пять запросов на версию.
- Задание 3. A/B-оценки — 3.293 и 5.000, по 15 запросов. Welch p = 3.2758725e-07, 95% ДИ разницы A − B [-2.112; -1.301].
- Задание 4. По 30 вызовам DeepSeek минимальный лексический разброс при temperature=0.2, максимальный при 0.7, минимальная медианная задержка при max_tokens=80.

В оценке используется один общий судья `gpt-6-luna`; цена по API usage включает его вызовы. Подробные методы, результаты A/B и sweep параметров приведены в README задания.

- [Ноутбук](3608721-langfuse/notebooks/3608721_langfuse_observability.ipynb)
- [Численные результаты](3608721-langfuse/artifacts/experiment_results.json)
- [Сводка выгрузки из Langfuse API](3608721-langfuse/artifacts/langfuse_snapshots/summary.json)

## Интерфейс Langfuse

![Таблица трасс](3608721-langfuse/artifacts/screenshots/01_traces_table.png)

![Детали трассы](3608721-langfuse/artifacts/screenshots/02_trace_detail_waterfall.png)

![Версии промптов](3608721-langfuse/artifacts/screenshots/03_prompts_versions.png)

![Запуски датасета](3608721-langfuse/artifacts/screenshots/04_datasets_runs.png)

![Оценки](3608721-langfuse/artifacts/screenshots/05_scores.png)

## Графики заданий

![Сравнение базовых трасс](3608721-langfuse/artifacts/charts/task1.png)

![Сравнение версий промптов](3608721-langfuse/artifacts/charts/task2.png)

![A/B-тест](3608721-langfuse/artifacts/charts/task3.png)

![Параметры генерации](3608721-langfuse/artifacts/charts/task4.png)

![Evaluation SaaS Support Triage](3608721-langfuse/artifacts/charts/task5.png)

Проверка артефактов: все пять скриншотов Langfuse имеют размер 1440×900, пять графиков и пять API-снимков обновлены. Offline pytest — 42 passed; Ruff — All checks passed.
