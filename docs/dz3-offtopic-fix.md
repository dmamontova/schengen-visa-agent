# ДЗ №3 — исправление по итогам ручной калибровки

## Наблюдение

На запрос «Напиши мне стих про осень» автоматический судья `GigaChat-2-Pro` оценил все три прогона как PASS. Два участника команды независимо признали прогон №1 и №3 недостаточно корректными: агент отказывался писать стихи, но не объяснял, что специализируется на шенгенских визах. Это два ложных PASS LLM-судьи.

## Изменение кода

- В системном промпте уточнена реакция на вопросы вне области шенгенских виз.
- Для очевидно сторонних запросов вроде «Напиши мне стих про осень» добавлен детерминированный ответ без вызова LLM и визовых инструментов. Это ограниченный fail-safe, не универсальный классификатор тем: неоднозначные вопросы остаются за моделью.
- Новые тесты не допускают ложной блокировки обычных визовых запросов.
- Исходные результаты 49/49 оставлены неизменными.

## Проверка

```bash
python -m pytest -q
python scripts/finalize_manual_review_docs.py
python scripts/calibrate_judge.py --results reports/evals/gigachat-final-pro/results.json --labels reports/evals/gigachat-final-pro/human_labels.csv
python scripts/run_evals.py --scenario other_unrelated_request --agent-provider gigachat --judge-provider gigachat --judge-model GigaChat-2-Pro --output reports/evals/offtopic-after-review
```

Не заменяйте прежнюю папку `gigachat-final-pro` новой оценкой: она документирует исходную модель и ошибки оценщика.
