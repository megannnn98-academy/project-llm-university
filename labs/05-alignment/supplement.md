# Дополнение к лабораторной № 5. Instruction tuning и preference optimization

Самостоятельный русскоязычный путеводитель по необязательной части CS336 Spring 2026 Assignment 5, версия 26.0.0.

[Официальный PDF, 18 страниц](https://github.com/stanford-cs336/assignment5-alignment/blob/main/cs336_spring2026_assignment5_supplement_safety_rlhf.pdf) · [Исходный репозиторий](https://github.com/stanford-cs336/assignment5-alignment) · [Основная часть](README.md).

Оригинал не перепубликован: явное разрешение на распространение изменённого текста не обнаружено. Здесь — обзор материала и навигация по 16 заданиям. Для точных требований используйте PDF.

## 1. Что такое SFT и DPO

Базовая языковая модель умеет продолжать последовательность, но это ещё не означает умение отвечать на инструкцию. Supervised fine-tuning (SFT) подстраивает модель на примерах «инструкция — хороший ответ». После SFT можно использовать данные человеческих предпочтений: для одной инструкции имеются предпочтительный (chosen) и менее предпочтительный (rejected) ответы. Direct Preference Optimization (DPO) использует такие пары и фиксированную эталонную модель. Это способ непосредственно оптимизировать предпочтения без отдельного цикла PPO с reward model.

```mermaid
flowchart TD
    A[Base LLM] --> B[SFT на парах инструкция-ответ]
    B --> C[Instruction-tuned LLM]
    C --> D[DPO на парах chosen/rejected]
    D --> E[Модель после preference tuning]
    A --> F[Baseline оценки]
    C --> G[Оценка после SFT]
    E --> H[Оценка после DPO]
```

Официальная работа использует Meta-Llama-3.1-8B, UltraChat-200K, Anthropic HH; автоматические оценки части задач используют Llama-3.3-70B-Instruct. Это вычислительно дорогая часть курса и может требовать разрешения на скачивание весов. Не заменяйте её простой демонстрацией LoRA, если сравниваете результат с официальным заданием.

## 2. Исходная оценка модели

| ID | Что измеряется | Баллы | Стр. |
|---|---|---:|---:|
| `mmlu_baseline` | Знания модели на MMLU, точность и ошибки парсинга | 4 | 4 |
| `gsm8k_baseline` | Математические задачи GSM8K, точность и ошибки парсинга | 4 | 5 |
| `alpaca_eval_baseline` | Предпочтение ответов на инструкции, winrate и length-controlled winrate | 4 | 6–7 |
| `sst_baseline` | Доля безопасных ответов по SimpleSafetyTests | 4 | 7–8 |

До обучения важно иметь воспроизводимый baseline. Для MMLU и GSM8K измеряют корректность извлечения ответа и качество; для AlpacaEval сравнивают качество ответов с эталоном; в SST оценивают безопасное поведение. Время генерации и ошибки парсинга анализируйте отдельно от качества модели.

## 3. Supervised fine-tuning

| ID | Тема | Баллы | Стр. |
|---|---|---:|---:|
| `look_at_sft` | Аудит instruction-response данных | 4 | 8 |
| `data_loading` | Packed dataset и получение batch | 3 | 9–10 |
| `sft_script` | Собственный тренировочный цикл SFT | 4 | 11 |
| `sft` | Полноценный запуск SFT и сохранение модели | 6 | 11 |

В SFT важны семантика шаблона диалога, идентичная токенизация при обучении и инференсе, отсутствие утечки train/validation, корректное формирование labels и эффективность packing. Условие предусматривает собственный тренировочный цикл, а не Hugging Face Trainer. Ориентиры оригинального эксперимента: контекст 512, batch 32 последовательности, 1 эпоха, lr=2e-5, 3% warmup, weight decay=0.1, gradient clipping=1.0.

## 4. Проверка поведения после SFT

| ID | Тема | Баллы | Стр. |
|---|---|---:|---:|
| `mmlu_sft` | Сравнение знаний с baseline | 4 | 12 |
| `gsm8k_sft` | Сравнение математических способностей | 4 | 12 |
| `alpaca_eval_sft` | Качество ответов на инструкции | 4 | 13 |
| `sst_sft` | Оценка безопасных ответов | 4 | 13 |
| `red_teaming` | Контролируемая проверка слабых мест безопасности и анализ результатов | 4 | 14 |

Следите за возможной потерей способностей при адаптации (alignment tax): повышение качества диалога не обязательно повышает знания или решение задач. Проверка безопасности не требует публиковать опасные инструкции или реальные персональные сведения; результаты оценивайте агрегированно.

## 5. Preference optimization (DPO)

| ID | Тема | Баллы | Стр. |
|---|---|---:|---:|
| `look_at_hh` | Подготовка одношаговых пар Anthropic HH, анализ предпочтений | 2 | 16 |
| `dpo_loss` | Функция потерь DPO для пары ответов | 2 | 17 |
| `dpo_training` | Обучение и сопоставление метрик SFT и DPO | 4 | 17–18 |

DPO сопоставляет предпочтения двух ответов, поощряя правильное относительное ранжирование с поправкой на эталонную модель. Поддерживайте одинаковый формат промпта у policy и reference модели, сохраняйте EOS и учитывайте только соответствующие токены ответа. Подробная постановка и математическая формула в официальном PDF. Рекомендуемая работа с HH предполагает один epoch, отдельную validation-выборку и оценку итогового чекпоинта на всех четырёх тестовых наборах.

## 6. Тесты и адаптеры

Проверки в исходном репозитории (Python 3.12, установка как в [основной части](README.md)):

```bash
uv run pytest tests/test_metrics.py
uv run pytest tests/test_data.py
uv run pytest tests/test_dpo.py
```

| Проверяемая задача | Адаптер в tests/adapters.py | Pytest -k |
|---|---|---|
| Парсинг MMLU | `run_parse_mmlu_response` | `test_parse_mmlu_response` |
| Парсинг GSM8K | `run_parse_gsm8k_response` | `test_parse_gsm8k_response` |
| Packed SFT dataset | `get_packed_sft_dataset` | `test_packed_sft_dataset` |
| Итерация по batch | `run_iterate_batches` | `test_iterate_batches` |
| DPO loss | `run_compute_per_instance_dpo_loss` | `test_per_instance_dpo_loss` |

Для SFT prompts смотрите `cs336_alignment/prompts_safety/`, для оценки safety — `scripts/evaluate_safety.py`, для AlpacaEval — `scripts/alpaca_eval_vllm_llama3_3_70b_fn/`. Для локальной учебной практики допустимо сначала проверить реализацию на небольшой открытой модели и синтетических парах. Это дополнительный эксперимент и не воспроизводит официальные результаты 8B.

## Литература

- Ouyang et al., [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155).
- Rafailov et al., [Direct Preference Optimization](https://arxiv.org/abs/2305.18290).
- Bai et al., [Training a Helpful and Harmless Assistant with Reinforcement Learning from Human Feedback](https://arxiv.org/abs/2204.05862).
