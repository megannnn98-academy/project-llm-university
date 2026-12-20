# Лабораторная № 5. Дообучение LLM с подкреплением (Reasoning RL)

Русскоязычный **учебный путеводитель** по CS336 Assignment 5, весна 2026, версия 26.0.0. Авторы оригинала: CS336 Staff, Stanford University.

[Официальное задание, 39 страниц (PDF)](https://github.com/stanford-cs336/assignment5-alignment/blob/main/cs336_spring2026_assignment5_alignment.pdf) · [Каркас и тесты](https://github.com/stanford-cs336/assignment5-alignment) · [Дополнение SFT и DPO](supplement.md).

В исходном репозитории пятой работы не обнаружена лицензия, явно разрешающая перепубликацию материалов, поэтому здесь — самостоятельное объяснение тем, навигация по всем 28 оцениваемым заданиям, их баллы и интерфейсы тестов. Это не полный перевод исходного текста; точные условия, математические задачи и требования к сдаче следует читать в оригинальном PDF. PDF и код оригинала в этом репозитории не копируются.

## 1. Что нужно освоить

После pretraining модель лишь предсказывает следующий токен. Чтобы повысить вероятность правильных решений конкретной задачи, используют post-training с обратной связью о качестве ответа. В данной работе базовая модель [OLMo-2-0425-1B](https://huggingface.co/allenai/OLMo-2-0425-1B) решает школьные текстовые задачи из GSM8K.

Два режима обучения:

- SFT (supervised fine-tuning): имеются готовые качественные ответы, модель учится их воспроизводить.
- RL (reinforcement learning): для вопроса модель генерирует собственные ответы; функция награды оценивает их, не обязательно предоставляя эталонный ход решения. Параметры изменяются, чтобы повысить ожидаемый reward.

Основная работа посвящена RL, в том числе GRPO, Dr. GRPO, RFT, MaxRL и off-policy вариантам. Отдельное [необязательное дополнение](supplement.md) посвящено SFT, DPO и оценке поведения ассистента.

## 2. Подготовка и работа с тестами

```bash
git clone https://github.com/stanford-cs336/assignment5-alignment.git
cd assignment5-alignment
uv sync
uv run pytest tests/test_grpo.py
```

Используйте Python 3.12 (см. `pyproject.toml`). Для ускоренных экспериментов исходный проект предлагает дополнительную группу зависимостей:

```bash
uv sync --extra gpu --no-install-package flash-attn
uv sync --extra gpu
```

Это режим Linux x86-64 с совместимой CUDA и GPU; версия PyTorch и зависимости определяются upstream. CPU подходит для разработки небольших компонентов и части проверок. Скачивание весов и реальные эксперименты существенно тяжелее.

- `cs336_alignment/` — место для вашей реализации.
- `cs336_alignment/vllm_utils.py` — инфраструктура генерации и синхронизации весов.
- `cs336_alignment/drgrpo_grader.py` — функция проверки ответов.
- `cs336_alignment/prompts/` — шаблоны промптов.
- `data/gsm8k/train.jsonl`, `data/gsm8k/test.jsonl` — обучающие и проверочные примеры.
- `tests/adapters.py`, `tests/test_grpo.py` — интерфейсы и обязательные тесты.

Сохраняйте код, конфигурации, графики, seeds, ответы на вопросы и результат тестов. Не используйте ИИ для реализации оцениваемых решений: оригинальный курс разрешает только объяснение концепций и справку по API.

## 3. Основные понятия

### Промптинг и оценка

Zero-shot подаёт задачу без примеров; few-shot показывает несколько пар вход–выход; Chain-of-Thought задаёт формат промежуточного рассуждения. Разделяйте ошибку решения и ошибку извлечения ответа из сгенерированного текста. Слишком строгий parser способен занизить качество модели, поэтому важен ручной аудит.

### Policy gradient и GRPO

Policy — распределение вероятностей следующего токена, задаваемое языковой моделью. Rollout — ответ, целиком сгенерированный из этого распределения. Для одного вопроса GRPO рассматривает группу из G различных ответов. Их числовые награды сопоставляются, чтобы определить относительное качество. Нормированы могут быть reward/advantage и вклад отдельных последовательностей. Baseline помогает уменьшать дисперсию оценки градиента, но конкретный выбор нормировки изменяет поведение алгоритма.

```mermaid
flowchart TD
    A[Батч вопросов] --> B[Генерация G ответов на вопрос]
    B --> C[Вычисление reward]
    C --> D[Advantage внутри группы]
    D --> E[Log-prob токенов ответа]
    E --> F[Policy-gradient loss]
    F --> G[Backward и optimizer step]
    G --> H[Синхронизация весов и следующая генерация]
    H --> B
```

Ключевые тензоры: input_ids — входные токены; labels — целевые токены, сдвинутые относительно входа; response_mask — маска только токенов ответа. Контекст и padding не должны попадать в целевую часть потерь. Следите за точным соответствием индексов и проверяйте на минимальных примерах. Вероятности токенов определяют вероятность целого ответа; в логарифмическом представлении произведение превращается в сумму.

### On-policy и off-policy

On-policy использует выборку от текущей модели. Off-policy позволяет повторно использовать ранее сгенерированные примеры, но распределение, из которого получены ответы, отличается от обновлённой модели. Для компенсации различий применяются отношения вероятностей (importance weights). Clipping ограничивает влияние чрезмерно больших или малых отношений; GSPO рассматривает коэффициент на уровне последовательности, а не отдельного токена. Эти подходы исследуются сравнительными экспериментами.

## 4. Карта обязательных заданий

В таблицах приведены короткие ориентиры, а не воспроизведённые условия. Страницы и баллы сверены с оригиналом. Откройте соответствующий раздел PDF перед выполнением.

### 4.1. Базовые метрики и теория

| ID | Что изучать / результат для самопроверки | Баллы | Стр. |
|---|---|---:|---:|
| `prompting_baselines` | Сопоставление трёх шаблонов генерации GSM8K, анализ правильности и формата ответов | 5 | 7 |
| `baseline_calcs` | Дисперсия градиентной оценки для бинарной политики, роль постоянного baseline; выводы самостоятельно | 5 | 10–11 |

### 4.2. Компоненты стандартного GRPO

| ID | Объект реализации | Баллы | Стр. |
|---|---|---:|---:|
| `tokenize_prompt_and_output` | Токенизация вопроса/ответа, causal labels и response_mask | 1 | 14–15 |
| `get_response_log_probs` | Log-prob целевых токенов и необязательная энтропия | 1 | 15–16 |
| `compute_rollout_rewards` | Награды за сгенерированные ответы и статистика | 1 | 16–17 |
| `compute_group_normalized_rewards_grpo` | Нормировка наград в группе GRPO | 1 | 17–18 |
| `compute_policy_gradient_loss_on_policy` | Потери policy gradient в on-policy режиме | 1 | 19–20 |
| `aggregate_loss_across_microbatch_sequence` | Агрегирование по токенам и последовательностям с маской | 0.5 | 20–21 |
| `grpo_train_step_standard_on_policy` | Один шаг обновления с microbatch и gradient accumulation | 5 | 22–24 |

**Команды проверки отдельных компонентов:**

```bash
uv run pytest -k test_tokenize_prompt_and_output
uv run pytest -k test_get_response_log_probs
uv run pytest -k test_compute_rollout_rewards
uv run pytest -k test_compute_group_normalized_rewards_grpo
uv run pytest -k test_compute_policy_gradient_loss_on_policy
uv run pytest -k test_aggregate_loss_across_microbatch_sequence
uv run pytest -k test_grpo_train_step_standard_on_policy
```

### 4.3. Эксперименты стандартного GRPO

| ID | Тема | Баллы | Стр. |
|---|---|---:|---:|
| `grpo_experiments_standard_on_policy` | Тренировочный скрипт, эксперименты OLMo + GSM8K | 10 | 25 |
| `grpo_learning_rate` | Поиск устойчивой скорости обучения | 3 | 26 |
| `grpo_prompt_ablation` | Эксперимент с шаблонами промптов | 3 | 26 |

Официальный базовый эксперимент: OLMo-2-0425-1B, group_size=8, rollout_batch_size=train_batch_size=256 **ответов**, gradient_accumulation_steps=32, learning_rate=1e-5, sampling_max_tokens=512, 200 rollout-шагов. Статистика оценивается по четырём независимым запускам; целевая средняя validation accuracy не ниже 25%. Детальный протокол и бюджеты — на стр. 24–26.

Отслеживайте не только accuracy, но также gradient norm, энтропию токенов, train/validation reward, format reward и длину ответа. Для сравнения алгоритмов нужны разброс результатов и одинаковые условия, а не единственный удачный seed.

### 4.4. Варианты on-policy RL

| ID | Тема | Баллы | Стр. |
|---|---|---:|---:|
| `think_about_length_normalization` | Как длина ответа влияет на взвешивание градиента | 1 | 27 |
| `compute_group_normalized_rewards_drgrpo` | Варианты baseline и нормировки Dr. GRPO | 0.5 | 27 |
| `aggregate_loss_across_microbatch_constant` | Агрегирование loss с постоянным знаменателем | 0.5 | 27 |
| `think_about_rft` | Rejection fine-tuning и сравнение с RL | 2 | 28 |
| `derive_difficulty_reweightings` | Теоретическая зависимость веса вопроса от сложности | 6 | 29 |
| `think_about_advantage_normalization` | Сравнение способов нормировки advantage | 2 | 29–30 |
| `compute_group_normalized_rewards_maxrl` | Нормировка MaxRL | 0.5 | 30 |
| `grpo_train_step_variants_on_policy` | Поддержка нескольких режимов в одном train step | 2.5 | 30–31 |
| `grpo_experiments_variants_on_policy` | Сравнение GRPO, Dr. GRPO, RFT, MaxRL | 10 | 31–32 |

```bash
uv run pytest -k test_compute_group_normalized_rewards_drgrpo
uv run pytest -k test_aggregate_loss_across_microbatch_constant
uv run pytest -k test_compute_group_normalized_rewards_maxrl
uv run pytest -k test_grpo_train_step_variants_on_policy
```

### 4.5. Off-policy RL и свой эксперимент

| ID | Тема | Баллы | Стр. |
|---|---|---:|---:|
| `derive_surrogate_objectives` | Вывод функций для importance reweighting | 2 | 34 |
| `compute_policy_gradient_loss_off_policy` | Взвешивание по токенам и clipping | 1 | 35 |
| `think_about_importance_reweighting` | Теоретическое сравнение способов взвешивания | 2 | 36 |
| `compute_policy_gradient_loss_off_policy_gspo` | GSPO, взвешивание на уровне последовательности | 1 | 37 |
| `grpo_train_step_off_policy` | Расширение update для off-policy выборок | 2.5 | 37 |
| `grpo_experiments_off_policy` | Сравнение off-policy комбинаций и on-policy базы | 10 | 38 |
| `try_your_own` | Собственный estimator и обоснованный эксперимент | 10 | 38 |

```bash
uv run pytest -k test_compute_policy_gradient_loss_off_policy
uv run pytest -k test_compute_policy_gradient_loss_off_policy_gspo
uv run pytest -k test_grpo_train_step_off_policy
uv run pytest tests/test_grpo.py
```

## 5. Интерфейсы адаптеров

| Функция в tests/adapters.py | Какой блок тестируется |
|---|---|
| `run_tokenize_prompt_and_output` | Токены, сдвиг labels и маска |
| `run_get_response_log_probs` | Log-probs и энтропия |
| `run_compute_rollout_rewards` | Reward function |
| `run_compute_group_normalized_rewards` | Стандартные и альтернативные advantage |
| `run_compute_policy_gradient_loss` | On-policy и off-policy loss |
| `run_aggregate_loss_across_microbatch` | Нормировка loss |
| `run_grpo_train_step` | Полный шаг обучения |

Точное описание аргументов смотрите в [tests/adapters.py](https://github.com/stanford-cs336/assignment5-alignment/blob/main/tests/adapters.py); имена сверены с актуальным кодом.

## 6. Самостоятельная практика с ограниченными ресурсами

Начните с тестов на маленьких тензорах и небольших моделях. Затем проверьте генерацию и функцию reward на десятках примеров без обучения. Для своего эксперимента уменьшите число ответов на вопрос, размер датасета, длину генерации и модель при необходимости. Выбирайте задачу, которую базовая модель уже иногда решает: если награда всегда нулевая, тренировать практически нечего. Официальные полноразмерные RL-эксперименты требуют GPU; бесплатную доступность B200 или Modal гарантировать нельзя.

Для подготовки консультирующих моделей особенно полезно [дополнение по SFT и DPO](supplement.md), а для собственных датасетов — [лабораторная № 4](../04-data/README.md).
