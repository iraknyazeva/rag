# RAG
сравнение zero-shot baseline и vanilla RAG на небольшой локальной модели Qwen2.5-0.5B-Instruct.
Модель взяла небольшую + мультиязычная + обучена следовать инструкциям.

эмбеддер microsoft/harrier-oss-v1-270m - с Multilingual MTEB взяла модельку с наибольшим результатом и наименьшим кол-вом параметров. 

## Структура

```text
rag/
├── configs/                         # параметры данных, моделей и экспериментов
│   ├── data.yaml
│   ├── baseline_llm.yaml
│   ├── rag_v1.yaml
│   ├── rag_v2.yaml
│   ├── llm_as_a_judge.yaml
│   └── rag_llm_as_a_judge.yaml
├── scripts/
│   ├── baseline_llm.py               # zero-shot инференс без retrieval
│   ├── build_index.py                # чанкинг, эмбеддинги, сохранение в Qdrant
│   ├── rag.py                        # retrieval и генерация ответов
│   ├── evaluate.py                   # расчёт BLEU, ROUGE
│   └── llm_as_a_judge.py             # оценка ответов через Groq API
├── src/
│   ├── data/
│   │   └── load_data.py              # загрузка документов, вопросов и ответов
│   ├── rag/                          # вспомогательные функции для построения индекса
│   │   ├── chunking.py               
│   │   ├── embeddings.py
│   │   └── vector_store.py
│   ├── evaluate/
│   │   └── compute_metrics.py       # функции для подсчета BLEU, ROUGE
│   └── utils/
│       └── seed.py
├── data/                            # сюда нужно JSON-файлы
├── indexes/                         # локальное хранилище Qdrant 
├── .env                             # GROQ_API_KEY 
├── requirements.txt
└── README.md
```

## Данные 

Длина документов от 728 до 866 символов, в среднем - 785. Вопросы в основном точечные и требуют конкретного краткого ответа(даты, сроки и тд). 

Данные нужно положить в папку 'data/'

## Установка

```bash
pip install -r requirements.txt
```

Для llm-as-a-jaudg создать .env в корне проекта:
```bash
GROQ_API_KEY=...
```
## RAG pipeline
```text
документы -> RecursiveCharacterTextSplitter -> embeddings -> Qdrant(локально)

вопрос -> эмбеддинг вопроса -> similarity search(top k) - Контекст + вопрос -> llm -> ответ 
```
## Запуск

### baseline llm

```bash
python scripts/baseline_llm.py
```

результат - `baseline_llm.csv`.

### построение индекса и инференс RAG

```bash
python scripts/build_index.py --config configs/rag_v1.yaml
python scripts/rag.py --config configs/rag_v1.yaml
```

```bash
python scripts/build_index.py --config configs/rag_v2.yaml
python scripts/rag.py --config configs/rag_v2.yaml
```
### автоматические метрики

```bash
python scripts/evaluate.py --input-path baseline_llm.csv
python scripts/evaluate.py --input-path rag_v1.csv
python scripts/evaluate.py --input-path rag_v2.csv
```

### llm-as-a-judge

`openai/gpt-oss-120b` через Groq API. из доступных через Groq API более умная + из другого семейства моделей
Для baseline — 5 критериев оценки ответа, для RAG - те же критерии + 3, связанных с контекстом.

```bash
python scripts/llm_as_a_judge.py --input-path baseline_llm.csv --config configs/llm_as_a_judge.yaml
python scripts/llm_as_a_judge.py --input-path rag_v1.csv --config configs/rag_llm_as_a_judge.yaml
python scripts/llm_as_a_judge.py --input-path rag_v2.csv --config configs/rag_llm_as_a_judge.yaml
```
## Результаты 

### llm-as-a-judge

| Критерий | Baseline LLM | RAG v1 (450/100, k=2) | RAG v2 (250/50, k=2) |
|:--|--:|--:|--:|
| Correctness | 1.08 | **4.34** | 4.18 |
| Completeness | 1.08 | **4.38** | 4.18 |
| Relevance | 2.14 | **4.54** | 4.44 |
| Conciseness | 3.36 | 4.78 | **4.84** |
| Overall | 1.14 | **4.34** | 4.12 |
| Context Relevance | — | 4.80 | **4.92** |
| Context Sufficiency | — | 5.00 | 5.00 |
| Faithfulness | — | **4.40** | 4.16 |

### BLEU, ROUGE

| Эксперимент | BLEU | ROUGE-1 | ROUGE-2 | ROUGE-L |
|:--|--:|--:|--:|--:|
| Baseline без retrieval | 1.73 | 21.84 | 8.53 | 18.03 |
| RAG v1 | 24.94 | **52.50** | **36.37** | **48.64** |
| RAG v2 | **26.16** | 50.13 | 35.09 | 46.42 |

## Выводы

### помог ли RAG?

да, сначала модель давала в целом осмысленные, но везде были фактические ошибки

### какая конфигурация лучше?

сначала брала ```chunk_size=450, overlap=100, top_k=3``` 
ответы в целом уже неплохие были, но много галлюцинаций + релевантные чанки на 1-2 позиции были - снизила ```top_k=2```
этот формат в конфиге rag_v1.yaml 

ручками посмотрела контекст - на все вопросы достаточно информации для ответа. но у модели оставались галлюцинации: необоснованный отказ от ответа, где-то придумывала/додумывала. попробовала сократить ```chunk_size=250, overlap=50, top_k=2``` - rag_v2.yaml.

на галлюцинации существенно не повлияло, но начала резаться важная информация и в неполном виде подавалась в контекст, попробовала при тех же размерах чанка увеличить ```top_k=3```, вроде как релевантная информация в контекст попадала везде, но модель начала хуже на вопросы отвечать и больше фактических ошибок допускать.

### где система ошибается?

ретривер релевантную информацию подает, а вот генератор при наличии нужного контекста все равно на некоторых вопросах галлюцинирует/отказывается от ответа, ссылаясь на отсутствие контекста

### как можно улучшить решение?

можно попробовать менее грубый чанкинг - по смысловым блокам и тд. 
ну и моделька умнее и больше лишней не будет как будто)))
