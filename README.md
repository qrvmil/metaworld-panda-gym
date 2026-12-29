# Обучение специалистов MergeVLA

[Интерактивная галерея](https://qrvmil.github.io/metaworld-panda-gym/) · [**Датасет на Hugging Face**](https://huggingface.co/datasets/qrvmil/metaworld-panda-gym) · [Конфиги симуляторов](configs/) · [Код обучения](training/train.py) · [Мердж](training/combine.py)

В каждой среде пять политик обучались независимо из одной инициализации Prismatic Qwen2.5 0.5B с DINOv2 и SigLIP. На задачу использовали 50 успешных демонстраций и 1 000 обновлений AdamW. Два микробатча по 8 примеров дают эффективный батч 16. Скорость обучения 0,0002. LoRA с рангом 64 и alpha 128. На вход идут два изображения, состояние захвата и инструкция. Модель предсказывает восемь действий по семь компонент.

## Данные эксперимента

В датасете три выборки. В `train` входят 500 демонстраций с кадрами двух камер (HDF5), состояниями и действиями. В `eval` собраны 1 500 попыток на знакомых задачах, в `unseen` ещё 2 100 на новых. Для обеих оценок сохранены действия, seed и результаты. Таблицы Parquet можно загрузить отдельно от изображений.

```python
from datasets import load_dataset

ds = load_dataset("qrvmil/metaworld-panda-gym")
```

## Запуск

Нужны Linux x86-64, Bash, Git, curl, uv, EGL с Mesa для рендера и CUDA с поддержкой BF16 для обучения. Для установки требуется доступ к GitHub, PyPI и Hugging Face. Скрипт создаёт окружение Python 3.11, загружает закреплённые версии [MergeVLA](https://github.com/MergeVLA/MergeVLA/tree/5ef0e0d09af166d6e6c7128e0189cc0c5896737c), dlimp, базовую модель и вспомогательные файлы. Контрольные точки специалистов в репозиторий не входят.

```bash
git clone --branch training --single-branch https://github.com/qrvmil/metaworld-panda-gym.git
cd metaworld-panda-gym/training
bash setup.sh
bash run.sh base
bash run.sh collect 0
bash run.sh smoke 0
bash run.sh train 0
```

Команда `smoke` выполняет два обновления и сохраняет их отдельно. Для первой задачи выше выбрана Drawer Open. В одной оболочке для каждого запуска можно указать общий абсолютный путь через `export W=/path/to/workspace` перед установкой. По умолчанию используется каталог `training/runs`.

| ID | Meta-World | ID | Panda-Gym |
|---|---|---|---|
| 0 | Drawer Open | 5 | Reach |
| 1 | Drawer Close | 6 | Push |
| 2 | Button Press | 7 | Slide |
| 3 | Window Open | 8 | Pick and Place |
| 4 | Faucet Open | 9 | Stack |

После первого примера оставшиеся специалисты и два независимых мерджа запускаются так.

```bash
set -e
for id in {1..9}
do
  bash run.sh collect "$id"
  bash run.sh train "$id"
done
bash run.sh merge mw
bash run.sh merge panda
```

## Воспроизведение

- В каталоге [training](training/) лежат исходные файлы сбора данных и обучения. Сборщик сохраняет HDF5 в `$W/data`. Используйте именно его при обучении. Проверка манифеста учитывает SHA256 исходного адаптера среды. Скрипты в корне предназначены для отдельного просмотра конфигураций.
- [Выборка и аугментации](training/train_input.py) используют seed 7–11 внутри каждой среды. Общая инициализация имеет seed 2176. Обучение записывает промежуточный чекпоинт каждые 200 обновлений. Для продолжения прерванного обучения повторите `bash run.sh train ID` с тем же каталогом. Итоговые веса лежат в `$W/training/{mw,panda}/0..4/final.pt`.
- Скрипт мерджа собирает TIES Sum без обрезки, маски TALL с λ = 0,6 и голову с отдельным последним блоком для каждого специалиста. Выход лежит в `$W/bundle/{mw,panda}`. Калибровка роутера и эвал в эту ветку не входят.
- [Версии пакетов](training/requirements.lock) сохранены из эксперимента. Для запуска вне Slurm добавлены обёртки установки и запуска. Они задают локальные идентификаторы для исходных скриптов. Смена GPU, драйверов и системных библиотек может влиять на воспроизводимость.
