# Meta-World и Panda-Gym

[**Открыть интерактивную галерею**](https://qrvmil.github.io/metaworld-panda-gym/) · [**Датасет на Hugging Face**](https://huggingface.co/datasets/qrvmil/metaworld-panda-gym) · [Код обучения](https://github.com/qrvmil/metaworld-panda-gym/tree/training)

В галерее можно сравнить первые кадры 500 обучающих и 500 тестовых эпизодов с двух камер, посмотреть координаты объектов и видео первой пары для каждой из десяти задач.

Настройки 17 задач, просмотр стартовых сцен и сбор обучающих демонстраций на Python 3.11. Для работы с симуляторами достаточно CPU. Веса и обучающие данные в репозиторий не входят.

| Конфиг | Задачи обучения и оценки | Только оценка |
|---|---|---|
| [Meta-World](configs/metaworld.json) | Drawer Open, Drawer Close, Button Press, Window Open, Faucet Open | Window Close, Faucet Close, Button Press Topdown, Door Open, Push, Pick Place |
| [Panda-Gym](configs/panda_gym.json) | Reach, Push, Slide, Pick and Place, Stack | Flip |

## Данные эксперимента

В датасете три выборки. В `train` входят 500 демонстраций с кадрами двух камер (HDF5), состояниями и действиями. В `eval` собраны 1 500 попыток на знакомых задачах, в `unseen` ещё 2 100 на новых. Для обеих оценок сохранены действия, seed и результаты. Таблицы Parquet можно загрузить отдельно от изображений.

```python
from datasets import load_dataset

ds = load_dataset("qrvmil/metaworld-panda-gym")
```

## Быстрый старт

Из корня проекта в Linux с Python 3.11 и OpenGL выполните команды ниже. Для сервера без дисплея нужен EGL с поддержкой OpenGL, например Mesa.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export MUJOCO_GL=egl
python preview.py drawer-open-v3 --split train
python preview.py drawer-open-v3 --split eval
python preview.py PandaPush-v3 --split eval --index 2
```

В папке `frames/` появятся PNG с общим планом слева и камерой у захвата справа. Индекс стартового состояния от 0 до 49. Каждый кадр имеет размер 256 × 256 до аугментации.

Для PandaFlip нужна [текстура из Panda-Gym 3.0.7](https://github.com/qgallouedec/panda-gym/blob/v3.0.7/panda_gym/assets/colored_cube.png). В установленном пакете она отсутствовала. Код сверяет SHA256 файла.

```bash
mkdir -p unseen_assets
curl -fL https://raw.githubusercontent.com/qgallouedec/panda-gym/v3.0.7/panda_gym/assets/colored_cube.png -o unseen_assets/colored_cube.png
python preview.py all --split eval
```

## Стартовые состояния

В JSON заданы камеры, разрешение, инструкции, горизонт и точные списки seed. Для каждой обучающей задачи сохранены 50 принятых демонстраций и 50 отдельных стартов оценки. Для семи новых задач доступны только старты оценки. Одинаковый индекс в двух выборках соответствует разным сценам.

[Адаптеры сред](sims.py) используют штатные диапазоны случайных позиций закреплённых версий пакетов. В Meta-World при каждом сбросе обновляется вектор рандомизации. В Panda-Gym используется управление захватом в декартовых координатах, рендерер Tiny и оранжевые метки целей на обучающих задачах. Для Flip дополнительно фиксируется генератор ориентации SciPy. Для каждого эпизода оценки в Panda-Gym создавайте новый экземпляр среды.

## Сбор демонстраций

```bash
python collect.py mw 0 --out runs
python collect.py panda 1 --out runs
```

Индексы 0–4 соответствуют порядку задач обучения в таблице. Сборщик перебирает исходную последовательность кандидатов, отсеивает короткие траектории и те, где при повторе меняется шаг успеха и сохраняет первые 50 принятых в `runs/data/<suite>/<index>/demos.h5`. Для просмотра уже зафиксированных стартов используйте `preview.py`. При изменении физического движка или платформы список заново принятых эпизодов может отличаться.
