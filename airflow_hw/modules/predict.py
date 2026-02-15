import os
from datetime import datetime
import json

import dill
import pandas as pd
from pathlib import Path


def _find_file(directory: str, pattern="*.pkl"):
    _path = Path(directory)
    try:
        first_file = next(_path.glob(pattern))
        return first_file
    except StopIteration:
        return None


def _read_model():
    model_file = _find_file("data/models", "*.pkl")
    with open(model_file, 'rb') as f:
        model = dill.load(f)
    return model


def _read_docs_in_dir(path: str) -> list[Path]:
    file_path_list = []
    directory_path = Path(path)
    for entry in directory_path.iterdir():
        if entry.is_file():
            file_path_list.append(entry.absolute())
    return file_path_list


def _read_json(path: Path) -> dict:
    with open(path, 'r', encoding="utf-8") as jsonfile:
        return json.load(jsonfile)


def _save_predictions(data: list):
    df = pd.DataFrame(data)
    filename = f'data/predictions/predictions_{datetime.now().strftime("%Y%m%d%H%M")}.csv'
    df.to_csv(filename, index=False, encoding='utf-8')


def predict():
    file_path_list = _read_docs_in_dir('data/test')
    results = []
    model = _read_model()
    for file_path in file_path_list:
        data = _read_json(path=file_path)
        df = pd.Series(data).to_frame().T
        y = model.predict(df)
        results.append({"car_id": data["id"], "prediction": y[0]})
    _save_predictions(data=results)


if __name__ == '__main__':
    predict()
