import json
import gdown
import os

import numpy as np
from scipy.io import loadmat

from task_and_baseline import baseline, build_task_helpers

# Загрузка набора данных
url = "https://drive.google.com/file/d/1BBHVSI4KB-B8OX46eN1Nm4ARCeq6Rui4/view?usp=sharing"
downloaded_file = "challenge.mat"

# Скачиваем, если файла ещё нет (чтобы не качать каждый раз)
if not os.path.exists(downloaded_file):
    gdown.download(url, downloaded_file, quiet=False)

data = loadmat("challenge.mat", simplify_cells=True)
tx = data["tx"].astype(np.complex128)
rx = data["rx"].astype(np.complex128)
Fs = float(data["Fs"])
N, _ = tx.shape

tx_n = tx / (np.sqrt(np.mean(np.abs(tx) ** 2, axis=0, keepdims=True)) + 1e-30)
helpers = build_task_helpers(tx_n, Fs, N)


def your_canceller(tx_n, rx):
    """
    Двухэтапное подавление помех:
    1. Нелинейная модель, зависящая только от TX (как в baseline)
    2. Ранговый 1 компонент внешней помехи, оценённый из остатка после первого этапа
    """
    # Этап 1: удаление помехи, порождённой передатчиком
    tx_pred = helpers["fit_tx_prediction"](rx)
    residual = rx - tx_pred

    # Этап 2: оценка и удаление пространственно когерентной внешней помехи E
    # Используем SVD для поиска доминирующей компоненты ранга 1 по приёмным каналам
    U, s, Vh = np.linalg.svd(residual, full_matrices=False)
    # Формируем аппроксимацию ранга 1 (полная временная область)
    rank1_component = np.outer(U[:, 0], Vh[0, :]) * s[0]

    # Финальный очищенный сигнал
    rx_hat = rx - tx_pred - rank1_component
    return rx_hat


print("\n=== Базовое решение ===")
baseline_reds, baseline_avg = helpers["score"](
    rx, baseline(tx_n, rx, helpers["fit_tx_prediction"]), label="baseline"
)

print("=== Ваше решение ===")
yours_reds, yours_avg = helpers["score"](rx, your_canceller(tx_n, rx), label="yours")

results = {
    "baseline": {
        "per_channel_db": baseline_reds,
        "average_db": baseline_avg,
    },
    "yours": {
        "per_channel_db": yours_reds,
        "average_db": yours_avg,
    },
}

with open("results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)