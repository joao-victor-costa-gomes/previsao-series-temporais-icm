import os
import random
import numpy as np
import torch
from sklearn.metrics import mean_absolute_error, root_mean_squared_error


def configurar_ambiente_execucao(seed: int = 42, silencioso: bool = False):
    """
    Garante a reprodutibilidade científica dos experimentos e adapta a execução ao hardware disponível.

    Parâmetros:
        seed (int): Semente fixa (padrão=42) para travar os geradores pseudoaleatórios do Python,
                    NumPy e PyTorch, assegurando resultados idênticos em qualquer máquina.

    Retorna:
        tuple: (dispositivo_torch, dispositivo_xgb) configurados automaticamente para 'cuda' (GPU)
               caso haja placa dedicada disponível, ou 'cpu' como fallback universal.
    """
    # Trava as sementes de aleatoriedade em todas as bibliotecas utilizadas
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        dispositivo_torch = torch.device("cuda")
        dispositivo_xgb = "cuda"
        nome_hw = f"GPU ({torch.cuda.get_device_name(0)})"
    else:
        dispositivo_torch = torch.device("cpu")
        dispositivo_xgb = "cpu"
        nome_hw = f"CPU ({os.cpu_count()} núcleos lógicos)"

    if not silencioso:
        print(f"Ambiente configurado | Seed: {seed} | Hardware: {nome_hw}")
    return dispositivo_torch, dispositivo_xgb


def calcular_dtw_h3(y_true_arr: np.ndarray, y_pred_arr: np.ndarray) -> float:
    """
    Calcula a distância Dynamic Time Warping (DTW) média vetorizada para horizonte H=3.

    Avalia a fidelidade morfológica entre a trajetória real e a prevista ao longo dos 3 passos
    futuros (t+1, t+2, t+3), tolerando pequenas defasagens de fase temporal sem distorcer o erro.

    Parâmetros:
        y_true_arr (np.ndarray): Valores reais observados no teste, shape (N, 3).
        y_pred_arr (np.ndarray): Valores previstos pelo modelo no teste, shape (N, 3).

    Retorna:
        float: Distância DTW média entre todas as N séries avaliadas.
    """
    N = y_true_arr.shape[0]
    # Inicializa a matriz de custo acumulado (N amostras x 4 x 4 estados)
    D = np.full((N, 4, 4), np.inf, dtype=np.float64)
    D[:, 0, 0] = 0.0

    # Programação dinâmica vetorizada para encontrar o caminho de alinhamento de menor custo
    for i in range(1, 4):
        for j in range(1, 4):
            custo = np.abs(y_true_arr[:, i - 1] - y_pred_arr[:, j - 1])
            D[:, i, j] = custo + np.minimum(
                D[:, i - 1, j],
                np.minimum(D[:, i, j - 1], D[:, i - 1, j - 1])
            )

    return float(np.mean(D[:, 3, 3]))


def avaliar_previsoes_protocolo(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    escala_mase: float,
    nome_dataset: str,
    nome_modelo: str,
    tempo_treino_s: float,
    hiperparametros: str,
) -> dict:
    """
    Consolida todas as métricas obrigatórias e recomendadas do protocolo experimental em um registro único.

    Métricas calculadas:
        - MAE_Global, MAE_t+1, MAE_t+2, MAE_t+3: Erro absoluto médio global e por horizonte.
        - RMSE_Global: Raiz do erro quadrático médio (penaliza desvios bruscos/outliers).
        - MASE_Global: Erro absoluto escalonado pelo erro ingênuo de 1 passo pré-teste (M1–M21).
        - sMAPE_Global_%: Erro percentual absoluto médio simétrico (evita divisão por zero).
        - DTW_Medio: Distância morfológica média calculada via `calcular_dtw_h3`.

    Retorna:
        dict: Linha estruturada pronta para compor a tabela comparativa (CSV/DataFrame).
    """
    # Converte para float64 para evitar perda de precisão numérica nas somas
    y_true_f64 = y_test_f64 = y_true.astype(np.float64)
    y_pred_f64 = y_pred.astype(np.float64)

    # Métricas globais na escala física (0-100) e relativa (MASE / sMAPE / DTW)
    mae_global = mean_absolute_error(y_true_f64, y_pred_f64)
    rmse_global = root_mean_squared_error(y_true_f64, y_pred_f64)
    mase_global = mae_global / escala_mase
    dtw_medio = calcular_dtw_h3(y_true_f64, y_pred_f64)

    denom_smape = np.abs(y_true_f64) + np.abs(y_pred_f64)
    smape_global = float(
        np.mean(np.where(denom_smape == 0, 0.0, 200.0 * np.abs(y_true_f64 - y_pred_f64) / denom_smape))
    )

    return {
        "Dataset": nome_dataset,
        "Modelo": nome_modelo,
        "MAE_Global": round(float(mae_global), 4),
        "RMSE_Global": round(float(rmse_global), 4),
        "MASE_Global": round(float(mase_global), 4),
        "sMAPE_Global_%": round(smape_global, 4),
        "DTW_Medio": round(dtw_medio, 4),
        "MAE_t+1": round(float(mean_absolute_error(y_true_f64[:, 0], y_pred_f64[:, 0])), 4),
        "MAE_t+2": round(float(mean_absolute_error(y_true_f64[:, 1], y_pred_f64[:, 1])), 4),
        "MAE_t+3": round(float(mean_absolute_error(y_true_f64[:, 2], y_pred_f64[:, 2])), 4),
        "Tempo_Treino_s": tempo_treino_s,
        "Hiperparametros": hiperparametros,
    }