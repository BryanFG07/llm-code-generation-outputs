import pandas as pd
import numpy as np
from math import comb
from scipy.special import comb as scipy_comb

def compute_theoretical_passk_per_task(success_matrix, k):
    """Calcula pass@k para todas las tareas."""
    n = success_matrix.shape[1]
    c = success_matrix.sum(axis=1)
    
    total_combinations = comb(n, k)
    
    fail_combinations = np.zeros_like(c, dtype=float)
    valid_mask = (c > 0) & (k <= n) & ((n - c) >= k)
    
    if valid_mask.any():
        fail_combinations[valid_mask] = scipy_comb(n - c[valid_mask], k, exact=False)
    
    passk = 1 - (fail_combinations / total_combinations)
    passk[c == 0] = 0.0
    passk[k > n] = 0.0
    
    return passk

def compute_cv_binary(success_matrix):
    means = success_matrix.mean(axis=1)
    stds = success_matrix.std(axis=1, ddof=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        cv = stds / means
        cv[means == 0] = np.nan 
    return cv

def evaluate_passk_and_cv_for_excel(file_path, output_path):
    xls = pd.ExcelFile(file_path)
    summary_data = []
    
    with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
        for sheet_name in xls.sheet_names:
            df = xls.parse(sheet_name)
            
            task_ids = df.iloc[:, 0]
            df_data = df.iloc[:, 1:]
            
            data_array = df_data.values
            
            model_scores = {'Modelo': sheet_name}
            
            # Pre-calcular CV
            cv_values = compute_cv_binary(df_data)
            
            task_metrics = pd.DataFrame({'Tarea': task_ids})
            
            # Calcular todos los pass@k
            for k in range(1, 6):
                passk = compute_theoretical_passk_per_task(data_array, k)
                task_metrics[f"pass@{k}"] = passk
                model_scores[f"pass@{k}"] = passk.mean()
            
            task_metrics["CV"] = cv_values
            model_scores["CV promedio"] = np.nanmean(cv_values)
            
            task_metrics.to_excel(writer, sheet_name=sheet_name, index=False)
            summary_data.append(model_scores)
        
        summary_df = pd.DataFrame(summary_data)
        summary_df.to_excel(writer, sheet_name='Evaluación', index=False)
    
    return summary_df

file_path = "resultados_prueba_funcionamiento.xlsx"
output_path = "resultados_metricas.xlsx"
df_resumen = evaluate_passk_and_cv_for_excel(file_path, output_path)

