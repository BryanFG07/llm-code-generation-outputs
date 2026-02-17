import json
import re
import pandas as pd
from codebleu import calc_codebleu

# Configuración
REFERENCES_FILE = "code_references.json"
GENERATIONS_FILE = "code_model.json"
OUTPUT_EXCEL = "code_results.xlsx"

def clean_code(code: str) -> str:
    """Limpia código eliminando comentarios, espacios extras y normalizando comillas."""
    if not code or not isinstance(code, str):
        return ""
    
    lines = [
        re.sub(r"(^|\s+)#.*", "", line).rstrip()
        for line in code.splitlines()
    ]
    cleaned_code = "\n".join(line for line in lines if line.strip())
    
    return re.sub(r'"([^"]*)"', r"'\1'", cleaned_code)

def calculate_metrics(ref_code: str, gen_code: str) -> dict:
    """Calcula CodeBLEU a partir de código de referencia y generado."""
    metrics = calc_codebleu(
        [ref_code], 
        [gen_code],
        lang="python",
        weights=(0.25, 0.25, 0.25, 0.25)
    )
    
    return {
        "CodeBLEU": metrics["codebleu"],
        "Ngram Match": metrics["ngram_match_score"],
        "Weighted Ngram Match": metrics["weighted_ngram_match_score"],
        "Syntax Match": metrics["syntax_match_score"],
        "Dataflow Match": metrics["dataflow_match_score"]
    }

def process_task(task: str, gen_dict: dict, references_data: dict) -> list:
    """Procesa una tarea y calcula métricas para todas sus generaciones."""
    ref_dict = references_data.get(task, {})
    if not ref_dict:
        return []
    
    ref_code = clean_code(next(iter(ref_dict.values())))
    results = []
    
    for sample_id, gen_code in gen_dict.items():
        gen_code_clean = clean_code(gen_code)
        metrics = calculate_metrics(ref_code, gen_code_clean)
        
        results.append({
            "Task": task,
            "Sample": sample_id,
            **metrics
        })
    
    return results

# Cargar JSONs
with open(REFERENCES_FILE, "r", encoding="utf-8") as f:
    references_data = json.load(f)

with open(GENERATIONS_FILE, "r", encoding="utf-8") as f:
    generations_data = json.load(f)

results_list = []

# Procesar cada tarea
for task, gen_dict in generations_data.items():
    results_list.extend(process_task(task, gen_dict, references_data))

df = pd.DataFrame(results_list)

avg_row = {
    "Task": "Average",
    "Sample": "",
    **{col: df[col].mean() for col in df.columns if col not in ["Task", "Sample"]}
}

df = pd.concat([df, pd.DataFrame([avg_row])], ignore_index=True)

# Guardar resultados
df.to_excel(OUTPUT_EXCEL, index=False)

