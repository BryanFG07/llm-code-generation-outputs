import sys
import json
import torch
import pandas as pd
sys.path.append('./repo-bartscore/BARTScore')
from bart_score import BARTScorer

# Cargar el JSON
with open('modelo.json', 'r', encoding='utf-8') as f:
	data = json.load(f)

# Inicializar modelo BARTScore
device = 'cuda' if torch.cuda.is_available() else 'cpu'
bart_scorer = BARTScorer(device=device, checkpoint='facebook/bart-large-cnn')

result_rows = []
tn_list = []
all_scores = []

for tn, obj in data.items():
	row = {'Tn': tn}
	tn_scores = []

	processed_ons = []
	for on in ['m1', 'm2', 'm3', 'm4', 'm5']:
		text = obj.get(on, None)
		if text:
			score = bart_scorer.score([text], [text])[0]
			row[on] = score
			tn_scores.append(score)
			all_scores.append(score)
			processed_ons.append(on)
		else:
			row[on] = None
	# Promedio por Tarea
	row['Promedio_Tn'] = sum(tn_scores) / len(tn_scores) if tn_scores else None
	result_rows.append(row)
	tn_list.append(tn)


promedio_general = sum(all_scores) / len(all_scores) if all_scores else None

# Guardar resultados excel
df = pd.DataFrame(result_rows)
df.loc['Promedio', 'Promedio_Tn'] = promedio_general
df.to_excel('bartscore-results/qwen_bartscore_results.xlsx', index=False)
