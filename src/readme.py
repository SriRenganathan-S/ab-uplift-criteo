import json
from pathlib import Path
def main():
 p=Path('README.md'); text=p.read_text(); d=json.loads(Path('results/metrics.json').read_text()); e=d['experiment']; u=d.get('uplift',{})
 table='| Quantity | Value |\n|---|---|\n'
 table += f"| Dataset and sampling | {d.get('dataset',{}).get('dataset_name','')}; {u.get('sampling',{}).get('rows_used','')} rows used |\n"
 table += f"| Control / treatment n | {e['data_quality']['n_control']} / {e['data_quality']['n_treatment']} |\n"
 table += f"| Conversion rates | {e['conversion']['control_rate']} / {e['conversion']['treatment_rate']} |\n"
 table += f"| Conversion lift / p-value / 95% CI | {e['conversion']['absolute_lift']} / {e['conversion']['p_value']} / {e['conversion']['ci_95']['lower']} to {e['conversion']['ci_95']['upper']} |\n"
 table += f"| Best model / AUUC | {u.get('best_model','')} / {u.get('models',{}).get(u.get('best_model',''),{}).get('auuc','')} |\n"
 start=text.index('| Quantity | Value |'); end=text.index('\n\n![Qini',start); p.write_text(text[:start]+table+text[end:])
if __name__=='__main__': main()
