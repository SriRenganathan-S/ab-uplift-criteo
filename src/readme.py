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
 start=text.index('| Quantity | Value |'); end=text.index('\n\n![Qini',start); generated=f"\n\nBest model and statistical tie status: GENERATED_BEST_MODEL\n\nShip decision and reason: GENERATED_SHIP_DECISION\n\nDuplicate feature rows: GENERATED_DUPLICATES\n"; text=text[:start]+table+generated+text[end:]
 text=text.replace('GENERATED_BEST_MODEL', f"{u.get('best_model','')} (statistical tie: {u.get('best_model_statistically_tied', False)})")
 text=text.replace('GENERATED_SHIP_DECISION', f"{d.get('ship_decision','')}; {d.get('ship_reason','')}")
 text=text.replace('GENERATED_DUPLICATES', str(d.get('experiment',{}).get('data_quality',{}).get('duplicates','')) + ' duplicate feature rows were retained; anonymized features were not removed.')
 p.write_text(text)
if __name__=='__main__': main()
