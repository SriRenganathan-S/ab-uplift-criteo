import json
from pathlib import Path
import nbformat as nbf
def main():
 Path("notebooks").mkdir(exist_ok=True)
 for name,code in [("01_experiment", "import sys\nsys.path.insert(0, '..')\nfrom src.data import load, fetch\nfrom src.experiment import analyze\ndf=load(fetch())\nanalysis=analyze(df)\nanalysis"),("02_uplift", "import sys, json\nsys.path.insert(0, '..')\nmetrics=json.load(open('../results/metrics.json'))\nmetrics.get('uplift', {})")]:
  nb=nbf.v4.new_notebook(); nb.cells=[nbf.v4.new_markdown_cell('# '+name),nbf.v4.new_code_cell(code)]; nbf.write(nb,f"notebooks/{name}.ipynb")
if __name__=="__main__": main()

