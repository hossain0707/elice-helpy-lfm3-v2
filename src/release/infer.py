"""Actual single-query inference through the unchanged Variant A; no API or mock answers."""
from pathlib import Path
import argparse,json
from .runtime import load_selected,initialize_agent

def main():
    p=argparse.ArgumentParser();p.add_argument('--query',required=True);p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto');a=p.parse_args()
    model,tokenizer,report=load_selected(Path(__file__).resolve().parents[2],a.device)
    print(json.dumps(report,indent=2));agent,_=initialize_agent(model,tokenizer);agent.run(a.query,print_trace=True)
if __name__=='__main__':main()
