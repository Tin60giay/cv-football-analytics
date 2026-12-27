"""Extract saved notebook diagnostics, never execute notebook cells or decode plot blobs."""
from pathlib import Path
import argparse
import ast
import hashlib
import html
import json
import re

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--notebook',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args();path=Path(args.notebook);target=Path(args.output);target.mkdir(parents=True,exist_ok=True)
    nb=json.loads(path.read_text(encoding='utf-8'));records=[];changes=[]
    baseline=Path(__file__).resolve().parents[1]/'notebooks/06_kaggle_finetune_best34_4h_v6.ipynb'
    original={c.get('id'):''.join(c['source']) for c in json.loads(baseline.read_text(encoding='utf-8'))['cells']}
    values={}
    for index,cell in enumerate(nb['cells']):
        identity=cell.get('id',str(index));source=''.join(cell['source'])
        if cell['cell_type']=='code' and identity in original and source!=original[identity]:
            changes.append(dict(cell=identity,source=source,original=original[identity]))
        if identity=='config':
            for node in ast.parse(source).body:
                if isinstance(node,ast.Assign):
                    try:value=ast.literal_eval(node.value)
                    except (ValueError,TypeError):continue
                    for name in node.targets:
                        if isinstance(name,ast.Name):values[name.id]=value
        pieces=[]
        for out in cell.get('outputs',[]):
            if out.get('output_type')=='stream':pieces.append(''.join(out.get('text',[])))
            if out.get('output_type')=='error':pieces.append('\n'.join(out.get('traceback',[])))
            data=out.get('data',{})
            for mime in ('text/plain','text/markdown'):
                if mime in data:
                    item=data[mime];pieces.append(''.join(item) if isinstance(item,list) else item)
            if 'text/html' in data:
                item=data['text/html'];item=''.join(item) if isinstance(item,list) else item
                pieces.append(html.unescape(re.sub('<[^>]+>',' ',item)))
        if pieces:
            # Remove ANSI terminal color sequences, keep the measured text intact.
            text=re.sub(r'\x1b\[[0-9;]*m','','\n\n'.join(pieces))
            (target/f'{index:02d}_{identity}.txt').write_text(text,encoding='utf-8')
            records.append(dict(index=index,cell=identity,execution_count=cell.get('execution_count'),text_chars=len(text)))
    (target/'config.json').write_text(json.dumps(values,ensure_ascii=False,indent=2),encoding='utf-8')
    (target/'source_changes.json').write_text(json.dumps(changes,ensure_ascii=False,indent=2),encoding='utf-8')
    summary=dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),metadata=nb.get('metadata'),
                 outputs=records,changed_code_cells=[c['cell'] for c in changes])
    (target/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
