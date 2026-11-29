"""Fingerprint the actual shared optical setup and scoring code, separate from search."""
from pathlib import Path
import ast,hashlib,json

def contract(path):
    tree=ast.parse(Path(path).read_text(encoding='utf-8-sig'));selected=[];in_setup=False
    for node in tree.body:
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='model' for t in node.targets):in_setup=True
        if in_setup:selected.append(ast.dump(node,include_attributes=False))
        if in_setup and isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='original_spectrum' for t in node.targets):in_setup=False
        if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)) and node.name in ('two_d','simulate','measure'):selected.append(ast.dump(node,include_attributes=False))
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='THRESHOLD' for t in node.targets):selected.append(ast.dump(node,include_attributes=False))
    if len(selected)<15:raise ValueError('광학·평가 코드 계약을 찾을 수 없습니다.')
    return hashlib.sha256(json.dumps(selected,ensure_ascii=False).encode()).hexdigest()
