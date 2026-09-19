"""Validate notebook syntax and rare-class split behavior without ML dependencies."""
import ast
import json
from pathlib import Path
import random

path = Path('Project_1_Thai_Character_&_Number_Recognition.ipynb')
nb = json.loads(path.read_text(encoding='utf-8'))
assert nb['nbformat'] == 4
count = 0
split_function = None
for i, cell in enumerate(nb['cells']):
    assert cell['cell_type'] in {'code', 'markdown'}
    if cell['cell_type'] != 'code':
        continue
    source = ''.join(cell['source'])
    if source.startswith('%pip '):
        continue
    tree = ast.parse(source, filename=f'cell_{i}')
    compile(tree, f'cell_{i}', 'exec')
    count += 1
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == 'split_indices':
            split_function = ast.Module(body=[node], type_ignores=[])

# Small stdlib adapters execute the actual notebook split function.
class Values(list):
    def to_numpy(self): return self
    def tolist(self): return list(self)
class Group:
    def __init__(self, ids): self.index = Values(ids)
class Frame:
    def __init__(self, counts): self.counts = counts
    def groupby(self, key):
        start = 0
        for label, n in enumerate(self.counts):
            yield label, Group(range(start, start+n))
            start += n
class RNG:
    def __init__(self, seed): self.rng = random.Random(seed)
    def permutation(self, ids):
        values = Values(ids); self.rng.shuffle(values); return values
class NumpyStub:
    class random:
        default_rng = RNG
scope = {'np': NumpyStub}
assert split_function is not None
exec(compile(split_function, 'split_function', 'exec'), scope)
for fraction in [0, .05]:
    counts = [1, 2, 3, 4, 10, 100, 4863]
    split = scope['split_indices'](Frame(counts), fraction, 42)
    sets = {k: set(v) for k, v in split.items()}
    assert not sets['train'] & sets['val']
    assert not sets['train'] & sets['test']
    assert not sets['val'] & sets['test']
    assert set.union(*sets.values()) == set(range(sum(counts)))
    assert 0 in sets['train']
    assert len(sets['test']) == 0 if fraction == 0 else len(sets['test']) > 0
    start = 0
    for n in counts:
        assert sets['train'] & set(range(start, start+n))
        start += n
print(f'PASS: JSON structure; {count} Python cells compile; split tests cover singleton, two-image, and large classes.')
print('Not executed: image audit, transforms, pretrained download, training, CUDA, inference.')
