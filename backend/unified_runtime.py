"""CPU inference for TriBioNode Unified. Input SMILES order follows unified.predict."""
import json
import os
from pathlib import Path
import re

import numpy as np
import onnxruntime as ort
from rdkit import Chem
from rdkit.Chem import AllChem

BASE = Path(__file__).parent
SCHEMA = json.loads((BASE / 'unified_schema.json').read_bytes())
TOKEN = re.compile(r"\[[^\]]+\]|Br|Cl|%\d\d|.")


def model_source(name):
    key = os.environ.get("TRIBIONODE_MODEL_KEY")
    if not key:
        # The owner can run a local export without access to production secrets.
        path = BASE / name
        if path.is_file() and not os.environ.get("VERCEL"):
            return str(path)
        raise RuntimeError("Set TRIBIONODE_MODEL_KEY or export the Unified checkpoint locally.")
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    payload = (BASE / (name + ".enc")).read_bytes()
    context = (SCHEMA["checkpoint"] + "/" + name).encode()
    return AESGCM(bytes.fromhex(key)).decrypt(payload[:12], payload[12:], context)


def load(name):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(model_source(name), options, providers=['CPUExecutionProvider'])
    if session.get_modelmeta().custom_metadata_map['checkpoint'] != SCHEMA['checkpoint']:
        raise ValueError("Mixed unified model versions")
    return session


encoder = load('unified_language.onnx')
network = load('unified_model.onnx')


def language(smiles):
    vocab = SCHEMA['vocab']
    tokens = [vocab.get(t, vocab['[UNK]']) for t in TOKEN.findall(smiles)]
    total = np.zeros((1, 384), np.float32)
    count = 0
    for start in range(0, len(tokens), 510):
        ids = [vocab['[CLS]'], *tokens[start:start+510], vocab['[SEP]']]
        hidden, = encoder.run(None, {'ids': np.array([ids], np.int64)})
        total += hidden.sum(axis=0)
        count += len(ids)
    # Match half-precision feature storage used by the reference implementation.
    return (total / count).astype(np.float16).astype(np.float32)


# RDKit features adapted from fksifat/ADD_thesis, unified/{graph,geometry}.py
# at 3ccc104716ebb3ea1410ecd59b6b5929a0af78b1.
ELEMENTS = [
    6,
    7,
    8,
    16,
    9,
    15,
    17,
    35,
    53,
    5,
    14,
    1,
    11,
    19,
    12,
    20,
    26,
    30,
    29,
    34,
    33,
    13,
    3,
    50,
    80,
    82,
    27,
    28,
    25,
    24,
    47,
    46,
    78,
    79,
    22,
    42,
]
ATOM = {z: i for i, z in enumerate(ELEMENTS)}
DIMS = (37, 7, 7, 7, 5, 4)
HYB = {
    int(h): i
    for i, h in enumerate(
        (
            Chem.HybridizationType.S,
            Chem.HybridizationType.SP,
            Chem.HybridizationType.SP2,
            Chem.HybridizationType.SP3,
            Chem.HybridizationType.SP3D,
            Chem.HybridizationType.SP3D2,
        )
    )
}


def graph(m):
    n = m.GetNumAtoms()
    broken = Chem.FragmentOnBRICSBonds(m)
    parts = Chem.GetMolFrags(broken)
    membership = np.empty(n, np.int32)
    for g, part in enumerate(parts):
        for a in part:
            if a < n:
                membership[a] = g
    joint = np.zeros((n, 8), np.uint8)
    # BRICS attachment, ring substitution, five/six-membered ring, ortho/meta/para, fused site.
    for i in range(n, broken.GetNumAtoms()):
        joint[broken.GetAtomWithIdx(i).GetNeighbors()[0].GetIdx(), 0] = 1
    visited = set()
    for ring in m.GetRingInfo().AtomRings():
        members = set(ring)
        sites = []
        for i, a in enumerate(ring):
            if a in visited:
                joint[a, 7] = 1
            visited.add(a)
            if len(ring) in (5, 6):
                joint[a, len(ring) - 3] = 1
            if any(
                v.GetIdx() not in members for v in m.GetAtomWithIdx(a).GetNeighbors()
            ):
                joint[a, 1] = 1
                sites.append(i)
        if len(ring) == 6 and all(m.GetAtomWithIdx(a).GetIsAromatic() for a in ring):
            for i in sites:
                for j in sites:
                    if i != j:
                        joint[ring[i], 3 + min(abs(i - j), 6 - abs(i - j))] = 1
    atoms = np.array(
        [
            [
                ATOM.get(a.GetAtomicNum(), 36),
                min(a.GetDegree(), 6),
                min(6, max(0, a.GetFormalCharge() + 3)),
                HYB.get(int(a.GetHybridization()), 6),
                min(a.GetTotalNumHs(), 4),
                min(int(a.GetChiralTag()), 3),
                a.GetIsAromatic(),
                a.IsInRing(),
                a.GetAtomicNum(),
                min(a.GetTotalValence(), 255),
            ]
            for a in m.GetAtoms()
        ],
        np.uint8,
    )
    bonds = np.array(
        [
            (b.GetBeginAtomIdx(), b.GetEndAtomIdx(), round(2 * b.GetBondTypeAsDouble()))
            for b in m.GetBonds()
        ],
        dtype=np.int32,
    ).reshape(-1, 3)
    return np.column_stack([atoms, joint]), bonds, membership, len(parts)


def conformer(mol):
    n = mol.GetNumAtoms()
    missing = np.empty((0, 3), dtype=np.float32)
    if n < 2 or len(Chem.GetMolFrags(mol)) != 1:
        return "single_or_disconnected", missing
    if n > 150:
        return "oversize", missing
    if not AllChem.MMFFHasAllMoleculeParams(mol):
        return "no_mmff_params", missing
    p = AllChem.ETKDGv3()
    p.randomSeed = 42
    p.maxIterations = 3
    p.optimizerForceTol = 0.01
    p.timeout = 5
    try:
        if AllChem.EmbedMolecule(mol, p) < 0:
            return "embedding_failure", missing
        status = AllChem.MMFFOptimizeMolecule(mol, mmffVariant="MMFF94", maxIters=50)
        xyz = mol.GetConformer().GetPositions().astype(np.float32)
        if status < 0 or not np.isfinite(xyz).all():
            return "optimization_failure", missing
        return ("converged" if status == 0 else "iteration_limit"), xyz
    except (ValueError, RuntimeError):
        return "rdkit_error", missing


def graph_inputs(mol):
    raw, bonds, membership, count = graph(mol)
    n = len(raw)
    numeric = raw[:, 6:10] / np.array([1, 1, 118, 8], np.float32)
    one_hot = [np.eye(dim, dtype=np.float32)[raw[:, i]] for i, dim in enumerate(DIMS)]
    x = np.column_stack([*one_hot, numeric, raw[:, 10:]])
    # Single-molecule dense operators for the two grouped means in Hierarchy.
    i, j, order = bonds.T
    adjacency = np.zeros((n, n), np.float32)
    adjacency[i, j] = adjacency[j, i] = order / 2
    adjacency /= np.maximum(1, np.count_nonzero(adjacency, axis=1))[:, None]
    groups = (np.arange(count)[:, None] == membership).astype(np.float32)
    size = groups.sum(1, keepdims=True)
    groups /= size
    neighborhood = (raw[:, [1, 2, 4]] - np.array([0, 3, 0], np.float32)) / 4
    attrs = np.column_stack([x[:, :15], 1 - x[:, :15].sum(1), x[:, 67:], neighborhood])
    attrs = np.column_stack([groups @ attrs, np.log1p(size)])
    return dict(atoms=x, adjacency=adjacency, groups=groups, attrs=attrs)


def infer(smiles, mol):
    inputs = graph_inputs(mol)
    status, xyz = conformer(mol)
    if len(xyz):
        distances = ((xyz[:, None] - xyz[None]) ** 2).sum(-1)
        np.fill_diagonal(distances, np.inf)
        k = min(5, len(xyz) - 1)
        neighbors = distances.argpartition(k - 1, axis=1)[:, :k].astype(np.int64)
        coords = xyz
    else:
        # Keep tensor dimensions valid. The mask excludes this branch from fusion.
        coords = np.zeros((mol.GetNumAtoms(), 3), np.float32)
        neighbors = np.zeros((len(coords), 1), np.int64)
    inputs.update(language=language(smiles), xyz=coords, neighbors=neighbors,
                  mask=np.array([[True, True, bool(len(xyz))]]))
    binary, reg, category, gates = (v[0] for v in network.run(None, inputs))
    j = SCHEMA['log_index']
    reg[j] = np.expm1(reg[j])
    if (not all(np.isfinite(x).all() for x in (binary, reg, category, gates))
            or not np.isclose(gates.sum(), 1) or not np.isclose(category.sum(), 1)
            or gates.min() < 0 or (not len(xyz) and gates[2] != 0)):
        raise ValueError("Invalid network output")
    def values(keys, numbers):
        return dict(zip(keys, numbers.tolist(), strict=True))

    endpoints = {
        'regression': values(SCHEMA['regression'], reg),
        'binary': values(SCHEMA['binary'], binary),
        'category': {'name': SCHEMA['category'], 'label': SCHEMA['classes'][int(category.argmax())],
                     'probabilities': values(SCHEMA['classes'], category)},
    }
    return endpoints, gates.tolist(), status, xyz
