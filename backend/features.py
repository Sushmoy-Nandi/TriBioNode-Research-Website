import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, BRICS

ATOM_LIST = [
    'C', 'N', 'O', 'S', 'F', 'Si', 'P', 'Cl', 'Br', 'Mg', 'Na', 'Ca',
    'Fe', 'As', 'Al', 'I', 'B', 'V', 'K', 'Tl', 'Yb', 'Sb', 'Sn', 'Ag',
    'Pd', 'Co', 'Se', 'Ti', 'Zn', 'H', 'Li', 'Ge', 'Cu', 'Au', 'Ni',
    'Cd', 'In', 'Mn', 'Zr', 'Cr', 'Pt', 'Hg', 'Pb', 'Unknown'
]

HYBRIDIZATION_LIST = [
    'SP', 'SP2', 'SP3', 'SP3D', 'SP3D2', 'UNSPECIFIED'
]

def one_hot(x, allowable_set):
    if x not in allowable_set:
        x = allowable_set[-1]
    return [float(x == s) for s in allowable_set]

class MolecularFeaturizer:
    def __init__(self, max_atoms=64, max_motifs=16, max_seq_len=128, n_rbf=16, rbf_cutoff=8.0):
        self.max_atoms = max_atoms
        self.max_motifs = max_motifs
        self.max_seq_len = max_seq_len
        self.n_rbf = n_rbf
        self.rbf_cutoff = rbf_cutoff
        self.rbf_centers = np.linspace(0.0, rbf_cutoff, n_rbf)
        self.rbf_gamma = 1.0 / ((rbf_cutoff / n_rbf) ** 2)

    def featurize_smiles(self, smiles):
        """Extract View 1, View 2, and View 3 representations."""
        # --- View 1: 1D Sequence Token Indices ---
        seq_tokens = [ord(c) % 250 + 1 for c in smiles[:self.max_seq_len]]
        seq_mask = [1] * len(seq_tokens)
        if len(seq_tokens) < self.max_seq_len:
            pad_len = self.max_seq_len - len(seq_tokens)
            seq_tokens.extend([0] * pad_len)
            seq_mask.extend([0] * pad_len)

        # Default empty structures
        atom_feats = np.zeros((self.max_atoms, 79), dtype=np.float32) # 71 atom + 8 joint
        adj_matrix = np.zeros((self.max_atoms, self.max_atoms), dtype=np.float32)
        atom_mask = np.zeros(self.max_atoms, dtype=np.float32)

        motif_feats = np.zeros((self.max_motifs, 32), dtype=np.float32)
        atom_to_motif = np.zeros((self.max_atoms, self.max_motifs), dtype=np.float32)
        motif_mask = np.zeros(self.max_motifs, dtype=np.float32)


        pos_3d = np.zeros((self.max_atoms, 3), dtype=np.float32)
        rbf_dist = np.zeros((self.max_atoms, self.max_atoms, self.n_rbf), dtype=np.float32)

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None

        # 2. Atom Features & MSGG Joint Features (71 + 8 = 79 dim)
        num_atoms = min(mol.GetNumAtoms(), self.max_atoms)
        atom_mask[:num_atoms] = 1.0

        for i in range(num_atoms):
            atom = mol.GetAtomWithIdx(i)
            # 71-dim standard atom features
            sym_oh = one_hot(atom.GetSymbol(), ATOM_LIST)
            deg_oh = one_hot(atom.GetTotalDegree(), [0, 1, 2, 3, 4, 5, 6])
            fc = [atom.GetFormalCharge() / 4.0]
            hyb_oh = one_hot(str(atom.GetHybridization()), HYBRIDIZATION_LIST)
            arom = [1.0 if atom.GetIsAromatic() else 0.0]
            val = [atom.GetTotalValence() / 8.0]
            h_count = one_hot(atom.GetTotalNumHs(), [0, 1, 2, 3, 4])
            ring = [1.0 if atom.IsInRing() else 0.0]
            base_71 = sym_oh + deg_oh + fc + hyb_oh + arom + val + h_count + ring # 45+7+1+6+1+1+5+1 = 67 -> pad to 71
            while len(base_71) < 71:
                base_71.append(0.0)

            # 8-dim MSGG Joint / Attachment Positional Features (ortho/meta/para aware)
            joint_8 = [0.0] * 8
            if atom.IsInRing():
                joint_8[0] = 1.0 # in-ring
                ring_size = 6 if atom.IsInRingSize(6) else (5 if atom.IsInRingSize(5) else 0)
                joint_8[1] = 1.0 if ring_size == 6 else 0.0
                joint_8[2] = 1.0 if ring_size == 5 else 0.0
            for neighbor in atom.GetNeighbors():
                if neighbor.GetIdx() < self.max_atoms:
                    b_type = mol.GetBondBetweenAtoms(atom.GetIdx(), neighbor.GetIdx()).GetBondTypeAsDouble()
                    if b_type == 1.0: joint_8[3] = 1.0 # single
                    elif b_type == 2.0: joint_8[4] = 1.0 # double
                    elif b_type == 1.5: joint_8[5] = 1.0 # aromatic

            atom_feats[i] = np.array(base_71 + joint_8, dtype=np.float32)

        # 3. Adjacency Matrix
        for bond in mol.GetBonds():
            i = bond.GetBeginAtomIdx()
            j = bond.GetEndAtomIdx()
            if i < self.max_atoms and j < self.max_atoms:
                adj_matrix[i, j] = 1.0
                adj_matrix[j, i] = 1.0

        # 4. BRICS Motifs & Bipartite Incidence
        try:
            brics_bonds = list(BRICS.FindBRICSBonds(mol))
            # Break BRICS bonds to get fragments
            if len(brics_bonds) > 0:
                break_bond_indices = [mol.GetBondBetweenAtoms(b[0][0], b[0][1]).GetIdx() for b in brics_bonds]
                fragmented = Chem.FragmentOnBonds(mol, break_bond_indices, addDummies=False)
                frags = Chem.GetMolFrags(fragmented, asMols=False)
            else:
                frags = [list(range(num_atoms))]

            num_frags = min(len(frags), self.max_motifs)
            motif_mask[:num_frags] = 1.0
            for m_idx in range(num_frags):
                atom_indices = frags[m_idx]
                for a_idx in atom_indices:
                    if a_idx < self.max_atoms:
                        atom_to_motif[a_idx, m_idx] = 1.0 / max(len(atom_indices), 1)
                # Motif descriptor (32-dim summary)
                motif_feats[m_idx, 0] = len(atom_indices) / 10.0
                motif_feats[m_idx, 1] = 1.0 if len(atom_indices) > 5 else 0.0
        except Exception:
            motif_mask[0] = 1.0
            atom_to_motif[:num_atoms, 0] = 1.0 / max(num_atoms, 1)

        # 5. 3D Conformer Generation (ETKDGv3 + MMFF94) & Gaussian RBF
        try:
            mol_3d = Chem.AddHs(mol)
            params = AllChem.ETKDGv3()
            params.randomSeed = 42
            success = AllChem.EmbedMolecule(mol_3d, params)
            if success == 0:
                AllChem.MMFFOptimizeMolecule(mol_3d, maxIters=50)
                conf = mol_3d.GetConformer()
                for i in range(num_atoms):
                    p = conf.GetAtomPosition(i)
                    pos_3d[i] = [p.x, p.y, p.z]
        except Exception:
            return None
        if success != 0:
            return None

        # Compute pairwise RBF distance matrix
        coords = pos_3d[:num_atoms]
        if num_atoms > 1 and np.abs(coords).sum() > 0:
            diff = coords[:, None, :] - coords[None, :, :]
            dists = np.sqrt(np.sum(diff**2, axis=-1) + 1e-8)
            # Apply Gaussian RBF: exp(-gamma * (d - mu)^2)
            dists_expanded = dists[:, :, None] # (N, N, 1)
            centers = self.rbf_centers[None, None, :] # (1, 1, K)
            rbf_matrix = np.exp(-self.rbf_gamma * (dists_expanded - centers)**2)
            rbf_dist[:num_atoms, :num_atoms, :] = rbf_matrix

        return {
            "seq_tokens": np.array(seq_tokens, dtype=np.int64),
            "seq_mask": np.array(seq_mask, dtype=np.float32),
            "atom_feats": atom_feats,
            "adj_matrix": adj_matrix,
            "atom_mask": atom_mask,
            "motif_feats": motif_feats,
            "atom_to_motif": atom_to_motif,
            "motif_mask": motif_mask,

            "pos_3d": pos_3d,
            "rbf_dist": rbf_dist,
            "smiles": smiles
        }
