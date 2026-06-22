import argparse
import csv
import glob
import os
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import torch
from rdkit import Chem


def to_cpu(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu()
    if isinstance(x, np.ndarray):
        return torch.from_numpy(x)
    return x


def normalize_pos(pos):
    """Convert coordinates to a numpy.float64 array with shape [N, 3]."""
    if isinstance(pos, torch.Tensor):
        pos = pos.detach().cpu().numpy()
    elif isinstance(pos, list):
        pos = np.asarray(pos)

    if not isinstance(pos, np.ndarray):
        raise TypeError(f"pos should be torch.Tensor / numpy.ndarray / list, got {type(pos)}")

    pos = np.asarray(pos, dtype=np.float64)

    if pos.ndim != 2 or pos.shape[1] != 3:
        raise ValueError(f"pos should have shape [N, 3], got {pos.shape}")

    return pos


def normalize_atom_type(v):
    """Convert predicted atom-type outputs to a one-dimensional long tensor."""
    if isinstance(v, np.ndarray):
        v = torch.from_numpy(v)
    elif isinstance(v, list):
        v = torch.tensor(v)

    v = to_cpu(v)

    if not isinstance(v, torch.Tensor):
        raise TypeError(f"pred_ligand_v should be torch.Tensor/ndarray/list, got {type(v)}")

    if v.dim() == 1:
        return v.long()

    if v.dim() == 2:
        return v.argmax(dim=-1).long()

    raise ValueError(f"Unsupported pred_ligand_v shape: {tuple(v.shape)}")


def iter_samples(obj: Any) -> Iterable[Tuple[int, torch.Tensor, torch.Tensor, Dict[str, Any]]]:
    """Yield samples from common saved `.pt` result formats."""
    meta = {}

    if isinstance(obj, dict) and "pred_ligand_pos" in obj and "pred_ligand_v" in obj:
        pos_all = obj["pred_ligand_pos"]
        v_all = obj["pred_ligand_v"]

        if "data" in obj:
            meta["data"] = obj["data"]

        if isinstance(pos_all, list) and isinstance(v_all, list):
            for i, (pos, v) in enumerate(zip(pos_all, v_all)):
                yield i, to_cpu(pos), normalize_atom_type(v), meta
            return

        if isinstance(pos_all, torch.Tensor) and isinstance(v_all, torch.Tensor):
            pos_all = to_cpu(pos_all)
            v_all = to_cpu(v_all)

            if pos_all.dim() == 3:
                for i in range(pos_all.size(0)):
                    yield i, pos_all[i], normalize_atom_type(v_all[i]), meta
                return

    if isinstance(obj, list):
        for i, item in enumerate(obj):
            if isinstance(item, dict) and "pred_ligand_pos" in item and "pred_ligand_v" in item:
                yield i, to_cpu(item["pred_ligand_pos"]), normalize_atom_type(item["pred_ligand_v"]), item
        return

    raise ValueError("Unsupported .pt format. Please inspect torch.load(pt_path).keys() first.")


def extract_protein_id(pt_path: str, meta: Dict[str, Any]) -> str:
    """Extract a protein identifier when available; otherwise use the file name."""
    basename = os.path.splitext(os.path.basename(pt_path))[0]

    data = meta.get("data", None)
    if data is None:
        return basename

    for attr_name in ["protein_filename", "protein_file", "protein_path", "protein_name"]:
        if hasattr(data, attr_name):
            val = getattr(data, attr_name)
            if isinstance(val, str) and val:
                return os.path.basename(val)

    if isinstance(data, dict):
        for key in ["protein_filename", "protein_file", "protein_path", "protein_name"]:
            val = data.get(key, None)
            if isinstance(val, str) and val:
                return os.path.basename(val)

    return basename


def reconstruct_mol(pos, atom_type):
    """Reconstruct an RDKit molecule from generated coordinates and atom types."""
    from utils import transforms
    from utils.reconstruct import reconstruct_from_generated

    pos = normalize_pos(pos)
    atom_type = normalize_atom_type(atom_type)

    atom_mode = "add_aromatic"
    pred_atom_type = transforms.get_atomic_number_from_index(atom_type, mode=atom_mode)
    pred_aromatic = transforms.is_aromatic_from_index(atom_type, mode=atom_mode)

    if isinstance(pred_atom_type, torch.Tensor):
        pred_atom_type = pred_atom_type.detach().cpu().tolist()
    elif isinstance(pred_atom_type, np.ndarray):
        pred_atom_type = pred_atom_type.tolist()

    if isinstance(pred_aromatic, torch.Tensor):
        pred_aromatic = pred_aromatic.detach().cpu().tolist()
    elif isinstance(pred_aromatic, np.ndarray):
        pred_aromatic = pred_aromatic.tolist()

    mol = reconstruct_from_generated(pos, pred_atom_type, pred_aromatic)

    if mol is None:
        raise ValueError("Reconstruction returned None")

    Chem.SanitizeMol(mol)
    return mol


def pt_to_rows(pt_path: str) -> List[Dict[str, Any]]:
    obj = torch.load(pt_path, map_location="cpu")
    rows = []

    for sample_idx, pos, atom_type, meta in iter_samples(obj):
        protein_id = extract_protein_id(pt_path, meta)
        row = {
            "pt_file": os.path.basename(pt_path),
            "protein_id": protein_id,
            "sample_id": sample_idx,
            "smiles": "",
            "success": 0,
            "error": "",
        }

        try:
            mol = reconstruct_mol(pos, atom_type)
            row["smiles"] = Chem.MolToSmiles(mol, isomericSmiles=True)
            row["success"] = 1
        except Exception as e:
            row["error"] = str(e)

        rows.append(row)

    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input_glob",
        type=str,
        required=True,
        help='Input pattern, for example: "outputs/*.pt" or "experiments/my_run/**/*.pt"',
    )
    parser.add_argument(
        "--output_csv",
        type=str,
        required=True,
        help="Output CSV path",
    )
    args = parser.parse_args()

    pt_files = sorted(glob.glob(args.input_glob, recursive=True))
    if not pt_files:
        raise FileNotFoundError(f"No pt files matched: {args.input_glob}")

    all_rows = []
    for pt_path in pt_files:
        print(f"[INFO] Processing: {pt_path}")
        rows = pt_to_rows(pt_path)
        all_rows.extend(rows)

    os.makedirs(os.path.dirname(args.output_csv) or ".", exist_ok=True)

    with open(args.output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["pt_file", "protein_id", "sample_id", "smiles", "success", "error"],
        )
        writer.writeheader()
        writer.writerows(all_rows)

    n_total = len(all_rows)
    n_success = sum(r["success"] for r in all_rows)
    print(f"[DONE] Saved to: {args.output_csv}")
    print(f"[DONE] Total samples: {n_total}")
    print(f"[DONE] Success: {n_success}")
    print(f"[DONE] Failed: {n_total - n_success}")


if __name__ == "__main__":
    main()
