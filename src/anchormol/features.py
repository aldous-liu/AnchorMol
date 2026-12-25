"""Molecular featurisation for the five-channel AnchorMol model.

Views (in the frozen order M, K, P, A):
  M  Morgan radius-2, 2048 bits, chirality on, hex payload (512 chars)
  K  MACCS keys, 166 bits, RDKit ToBitString()[1:] (166 chars of 0/1)
  P  PubChem 881-bit fingerprint, 881 bits, external 111-byte payload
  A  Atom-pair, 2048 bits, chirality on, hex payload (512 chars)

Feature matrix column layout (5,143 columns):
  M: 0..1023   M1 (first 1024 Morgan bits)
  M: 1024..2047 M2 (second 1024 Morgan bits)
  K: 2048..2213 (166 bits)
  P: 2214..3094 (881 bits)
  A: 3095..4118 (1024 atom-pair bits)
  A: 4119..5142 (1024 atom-pair bits)

PubChem 881-bit layout
-----------------------
External (PUG REST ``Fingerprint2D``) payload: 111 bytes, MSB-first within
each byte; the 881st bit is bit 7 (0x80) of the final byte and the low seven
bits of the final byte are padding.  The frozen carry-10 pipeline stored this
payload verbatim but decoded it with a little-endian bit unpacker, so model
column k equals external bit ``8*(k//8) + 7 - (k%8)`` for ``k < 880``.  Column
880 of the frozen matrix was a padding column (always 0) because the
little-endian decode dropped external bit 881.  Every A_v1 payload has final
byte 0x00, so restoring external bit 881 in column 880 is numerically identical
on all historical inputs while removing the silent last-bit loss.  The mapping
is explicit in :func:`pubchem_payload_to_model_bits` and tested in both
directions for zero-based bit numbers 0, 7, 8 and 880.
"""

from __future__ import annotations

import base64
import struct
from typing import Dict, Iterable, List, Sequence

import numpy as np

VIEW_SPEC = {
    "M": ("morgan_hex", 2048, "hex"),
    "K": ("maccs_bits", 166, "bin"),
    "P": ("pubchem_fp881_hex", 881, "hex881"),
    "A": ("atom_pair_hex", 2048, "hex"),
}
VIEW_ORDER = ("M", "K", "P", "A")
TOTAL_DIM = 5143

PUBCHEM_BITS = 881
PUBCHEM_PAYLOAD_BYTES = 111
PUBCHEM_HEADER_BYTES = 4


def bits_to_array(kind: str, value: str) -> np.ndarray:
    """Convert one view payload to a uint8 0/1 vector."""
    if kind == "bin":
        text = value.strip()
        if any(ch not in "01" for ch in text):
            raise ValueError("binary fingerprint payload must contain only 0/1")
        return np.frombuffer(text.encode("ascii"), dtype=np.uint8) - ord("0")
    if kind not in ("hex", "hex881"):
        raise ValueError(f"unsupported fingerprint encoding: {kind}")
    raw = bytes.fromhex(value.strip())
    if kind == "hex881":
        return pubchem_payload_to_model_bits(raw)
    return np.unpackbits(np.frombuffer(raw, dtype=np.uint8), bitorder="little")


def pubchem_payload_to_model_bits(payload) -> np.ndarray:
    """Decode an external 111-byte PUG payload into the 881 model columns.

    Columns 0..879 keep the frozen little-endian layout; column 880 receives
    the external 881st bit (0x80 of the final byte) instead of the historical
    always-zero padding column.  The final byte must carry external padding
    only in its low seven bits.
    """
    raw = bytes.fromhex(payload.strip()) if isinstance(payload, str) else bytes(payload)
    if len(raw) != PUBCHEM_PAYLOAD_BYTES:
        raise ValueError(
            f"PubChem 881-bit payload must be 111 bytes (222 hex chars), got {len(raw)}"
        )
    if raw[-1] & 0x7F:
        raise ValueError("PubChem 881-bit payload has non-zero padding bits in the final byte")
    bits = np.zeros(PUBCHEM_BITS, dtype=np.uint8)
    bits[:880] = np.unpackbits(np.frombuffer(raw, dtype=np.uint8), bitorder="little")[:880]
    bits[880] = (raw[-1] >> 7) & 1
    return bits


def model_bits_to_pubchem_payload(bits) -> str:
    """Encode the 881 model columns back to an external 111-byte payload."""
    arr = np.asarray(bits, dtype=np.uint8).reshape(-1)
    if arr.size != PUBCHEM_BITS:
        raise ValueError(f"expected {PUBCHEM_BITS} bit values, got {arr.size}")
    if arr.max(initial=0) > 1:
        raise ValueError("bit values must be 0 or 1")
    payload = bytearray(np.packbits(arr[:880], bitorder="little").tobytes())
    payload.append(int(arr[880]) << 7)
    return bytes(payload).hex()


def external_bit_to_model_column(bit: int) -> int:
    """Map a zero-based external PUG bit number to the model column number."""
    if bit == 880:
        return 880
    if not 0 <= bit < PUBCHEM_BITS:
        raise ValueError(f"PubChem bit number out of range: {bit}")
    return 8 * (bit // 8) + 7 - (bit % 8)


def model_column_to_external_bit(column: int) -> int:
    """Map a zero-based model column number back to the external PUG bit number."""
    if column == 880:
        return 880
    if not 0 <= column < PUBCHEM_BITS:
        raise ValueError(f"model column out of range: {column}")
    return 8 * (column // 8) + 7 - (column % 8)


def parse_pubchem_fp881(value: str) -> str:
    """Validate and normalise a PubChem 881-bit fingerprint payload.

    Accepted inputs are the 111-byte payload as 222 hex chars or the 115-byte
    form with a 4-byte big-endian length header equal to 881.  The final byte
    must have its low seven padding bits clear (external layout).  The return
    value is the canonical 222-char lowercase hex payload.
    """
    text = (value or "").strip()
    if not text:
        raise ValueError("empty PubChem 881-bit fingerprint")
    try:
        raw = bytes.fromhex(text)
    except ValueError as exc:
        raise ValueError(f"PubChem fingerprint is not valid hex: {exc}") from exc
    if len(raw) == PUBCHEM_HEADER_BYTES + PUBCHEM_PAYLOAD_BYTES:
        header = struct.unpack(">I", raw[:4])[0]
        if header != PUBCHEM_BITS:
            raise ValueError(f"PubChem length header must be 881, got {header}")
        raw = raw[4:]
    if len(raw) != PUBCHEM_PAYLOAD_BYTES:
        raise ValueError(
            f"PubChem 881-bit payload must be 111 bytes (222 hex chars), got {len(raw)} bytes"
        )
    if raw[-1] & 0x7F:
        raise ValueError("PubChem 881-bit payload has non-zero padding bits in the final byte")
    return raw.hex()


def pug_base64_to_payload_hex(value: str) -> str:
    """Decode a PUG REST ``Fingerprint2D`` base64 value to payload hex.

    PUG responses carry the 111-byte payload either bare or preceded by a
    4-byte big-endian length header equal to 881; both forms are accepted and
    normalised to the 222-char payload hex.
    """
    raw = base64.b64decode((value or "").strip(), validate=True)
    if len(raw) == PUBCHEM_HEADER_BYTES + PUBCHEM_PAYLOAD_BYTES:
        header = struct.unpack(">I", raw[:4])[0]
        if header != PUBCHEM_BITS:
            raise ValueError(f"PubChem length header must be 881, got {header}")
        raw = raw[4:]
    if len(raw) != PUBCHEM_PAYLOAD_BYTES:
        raise ValueError(f"PubChem payload must be 111 bytes, got {len(raw)}")
    if raw[-1] & 0x7F:
        raise ValueError("PubChem 881-bit payload has non-zero padding bits in the final byte")
    return raw.hex()


def featurize_smiles(smiles: str) -> Dict[str, object]:
    """Compute canonical SMILES, InChIKey and M/K/A views for one SMILES."""
    from rdkit import Chem
    from rdkit.Chem import MACCSkeys, rdFingerprintGenerator

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("RDKit could not parse SMILES")
    morgan = rdFingerprintGenerator.GetMorganGenerator(
        radius=2, fpSize=2048, includeChirality=True
    ).GetFingerprint(mol)
    atom_pair = rdFingerprintGenerator.GetAtomPairGenerator(
        fpSize=2048, includeChirality=True
    ).GetFingerprint(mol)
    maccs = MACCSkeys.GenMACCSKeys(mol)
    return {
        "canonical_smiles": Chem.MolToSmiles(mol),
        "inchikey": Chem.MolToInchiKey(mol),
        "morgan_hex": __import__("rdkit").DataStructs.BitVectToBinaryText(morgan).hex(),
        "atom_pair_hex": __import__("rdkit").DataStructs.BitVectToBinaryText(atom_pair).hex(),
        "maccs_bits": maccs.ToBitString()[1:],
    }


def build_feature_matrix(
    rows: Sequence[Dict[str, object]], views: Iterable[str] = VIEW_ORDER
) -> np.ndarray:
    """Assemble a float32 (n, 5143) matrix from per-row view payloads."""
    blocks: List[np.ndarray] = []
    for view in views:
        field, width, kind = VIEW_SPEC[view]
        vectors = []
        for row in rows:
            if field not in row or row[field] is None:
                raise ValueError(f"missing fingerprint view {view} ({field})")
            arr = bits_to_array(kind, str(row[field]))
            if arr.shape[0] != width:
                raise ValueError(f"{view} bit width {arr.shape[0]} != {width}")
            vectors.append(arr)
        blocks.append(np.stack(vectors).astype(np.float32))
    matrix = np.concatenate(blocks, axis=1).astype(np.float32)
    if matrix.shape[1] != TOTAL_DIM:
        raise ValueError(f"feature matrix width {matrix.shape[1]} != {TOTAL_DIM}")
    return matrix
