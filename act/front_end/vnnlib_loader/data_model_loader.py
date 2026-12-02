#===- act/front_end/vnnlib/data_model_loader.py - VNNLIB Loader -------====#
# ACT: Abstract Constraint Transformer
# Copyright (C) 2025– ACT Team
#
# Licensed under the GNU Affero General Public License v3.0 or later (AGPLv3+).
# Distributed without any warranty; see <http://www.gnu.org/licenses/>.
#===---------------------------------------------------------------------===#
#
# Purpose:
#   Download, list, and load VNNLIB benchmarks from VNN-COMP repository.
#   Repository base URL(s) are overridable via the ACT_VNNCOMP_REPO_URL env var
#   (comma-separated); the default targets the VNN-COMP 2026 benchmark mirror.
#
#===---------------------------------------------------------------------===#

from __future__ import annotations
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Any, List, Dict, Optional, Sequence, Tuple
import ast
import itertools
import os
import logging
import csv
import urllib.request
import shutil
import gzip
import torch
import torch.nn as nn

from act.util.path_config import get_vnnlib_data_root
from act.util.download_utils import UNAVAILABLE, is_source_unreachable
from act.front_end.vnnlib_loader.onnx_converter import (
    convert_onnx_instance,
    convert_onnx_to_pytorch,
    get_onnx_input_shape,
    ONNXConversionError
)
from act.front_end.vnnlib_loader.vnnlib_parser import (
    LiftedTerms,
    MultiNetworkLayout,
    lifted_output_terms,
    multi_network_layout,
    parse_vnnlib_to_tensors,
    extract_label_from_vnnlib,
    UnsupportedSpecError,
    VNNLibParseError
)
from act.front_end.spec_creator_base import LabeledInputTensor

logger = logging.getLogger(__name__)


# Base URLs laid out as <benchmark>/<version>/<file>, tried in order for every file:
# the VNN-COMP 2026 GitHub repository, then the public share from which that
# repository's setup.sh fetches the ONNX files too large for GitHub.
VNNCOMP_REPO_URLS = os.environ.get(
    "ACT_VNNCOMP_REPO_URL",
    "https://raw.githubusercontent.com/VNN-COMP/vnncomp2026_benchmarks/main/benchmarks,"
    "https://rwth-aachen.sciebo.de/public.php/dav/files/gEMDMstBiSHAAAS",
).split(",")
DEFAULT_BENCHMARK_VERSION = "2.0"


def _unavailable_category(
    category: str, category_dir: Path, created: bool, errors: Sequence[Exception]
) -> Dict[str, Any]:
    """Remove the partial category this call created and report its source as unavailable."""
    if created:
        shutil.rmtree(category_dir)
    outage = next(e for e in errors if is_source_unreachable(e))
    return {
        'status': UNAVAILABLE,
        'message': f"Cannot reach the VNN-COMP source for '{category}': {outage}",
    }


def _normalize_rel_path(rel_path: str) -> str:
    rel_path = rel_path.strip()
    if rel_path.startswith("./"):
        rel_path = rel_path[2:]
    return rel_path.lstrip("/")


def _parse_onnx_field(onnx_field: str) -> List[Tuple[Optional[str], str]]:
    """Parse standard ONNX paths or dual-model list-of-tuples fields."""
    onnx_field = onnx_field.strip()
    if onnx_field.startswith("["):
        raw_entries = ast.literal_eval(onnx_field)
        entries: List[Tuple[Optional[str], str]] = [
            (str(role) if role is not None else None, str(model_path))
            for role, model_path in raw_entries
        ]
        return [(role, _normalize_rel_path(model_path)) for role, model_path in entries]
    return [(None, _normalize_rel_path(onnx_field))]


def _read_instance_rows(instances_file: Path) -> List[Tuple[str, str, str]]:
    """Read instances.csv as (onnx, vnnlib, timeout) rows, without its optional header."""
    with open(instances_file, 'r') as f:
        rows = list(csv.reader(f))
    if rows and len(rows[0]) >= 2 and rows[0][0].strip().lower() == 'onnx':
        rows = rows[1:]
    return [(row[0], row[1], row[2]) for row in rows if len(row) >= 3]


def _listed_files(rows: Sequence[Tuple[str, str, str]]) -> Tuple[set[str], set[str]]:
    """ONNX and VNNLIB paths, relative to the category directory, named by instances.csv rows."""
    onnx_files = {path for onnx_field, _, _ in rows for _, path in _parse_onnx_field(onnx_field)}
    vnnlib_files = {_normalize_rel_path(vnnlib_field) for _, vnnlib_field, _ in rows}
    return onnx_files, vnnlib_files


class _MultiNetworkModel(nn.Module):
    """Run the networks of a multi-network VNN-LIB 2.0 spec on one combined input.

    Each network reads its positions of the combined input (``layout.input_index``)
    through a fixed 0/1 selection, a bias-free Linear that ACT lowers to an exact
    DENSE layer; when every network reads the whole input (isomorphic-to) the input
    is passed through unchanged. Outputs concatenate as ``[f(x_f); g(x_g); ...]``,
    matching the parser's Y numbering.
    """

    def __init__(self, models: Sequence[nn.Module], layout: MultiNetworkLayout):
        super().__init__()
        self.models = nn.ModuleList(models)
        # Per-lane shape of each network input (declared shapes lead with batch 1).
        self.lane_shapes = [s[1:] if len(s) > 1 and s[0] == 1 else s for s in layout.input_shapes]
        # nn.Flatten modules (not Tensor.flatten), so per-layer soundness checks can
        # hook every FLATTEN the conversion emits.
        self.flatten_input = nn.Flatten()
        self.flatten_outputs = nn.ModuleList(nn.Flatten() for _ in models)
        self.selectors = nn.ModuleList()
        if not layout.shared_input:
            for index in layout.input_index:
                selector = nn.Linear(layout.num_inputs, len(index), bias=False)
                weight = torch.zeros(len(index), layout.num_inputs)
                weight[torch.arange(len(index)), torch.tensor(index)] = 1.0
                selector.weight = nn.Parameter(weight, requires_grad=False)
                self.selectors.append(selector)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.selectors:
            outputs = [model(x) for model in self.models]
        else:
            flat = self.flatten_input(x)
            outputs = [
                model(selector(flat).reshape(-1, *shape))
                for model, selector, shape in zip(self.models, self.selectors, self.lane_shapes)
            ]
        return torch.cat([flatten(out) for flatten, out in zip(self.flatten_outputs, outputs)], dim=1)


def _multi_network_model(models: Sequence[nn.Module], vnnlib_path: Path) -> Tuple[nn.Module, Tuple[int, ...]]:
    """Combine the converted networks of a multi-network instance; returns (model, input shape)."""
    layout = multi_network_layout(vnnlib_path)
    if layout is None or len(layout.names) != len(models):
        declared = 1 if layout is None else len(layout.names)
        raise UnsupportedSpecError(
            f"{Path(vnnlib_path).name} declares {declared} network(s), "
            f"but the instance gives {len(models)} ONNX models"
        )
    return _MultiNetworkModel(models, layout).eval(), layout.input_shape


def build_multi_network_model(
    onnx_paths: Sequence[Path], vnnlib_path: Path,
) -> Tuple[nn.Module, Tuple[int, ...]]:
    """Convert one ONNX file per network declared by ``vnnlib_path`` (in declaration
    order) and combine them; returns (model, input shape of the combined model)."""
    models = [convert_onnx_to_pytorch(Path(p), simplify=True).eval() for p in onnx_paths]
    return _multi_network_model(models, Path(vnnlib_path))


class _LiftedTermsModel(nn.Module):
    """Append a property's :class:`LiftedTerms` to the model outputs: ``[f(x) ; t_1 ; ...]``.

    Factor ``p`` of every term is read from ``[x ; f(x)]`` by a fixed 0/1
    selection (a Linear that ACT lowers to an exact DENSE; a term with fewer
    factors reads the constant 1 there), and the factors multiply elementwise,
    so verification bounds each product and a counterexample evaluates it exactly.
    """

    def __init__(self, model: nn.Module, lifted: LiftedTerms):
        super().__init__()
        self.model = model
        self.flatten_input, self.flatten_output = nn.Flatten(), nn.Flatten()  # hookable, as in _MultiNetworkModel
        width = lifted.num_inputs + lifted.num_outputs
        self.factors = nn.ModuleList()
        for position in range(max(len(term) for term in lifted.terms)):
            weight = torch.zeros(len(lifted.terms), width)
            bias = torch.zeros(len(lifted.terms))
            for row, term in enumerate(lifted.terms):
                if position < len(term):
                    kind, index = term[position]
                    weight[row, index if kind == "X" else lifted.num_inputs + index] = 1.0
                else:
                    bias[row] = 1.0
            factor = nn.Linear(width, len(lifted.terms))
            factor.weight = nn.Parameter(weight, requires_grad=False)
            factor.bias = nn.Parameter(bias, requires_grad=False)
            self.factors.append(factor)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outputs = self.flatten_output(self.model(x))
        variables = torch.cat([self.flatten_input(x), outputs], dim=1)
        lifted = self.factors[0](variables)
        for factor in self.factors[1:]:
            lifted = lifted * factor(variables)
        return torch.cat([outputs, lifted], dim=1)


def lift_spec_terms(model: nn.Module, vnnlib_path: Path) -> nn.Module:
    """The model whose outputs the property's rows read: ``model`` itself, or ``model``
    followed by the property's lifted terms (products of variables, inputs of output rows)."""
    lifted = lifted_output_terms(Path(vnnlib_path))
    return _LiftedTermsModel(model, lifted).eval() if lifted.terms else model


def download_vnnlib_category(
    category: str,
    root_dir: Optional[str] = None,
    force_redownload: bool = False
) -> Dict[str, Any]:
    """
    Download a VNNLIB benchmark category from VNN-COMP repository.
    
    Downloads instances.csv, ONNX models, and VNNLIB specifications
    for the specified category.
    
    Args:
        category: Benchmark category name (e.g., 'mnist_fc', 'cifar10_resnet')
        root_dir: Root directory for VNNLIB data (default: from path_config)
        force_redownload: If True, redownload even if exists
        
    Returns:
        Dict with download status and paths:
        - status: 'success', 'error', or 'unavailable' (source unreachable)
        - message: Status message
        - category_path: Path to category directory
        - num_instances: Number of instances downloaded
        
    Example:
        >>> result = download_vnnlib_category("mnist_fc")
        >>> print(result['num_instances'])
        100
    """
    if root_dir is None:
        root_dir = get_vnnlib_data_root()
    
    # Import here to avoid circular dependency
    from act.front_end.vnnlib_loader.category_mapping import CATEGORY_MAPPING
    
    info: Dict[str, Any] = CATEGORY_MAPPING.get(category, {})
    repo_name = str(info.get('repo_name', category))
    version = str(info.get('version', DEFAULT_BENCHMARK_VERSION))
    repo_prefix = f"{repo_name}/{version}"
    
    category_dir = Path(root_dir) / category
    onnx_dir = category_dir / "onnx"
    vnnlib_dir = category_dir / "vnnlib"
    instances_file = category_dir / "instances.csv"
    # Becomes instances.csv only once every file it lists is in place (see the check below).
    partial_instances_file = category_dir / "instances.csv.part"
    
    # Downloaded only if the last download finished (one that did not, --force included, leaves
    # instances.csv.part) and every file instances.csv names is present (a failed download by
    # an older version left instances.csv in a partial category).
    if instances_file.exists() and not partial_instances_file.exists() and not force_redownload and all(
        (category_dir / path).exists()
        for path in itertools.chain(*_listed_files(_read_instance_rows(instances_file)))
    ):
        logger.info(f"Category '{category}' already downloaded at {category_dir}")
        
        return {
            'status': 'success',
            'message': f"Category '{category}' already exists",
            'category_path': str(category_dir),
            'num_instances': len(_read_instance_rows(instances_file))
        }
    
    # Create directories
    category_is_new = not category_dir.exists()
    onnx_dir.mkdir(parents=True, exist_ok=True)
    vnnlib_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"Downloading VNNLIB category: {category} (repo: {repo_name}, version: {version})")
    
    # Try multiple repository URLs
    successful_base_url = None
    source_errors: List[Exception] = []
    for base_url in VNNCOMP_REPO_URLS:
        instances_url = f"{base_url}/{repo_prefix}/instances.csv"
        logger.info(f"Trying: {instances_url}")
        
        try:
            urllib.request.urlretrieve(instances_url, partial_instances_file)
            successful_base_url = base_url
            logger.info(f"✓ Successfully downloaded from {base_url}")
            break
        except Exception as e:
            logger.debug(f"Failed to download from {base_url}: {e}")
            source_errors.append(e)
            continue
    
    if successful_base_url is None:
        if any(is_source_unreachable(e) for e in source_errors):
            return _unavailable_category(category, category_dir, category_is_new, source_errors)
        return {
            'status': 'error',
            'message': f"Failed to download instances.csv from all sources. Tried {len(VNNCOMP_REPO_URLS)} repositories."
        }
    
    # Parse instances.csv to get ONNX and VNNLIB files
    instances = _read_instance_rows(partial_instances_file)
    onnx_files, vnnlib_files = _listed_files(instances)
    
    logger.info(f"Found {len(instances)} instances in category '{category}'")
    
    # Download ONNX and VNNLIB files, each from the first base URL that has it
    downloaded_onnx: set[str] = set()
    downloaded_vnnlib: set[str] = set()
    all_files: List[Tuple[str, set[str]]] = [(rel_path, downloaded_onnx) for rel_path in sorted(onnx_files)]
    all_files.extend((rel_path, downloaded_vnnlib) for rel_path in sorted(vnnlib_files))
    
    for idx, (rel_path, downloaded_set) in enumerate(all_files, 1):
        target_path = category_dir / rel_path
        target_path.parent.mkdir(parents=True, exist_ok=True)
        # Renamed to target_path once complete, so an interrupted download leaves the previous
        # file or none under that name, never a truncated one.
        partial_path = target_path.with_name(f"{target_path.name}.part")
        
        # Try compressed first, then uncompressed.
        tried_urls = []
        file_errors: List[Exception] = []
        success = False
        
        for base_url, extension in itertools.product(VNNCOMP_REPO_URLS, ['.gz', '']):
            file_url = f"{base_url}/{repo_prefix}/{rel_path}{extension}"
            tried_urls.append(file_url)
            
            try:
                logger.debug(f"[{idx}/{len(all_files)}] Trying {file_url}")
                
                if extension == '.gz':
                    # Download compressed file
                    gz_path = target_path.parent / f"{target_path.name}.gz"
                    urllib.request.urlretrieve(file_url, gz_path)
                    
                    # Decompress
                    with gzip.open(gz_path, 'rb') as f_in:
                        with open(partial_path, 'wb') as f_out:
                            shutil.copyfileobj(f_in, f_out)
                    
                    # Remove .gz file
                    gz_path.unlink()
                    logger.debug(f"  ✓ Decompressed {rel_path}")
                else:
                    # Download uncompressed file
                    urllib.request.urlretrieve(file_url, partial_path)
                
                partial_path.replace(target_path)
                downloaded_set.add(rel_path)
                success = True
                break
            except Exception as e:
                logger.debug(f"  Failed with {extension}: {e}")
                file_errors.append(e)
                continue
        
        if not success and any(is_source_unreachable(e) for e in file_errors):
            return _unavailable_category(category, category_dir, category_is_new, file_errors)
        assert success, f"Failed to download {rel_path} from any of {tried_urls}"
    
    partial_instances_file.replace(instances_file)
    logger.info(
        f"Successfully downloaded category '{category}': "
        f"{len(instances)} instances, {len(downloaded_onnx)} ONNX models, "
        f"{len(downloaded_vnnlib)} VNNLIB specs"
    )
    
    return {
        'status': 'success',
        'message': f"Downloaded {len(instances)} instances",
        'category_path': str(category_dir),
        'num_instances': len(instances)
    }


def list_downloaded_pairs(root_dir: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    List all downloaded VNNLIB benchmark instances.
    
    Mirrors torchvision/data_model_loader.list_downloaded_pairs() interface.
    Each instance is treated as a (onnx_model, vnnlib_spec) pair.
    
    Args:
        root_dir: Root directory for VNNLIB data (default: from path_config)
        
    Returns:
        List of dicts with instance information:
        - category: Benchmark category
        - onnx_model: ONNX model filename
        - vnnlib_spec: VNNLIB spec filename
        - timeout: Verification timeout
        - paths: Dict with onnx_path and vnnlib_path
        
    Example:
        >>> pairs = list_downloaded_pairs()
        >>> for pair in pairs:
        ...     print(f"{pair['category']}: {pair['onnx_model']}")
    """
    if root_dir is None:
        root_dir = get_vnnlib_data_root()
    
    root_path = Path(root_dir)
    if not root_path.exists():
        return []
    
    all_instances = []
    
    for category_dir in root_path.iterdir():
        if not category_dir.is_dir():
            continue
        
        instances_file = category_dir / "instances.csv"
        if not instances_file.exists():
            continue
        
        for onnx_field, vnnlib_file, timeout in _read_instance_rows(instances_file):
            onnx_entries = _parse_onnx_field(onnx_field)
            vnnlib_rel = _normalize_rel_path(vnnlib_file)
            
            onnx_paths = [category_dir / onnx_rel for _, onnx_rel in onnx_entries]
            vnnlib_path = category_dir / vnnlib_rel
            
            # Only include if all referenced files exist
            if all(onnx_path.exists() for onnx_path in onnx_paths) and vnnlib_path.exists():
                first_onnx_rel = onnx_entries[0][1]
                paths: Dict[str, Any] = {
                    'onnx': str(onnx_paths[0]),
                    'vnnlib': str(vnnlib_path)
                }
                if len(onnx_entries) > 1:
                    paths['onnx_models'] = [str(onnx_path) for onnx_path in onnx_paths]
                
                all_instances.append({
                    'category': category_dir.name,
                    'onnx_model': first_onnx_rel,
                    'onnx_models': onnx_entries,
                    'vnnlib_spec': vnnlib_rel,
                    'timeout': float(timeout) if timeout else None,
                    'is_dual_model': len(onnx_entries) > 1,
                    'paths': paths
                })
    
    return all_instances


def _parse_vnnlib_with_shape_probe(vnnlib_path, pytorch_model, input_shape):
    """Parse VNNLib, reshape input tensor to a shape the model actually accepts.

    Fast path: parse with the ONNX-declared ``input_shape``. If that raises
    ``VNNLibParseError`` (shape-count mismatch), fall back to flat parsing and
    probe the model for a working shape via ``_probe_model_shape``.
    Raises ``RuntimeError`` if no working shape is found.
    """
    try:
        tensor, meta = parse_vnnlib_to_tensors(vnnlib_path, input_shape=input_shape)
        return tensor, meta
    except VNNLibParseError as e:
        logger.warning(f"Shape-matched parse failed ({e}); retrying with shape probe...")
        tensor, meta = parse_vnnlib_to_tensors(vnnlib_path, input_shape=None)
        probed = _probe_model_shape(pytorch_model, tensor.numel(), input_shape)
        if probed is None:
            raise RuntimeError(
                f"VNNLIB parsing failed: could not find a working shape for "
                f"{tensor.numel()}-element input in ONNX model (declared shape {input_shape})"
            )
        tensor = tensor.reshape(*probed)
        meta['input_shape_probed'] = probed
        logger.info(f"  ✓ Shape probe succeeded: reshaped to {probed}")
        return tensor, meta


def _probe_model_shape(pytorch_model, total_count: int, onnx_shape):
    """Find a tensor shape with numel==total_count that the model accepts.

    Returns the first shape whose dry-run forward pass succeeds, or None.
    Candidates (in order): onnx_shape if numel matches; perfect-square (1,1,s,s);
    ratio-based (k,*onnx_shape[1:]) when total_count is a multiple of onnx_numel;
    flat (1,total_count).
    """
    import math

    candidates = []
    if onnx_shape:
        onnx_numel = 1
        for d in onnx_shape:
            onnx_numel *= max(int(d), 1)
        if onnx_numel == total_count:
            candidates.append(tuple(onnx_shape))
        elif onnx_numel > 0 and total_count % onnx_numel == 0 and len(onnx_shape) > 1:
            k = total_count // onnx_numel
            candidates.append((k,) + tuple(onnx_shape[1:]))
    s = int(math.isqrt(total_count))
    if s * s == total_count:
        candidates.append((1, 1, s, s))
    candidates.append((1, total_count))

    for shape in candidates:
        try:
            x = torch.zeros(*shape)
            with torch.no_grad():
                pytorch_model(x)
            return shape
        except Exception as e:
            # Intentional: probing candidate input shapes; mismatches are expected, try the next.
            logger.debug("suppressed: %s", e)
            continue
    return None


def load_vnnlib_pair(
    category: str,
    onnx_model: str,
    vnnlib_spec: str,
    root_dir: Optional[str] = None,
    auto_download: bool = True,
    onnx_model_g: Optional[str] = None,
    onnx_cache: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    Load a VNNLIB benchmark instance (ONNX model + VNNLIB spec).
    
    Mirrors torchvision/data_model_loader.load_dataset_model_pair() interface.
    Returns PyTorch model and LabeledInputTensor from VNNLIB constraints.
    
    Args:
        category: Benchmark category
        onnx_model: ONNX model filename
        vnnlib_spec: VNNLIB spec filename
        root_dir: Root directory for VNNLIB data (default: from path_config)
        auto_download: If True, download category if not found locally
        onnx_model_g: Optional second ONNX model for dual-model instances
        onnx_cache: Read/write memo for everything that depends only on the ONNX
            file(s): the converted modules ('model', plus 'model_f'/'model_g' for
            dual-model instances) and the declared 'input_shape'.  Missing entries
            are filled in, present entries are reused as-is.  Passing the same dict
            for every instance sharing an ONNX file therefore converts and reads
            that file exactly once, and keeps object identity across instances.
        
    Returns:
        Dict containing:
        - model: PyTorch nn.Module (converted from ONNX)
        - labeled_tensor: LabeledInputTensor with input tensor and ground truth label
        - vnnlib_metadata: Dict with constraint information
        - onnx_path: Path to ONNX file
        - vnnlib_path: Path to VNNLIB file
        - category: Benchmark category
        
    Example:
        >>> result = load_vnnlib_pair("mnist_fc", "model.onnx", "spec.vnnlib")
        >>> model = result['model']
        >>> labeled_tensor = result['labeled_tensor']
        >>> tensor, label = labeled_tensor
        >>> output = model(tensor.unsqueeze(0))
    """
    if root_dir is None:
        root_dir = get_vnnlib_data_root()
    
    category_dir = Path(root_dir) / category
    onnx_rel = _normalize_rel_path(onnx_model)
    vnnlib_rel = _normalize_rel_path(vnnlib_spec)
    onnx_path = category_dir / onnx_rel
    vnnlib_path = category_dir / vnnlib_rel
    onnx_path_g = category_dir / _normalize_rel_path(onnx_model_g) if onnx_model_g else None
    
    # Auto-download only when the category directory itself is missing; a missing
    # file inside an existing category is reported by the per-file checks below.
    if not category_dir.exists():
        if auto_download:
            logger.info(f"Category '{category}' not found locally. Downloading...")
            
            download_result = download_vnnlib_category(category, root_dir)
            
            if download_result['status'] != 'success':
                raise RuntimeError(
                    f"Failed to download category '{category}': "
                    f"{download_result['message']}"
                )
            
            logger.info("Download completed. Proceeding to load...")
        else:
            raise FileNotFoundError(
                f"VNNLIB instance not found: {category}/{onnx_model}\n"
                f"Set auto_download=True to download automatically."
            )
    
    # Check if files exist after potential download
    if not onnx_path.exists():
        raise FileNotFoundError(f"ONNX model not found: {onnx_path}")
    if onnx_path_g is not None and not onnx_path_g.exists():
        raise FileNotFoundError(f"Second ONNX model not found: {onnx_path_g}")
    if not vnnlib_path.exists():
        raise FileNotFoundError(f"VNNLIB spec not found: {vnnlib_path}")
    
    logger.info(f"Loading VNNLIB instance: {category}/{onnx_model}")
    
    if onnx_cache is None:
        onnx_cache = {}
    
    # Convert ONNX to PyTorch.  Conversion (simplify + onnx2torch) dominates the
    # load time and is identical for a given ONNX file, so a caller processing
    # many instances of one model skips it for all but the first.
    if 'model' in onnx_cache:
        logger.info("[1/3] Reusing already-converted PyTorch model...")
        pytorch_model = onnx_cache['model']
        pytorch_model_g = onnx_cache.get('model_g')
        integer_inputs = onnx_cache.get('integer_inputs')
        pytorch_model.eval()
        logger.info(f"  ✓ Model reused successfully")
    else:
        logger.info("[1/3] Converting ONNX model to PyTorch...")
        try:
            # A multi-network property combines whole networks: no input is enumerated there.
            pytorch_model, integer_inputs = convert_onnx_instance(
                onnx_path, simplify=True, split_integer_inputs=onnx_path_g is None)
            pytorch_model.eval()
            logger.info(f"  ✓ Model converted successfully")
        except ONNXConversionError as e:
            raise RuntimeError(f"ONNX conversion failed: {e}")
        
        pytorch_model_g = None
        if onnx_path_g is not None:
            try:
                pytorch_model_g = convert_onnx_to_pytorch(onnx_path_g, simplify=True)
                pytorch_model_g.eval()
                logger.info(f"  ✓ Second model converted successfully")
            except ONNXConversionError as e:
                raise RuntimeError(f"Second ONNX conversion failed: {e}")
        
        onnx_cache['model'] = pytorch_model
        onnx_cache['integer_inputs'] = integer_inputs
        if pytorch_model_g is not None:
            onnx_cache['model_g'] = pytorch_model_g
    
    # Get input shape from ONNX
    logger.info("[2/3] Extracting input shape...")
    model = pytorch_model
    if pytorch_model_g is not None:
        # The combined model depends on how this property ties the networks'
        # inputs, so it is assembled per instance from the cached networks.
        model, input_shape = _multi_network_model([pytorch_model, pytorch_model_g], vnnlib_path)
        logger.info(f"  ✓ Combined input shape: {input_shape}")
    elif 'input_shape' in onnx_cache:
        input_shape = onnx_cache['input_shape']
        logger.info(f"  ✓ Input shape (reused): {input_shape}")
    else:
        try:
            input_shape = get_onnx_input_shape(onnx_path)
            logger.info(f"  ✓ Input shape: {input_shape}")
        except ONNXConversionError as e:
            logger.warning(f"Failed to extract input shape: {e}")
            input_shape = None
        # None is cached too, otherwise a file with an unreadable shape would be
        # re-read for every instance -- exactly the cost this cache removes.
        onnx_cache['input_shape'] = input_shape
    
    # Parse VNNLIB to get input tensor
    logger.info("[3/3] Parsing VNNLIB specification...")
    input_tensor, vnnlib_metadata = _parse_vnnlib_with_shape_probe(
        vnnlib_path, model, input_shape
    )
    model = lift_spec_terms(model, vnnlib_path)
    logger.info(
        f"  ✓ Parsed VNNLIB: {vnnlib_metadata['num_inputs']} inputs, "
        f"{vnnlib_metadata['num_outputs']} outputs"
    )
    
    # Extract ground truth label from VNNLIB comment (if available)
    ground_truth_label_int = extract_label_from_vnnlib(vnnlib_path)
    if ground_truth_label_int is not None:
        logger.info(f"  ✓ Ground truth label: {ground_truth_label_int}")
        ground_truth_label = torch.tensor([ground_truth_label_int], dtype=torch.int64)
    else:
        ground_truth_label = None
    
    # Create LabeledInputTensor pairing input with label (tensor)
    labeled_tensor = LabeledInputTensor(tensor=input_tensor, label=ground_truth_label)
    
    logger.info(f"Successfully loaded VNNLIB instance from '{category}'")
    
    result: Dict[str, Any] = {
        'integer_inputs': integer_inputs,
        'model': model,
        'labeled_tensor': labeled_tensor,
        'vnnlib_metadata': vnnlib_metadata,
        'onnx_path': str(onnx_path),
        'vnnlib_path': str(vnnlib_path),
        'category': category,
        'onnx_model': onnx_model,
        'vnnlib_spec': vnnlib_spec
    }
    if pytorch_model_g is not None and onnx_path_g is not None:
        result['model_f'] = pytorch_model
        result['model_g'] = pytorch_model_g
        result['onnx_path_g'] = str(onnx_path_g)
    return result


def model_inference_with_vnnlib(
    category: str,
    onnx_model: str,
    vnnlib_spec: str,
    root_dir: Optional[str] = None,
    verbose: bool = True
) -> Dict[str, Any]:
    """
    Test inference for a single VNNLIB benchmark instance.
    
    Mirrors torchvision/data_model_loader.model_inference_with_dataset() interface
    for consistent CLI usage.
    
    Args:
        category: Benchmark category name
        onnx_model: ONNX model filename
        vnnlib_spec: VNNLIB spec filename
        root_dir: Root directory for VNNLIB data (default: from path_config)
        verbose: Whether to print detailed progress information
        
    Returns:
        Dictionary with test results:
        - status: 'success', 'failed', or 'error'
        - output_shape: Tuple of output shape (if successful)
        - error: Error message (if failed/error)
        - category: Benchmark category
        - model: Model name (stem of ONNX filename)
        - spec: VNNLIB spec filename
        
    Example:
        >>> result = model_inference_with_vnnlib("acasxu_2023", "model.onnx", "spec.vnnlib")
        >>> print(result['status'])
        'success'
    """
    from pathlib import Path
    from act.util.model_inference import infer_single_model
    
    model_name = Path(onnx_model).stem
    combo_id = f"{category}+{model_name}"
    
    # Load the pair
    if verbose:
        logger.info(f"Testing: {category} + {model_name}")
    
    result = load_vnnlib_pair(
        category=category,
        onnx_model=onnx_model,
        vnnlib_spec=vnnlib_spec,
        root_dir=root_dir,
        auto_download=True
    )
    
    model = result['model']
    labeled_tensor = result['labeled_tensor']
    input_tensor = labeled_tensor.tensor  # Already has batch dimension
    
    # Run inference
    success, output, error_msg = infer_single_model(
        combo_id, 
        model, 
        input_tensor  # Already (1, C, H, W)
    )
    
    if success:
        if output is None:
            raise RuntimeError("Inference succeeded without an output tensor")
        if verbose:
            logger.info(f"  ✓ SUCCESS - Output shape: {output.shape}")
        return {
            'category': category,
            'model': model_name,
            'spec': vnnlib_spec,
            'status': 'success',
            'output_shape': tuple(output.shape)
        }
    else:
        if verbose:
            logger.warning(f"  ✗ FAILED - {error_msg}")
        return {
            'category': category,
            'model': model_name,
            'spec': vnnlib_spec,
            'status': 'failed',
            'error': error_msg
        }


@dataclass(frozen=True)
class VnncompInstance:
    """Original model and synthesized disjuncts with their aligned seeds."""

    raw_model: nn.Module
    models: tuple[nn.Module, ...]
    seeds: tuple[tuple[LabeledInputTensor, ...], ...]
    inputs: tuple[LabeledInputTensor, ...]
    merged_relus: int


def load_vnncomp_instance(
    onnx_path: str | Path,
    vnnlib_path: str | Path,
    *,
    merge_relus: bool = False,
) -> VnncompInstance:
    """Load and synthesize all properties without choosing a solver policy."""
    # Through importlib: create_specs imports this module, and synthesis loads the whole back end.
    synthesis = import_module("act.front_end.model_synthesis")
    create_specs = import_module("act.front_end.vnnlib_loader.create_specs")

    for path in (Path(onnx_path), Path(vnnlib_path)):
        if not path.is_file():
            raise FileNotFoundError(path)
    source, name, raw_model, inputs, specs = create_specs.create_specs_from_paths(
        onnx_path, vnnlib_path,
    )
    model, merged = synthesis.merge_split_relus(raw_model) if merge_relus else (raw_model, 0)
    models, seeds = synthesis.synthesize_models_and_seeds_from_specs(
        [(source, name, model, inputs, specs)],
    )
    if not models:
        raise ValueError("Instance has no synthesized verification models")
    return VnncompInstance(
        raw_model=raw_model,
        models=tuple(models.values()),
        seeds=tuple(tuple(seeds[key]) for key in models),
        inputs=tuple(inputs),
        merged_relus=merged,
    )
