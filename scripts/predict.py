import os
import time
import torch
import argparse
import glob
import csv
from pathlib import Path
import pandas as pd
import numpy as np
import scipy.sparse as sp
from src.models import MassGAT, IndependentPeakClassifier
from src.data.loader import load_single_synthetic_file, load_mzml_file
from src.data.single_loader import SinglePeakDataset, extract_peaks_from_pt
from src.training.trainer import ChroMSTrainer
from src.utils.annotate_component import annotate_component, doubly_charged
from src.utils.common import read_feather


def _charge_states(graphs):
    """{roi: 2} for the doubly charged nodes among all the components of one file."""
    x = torch.cat([g.x for g in graphs]).detach().cpu()
    roi = torch.cat([g.roi_values for g in graphs]).cpu().numpy()
    z2 = doubly_charged((x[:, 0] * 1000 + x[:, 6]).numpy(), (x[:, 1] * 1800).numpy(), torch.expm1(x[:, 2]).numpy())
    return dict.fromkeys(roi[z2].tolist(), 2)


def _file_graphs(pt_files, data_type):
    """(file name, its components) for each graph file, read one at a time."""
    for pt_file in pt_files:
        if data_type == 'real':
            data, _ = load_mzml_file(pt_file)
        else:
            data, _ = load_single_synthetic_file(pt_file)
            data = None if data is None else [data]
        if data is not None:
            yield os.path.basename(pt_file), data


def _predict_files(trainer, file_graphs, batch_size=64):
    """Yields (file name, components, predictions) file after file, so that only the files of the current batch are in memory.

    The batches are cut in the concatenation of all the files, exactly as when every component was loaded first: the LayerNorm
    of the model is computed over the whole batch, so the same cut gives the same probabilities. A batch may hold the end of one
    file and the start of the next one; a file is yielded once all its components are predicted.
    """
    waiting = []   # [name, components, predictions] in file order
    todo = []      # (entry of waiting, component) not yet predicted, in order

    def run(chunk):
        preds = trainer.predict([g for _, g in chunk], batch_size=len(chunk), keep_edges=False, verbose=False)
        for k, (entry, _) in enumerate(chunk):
            entry[2].append(preds[k])

    def done():
        while waiting and len(waiting[0][2]) == len(waiting[0][1]):
            yield tuple(waiting.pop(0))

    for name, graphs in file_graphs:
        entry = [name, graphs, []]
        waiting.append(entry)
        todo.extend((entry, g) for g in graphs)
        while len(todo) >= batch_size:
            run(todo[:batch_size])
            del todo[:batch_size]
            yield from done()
    if todo:
        run(todo)
    yield from done()


def _validated_components(edge_index, valid_mask):
    """Connected components of the sub-graph left once rejected peaks are removed.

    This function aims to break large components by removing low-confidence nodes, helping with the downstream annotation step
    """
    n_nodes = valid_mask.shape[0]
    adj = sp.coo_matrix(
        (np.ones(edge_index.shape[1]), (edge_index[0], edge_index[1])),
        shape=(n_nodes, n_nodes),
    )
    _, labels = sp.csgraph.connected_components(adj, connection='weak')

    pieces = {}
    for gidx in np.flatnonzero(valid_mask):
        pieces.setdefault(labels[gidx], set()).add(int(gidx))
    return [piece for piece in pieces.values() if len(piece) > 1]


def _load_state_dict(path):
    """Support both raw state_dict and checkpoint dictionaries."""
    checkpoint = torch.load(path, map_location='cpu')
    if isinstance(checkpoint, dict):
        if 'state_dict' in checkpoint:
            return checkpoint['state_dict']
        if 'model_state_dict' in checkpoint:
            return checkpoint['model_state_dict']
    return checkpoint


def _ionization_modes(pt_files, ionization_mode=None):
    """Ionization mode of each graph file: the one given, else the one stored by build_graphs.py."""
    modes = {}
    for pt_file in pt_files:
        name = os.path.basename(pt_file)
        stored = torch.load(pt_file, map_location='cpu').get('ionization_mode')
        if ionization_mode is not None and stored is not None and stored != ionization_mode:
            print(f'WARNING: {name} was built in {stored} mode, annotated in {ionization_mode} mode as requested')
        modes[name] = ionization_mode or stored
        if modes[name] is None:
            raise ValueError(f'No ionization mode stored in {name} (graph built by an older version): pass --ionization_mode')
    return modes


def _count_csv_data_rows(csv_path):
    """Fast newline-based data row count (excluding header)."""
    line_count = 0
    with open(csv_path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            line_count += chunk.count(b'\n')
    if line_count <= 0:
        return 0
    return max(0, line_count - 1)

def _load_roi_mzmin_mzmax_mapping(ionshed_output_dir, file_name):
    """Load mzmin/mzmax from ionshed feather file, matched by pt filename."""
    if ionshed_output_dir is None or not os.path.isdir(ionshed_output_dir):
        return {}
    
    # Remove .pt extension
    base_name = os.path.splitext(file_name)[0]
    
    # Strip "graph_" prefix if present (common in graph files)
    if base_name.startswith('graph_'):
        base_name = base_name[len('graph_'):]
    
    # If base_name ends with "_signal", replace it with "_peak"
    # Otherwise, just append "_peak"
    if base_name.endswith('_signal'):
        peak_base = base_name[:-len('_signal')] + '_peak'
    else:
        peak_base = base_name + '_peak'
    
    feather_path = os.path.join(ionshed_output_dir, f"{peak_base}.feather")
    
    if not os.path.isfile(feather_path):
        return {}
    
    try:
        df = read_feather(feather_path)
        
        # Create mapping: roi -> (mzmin, mzmax)
        roi_mapping = {}
        if 'roi' in df.columns and 'mzmin' in df.columns and 'mzmax' in df.columns:
            roi_mapping = dict(zip(df['roi'].to_numpy().astype(np.int64).tolist(),
                                   zip(df['mzmin'].to_numpy(dtype=np.float64).tolist(),
                                       df['mzmax'].to_numpy(dtype=np.float64).tolist())))
        return roi_mapping
    except Exception as e:
        print(f"[DEBUG] Failed to load ROI mapping from {feather_path}: {e}")
        return {}

def main(args):
    folder_path = args.folder
    weights_path = args.weights
    output_csv = args.output
    data_type = args.data_type
    model_type = args.model_type
    encoder_type = args.encoder_type
    hidden_dim = args.hidden_dim
    embedding_dim = args.embedding_dim
    block_type = args.block_type
    baseline_source = args.baseline_source
    baseline_use_singleton_head = args.baseline_use_singleton_head
    output_dir = args.output_dir
    skip_metadata = args.skip_metadata
    skip_top_annotations = args.skip_top_annotations
    zero_metadata_all_nodes = args.zero_metadata_all_nodes
    ionshed_output_dir = args.ionshed_output_dir
    
    # timestamp for output file name (microseconds + pid to avoid collisions)
    timestamp = pd.to_datetime('now').strftime('%Y%m%d_%H%M%S_%f')
    run_suffix = f"{timestamp}_{os.getpid()}"
    if output_dir is None:
        output_dir = os.getenv('CHROMS_RESULTS_DIR', 'results')
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = Path(output_csv)
    if str(output_path.parent) == '.':
        output_path = output_dir / output_path.name
    target_tsv = output_path.with_name(f"{output_path.stem}_{run_suffix}.tsv")
    output_csv = str(target_tsv)
    
    # check the GPU availability and print its characteristics
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f'Using GPU: {torch.cuda.get_device_name(0)} with {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB memory')
    else:
        device = torch.device('cpu')
        print('Using CPU')

    if model_type == 'baseline':
        print('Running baseline model prediction...')
        model = IndependentPeakClassifier(num_features=72, hidden_dim=hidden_dim, encoder_type=encoder_type)
        model.load_state_dict(_load_state_dict(weights_path))
        print(f'Loaded IndependentPeakClassifier weights from {weights_path}')

        model.eval()
        model = model.to(device)
        rows = []
        if os.path.isdir(folder_path):
            folder_contents = os.listdir(folder_path)
            npy_files = [f for f in folder_contents if f.endswith('.npy') and os.path.isfile(os.path.join(folder_path, f))]
            pt_files = [f for f in folder_contents if f.endswith('.pt') and os.path.isfile(os.path.join(folder_path, f))]
            if len(npy_files) > 0:
                dataset = SinglePeakDataset(folder_path)
                loader = torch.utils.data.DataLoader(dataset, batch_size=64, shuffle=False)
                with torch.no_grad():
                    for x, y in loader:
                        x = x.to(device)
                        logits = model(x)
                        probs = torch.sigmoid(logits)
                        preds = (probs > 0.5).float()
                        for i in range(x.size(0)):
                            rows.append({
                                'peak_index': i,
                                'probability': float(probs[i]),
                                'prediction': int(preds[i]),
                                'true_label': int(y[i])
                            })
            elif len(pt_files) > 0:
                for pt_file in pt_files:
                    pt_path = os.path.join(folder_path, pt_file)
                    peaks = extract_peaks_from_pt(pt_path)
                    from src.config import BATCH_SIZE_INFERENCE
                    batch_size = BATCH_SIZE_INFERENCE
                    all_x = [x for x, roi_id in peaks]
                    all_roi = [roi_id for x, roi_id in peaks]
                    num_peaks = len(all_x)
                    with torch.no_grad():
                        for start in range(0, num_peaks, batch_size):
                            end = min(start + batch_size, num_peaks)
                            x_batch = torch.stack(all_x[start:end]).to(device)
                            roi_batch = all_roi[start:end]
                            logits = model(x_batch)
                            probs = torch.sigmoid(logits)
                            preds = (probs > 0.5).float()
                            for i in range(x_batch.size(0)):
                                rows.append({
                                    'file_name': pt_file,
                                    'peak_index': start + i,
                                    'roi_id': roi_batch[i],
                                    'probability': float(probs[i]),
                                    'prediction': int(preds[i])
                                })
            else:
                print('Error: folder must contain .npy or .pt files for baseline prediction.')
                return
        elif folder_path.endswith('.pt') and os.path.isfile(folder_path):
            peaks = extract_peaks_from_pt(folder_path)
            from src.config import BATCH_SIZE_INFERENCE
            batch_size = BATCH_SIZE_INFERENCE
            all_x = [x for x, roi_id in peaks]
            all_roi = [roi_id for x, roi_id in peaks]
            num_peaks = len(all_x)
            file_name = os.path.basename(folder_path)
            with torch.no_grad():
                for start in range(0, num_peaks, batch_size):
                    end = min(start + batch_size, num_peaks)
                    x_batch = torch.stack(all_x[start:end]).to(device)
                    roi_batch = all_roi[start:end]
                    logits = model(x_batch)
                    probs = torch.sigmoid(logits)
                    preds = (probs > 0.5).float()
                    for i in range(x_batch.size(0)):
                        rows.append({
                            'file_name': file_name,
                            'peak_index': start + i,
                            'roi_id': roi_batch[i],
                            'probability': float(probs[i]),
                            'prediction': int(preds[i])
                        })
        else:
            print('Error: folder argument must be a folder with .npy/.pt files or a single .pt file for baseline prediction.')
            return
        df = pd.DataFrame(rows)
        df.to_csv(output_csv, index=False, sep='\t', lineterminator='\n', quoting=csv.QUOTE_NONNUMERIC)
        print(f'Baseline predictions saved to {output_csv}')
        return

    # List all .pt files in the folder
    pt_files = sorted(glob.glob(os.path.join(folder_path, '*.pt')))
    if not pt_files:
        print(f'No .pt files found in {folder_path}')
        return
    print(f'Found {len(pt_files)} .pt files for prediction.')
    annotate = (not skip_top_annotations) and data_type == 'real'
    file_modes = _ionization_modes(pt_files, args.ionization_mode) if annotate else {}

    # Instantiate model
    model_kwargs = dict(
        num_features=72,
        hidden_dim=hidden_dim,
        embedding_dim=embedding_dim,
        encoder_type=encoder_type,
        block_type=block_type,
        zero_metadata_all_nodes=zero_metadata_all_nodes,
    )
    
    model = MassGAT(**model_kwargs)


    # Load weights
    model.load_state_dict(_load_state_dict(weights_path))
    print(f'Loaded {model_type} model with weights {weights_path}')

    model.eval()

    # Create trainer
    trainer = ChroMSTrainer(model, device=str(device), model_type=model_type)
    # The files are read, predicted and written one after the other: only the files of the current batch of 64 components are
    # in memory. The batches are cut as if all the components were loaded at once (same probabilities, see _predict_files).
    start_time = time.time()
    predicted_files = _predict_files(trainer, _file_graphs(pt_files, data_type), batch_size=64)

    # Stream CSV writes
    assembly_start = time.time()
    output_per_file = args.output_per_file
    
    # XCMS compatible headers
    meta_fields = ['mz', 'mzmin', 'mzmax', 'rt', 'rtmin', 'rtmax', 'into', 'maxo', 'sample', 
                   'file_name', 'component_id', 'roi_id', 'node_prob', 'graph_prob'] + [f'top_annotation_{k+1}' for k in range(5)]

    n_meta_rows = 0
    t_annotations = 0.0
    t_metadata = 0.0

    # Setup output file handling
    if output_per_file:
        # One file per input file
        file_writers = {}
        metadata_output_csv = None
        meta_writer = None
    else:
        # Combined output file
        metadata_output_csv = str(target_tsv.with_name(f"{target_tsv.stem}_peaks.tsv"))
        metadata_cm = open(metadata_output_csv, 'w', newline='')
        meta_writer = csv.DictWriter(metadata_cm, fieldnames=meta_fields, delimiter='\t', lineterminator='\n', quoting=csv.QUOTE_NONNUMERIC)
        meta_writer.writeheader()
        file_writers = None

    # optional (off by default, nothing else changes): the probability of EVERY ion, rejected ones included
    all_probs_cm, all_probs_writer = None, None
    if args.all_node_probs:
        all_probs_path = target_tsv.with_name(f"{target_tsv.stem}_all_probs.tsv")
        all_probs_cm = open(all_probs_path, 'w', newline='')
        all_probs_writer = csv.writer(all_probs_cm, delimiter='\t', lineterminator='\n', quoting=csv.QUOTE_NONNUMERIC)
        all_probs_writer.writerow(['file_name', 'roi_id', 'node_prob'])

    try:
        n_files = 0
        for fname, graphs, predictions in predicted_files:
            if not graphs:   # file without component: no 'sample' number, as before
                continue
            n_files += 1
            sample_idx = n_files
            roi_mzmin_mzmax_map = (_load_roi_mzmin_mzmax_mapping(ionshed_output_dir, fname)
                                   if data_type == 'real' and ionshed_output_dir else {})
            charge_states = None
            for i, data_obj in enumerate(graphs):
                pred = predictions[i]

                node_probs = pred.get('node_probs', None)
                graph_probs = pred.get('graph_probs', None)
                
                graph_prob = None
                if graph_probs is not None and len(graph_probs) > 0:
                    graph_prob = float(graph_probs[0])

                roi_ids = data_obj.roi_values.tolist()
                component_id = roi_ids[0] if len(roi_ids) > 0 else -1
                num_peaks = data_obj.num_nodes
                node_features = data_obj.x

                if node_probs is not None:
                    if isinstance(node_probs, torch.Tensor):
                        node_probs_arr = node_probs.detach().cpu().reshape(-1).numpy()
                    else:
                        node_probs_arr = np.asarray(node_probs).reshape(-1)
                    if node_probs_arr.size == 1 and len(roi_ids) > 1:
                        node_probs_arr = np.repeat(node_probs_arr, len(roi_ids))
                else:
                    node_probs_arr = np.zeros(len(roi_ids))

                # align graph_prob to node_prob for singletons/isolated peaks
                if num_peaks == 1 and node_probs_arr.size > 0:
                    graph_prob = float(node_probs_arr[0])

                if all_probs_writer is not None:
                    for roi, p_v in zip(roi_ids, node_probs_arr):
                        all_probs_writer.writerow([fname, int(roi), float(p_v)])

                if graph_prob is not None and graph_prob < args.min_graph_prob:
                    continue

                annotations_by_roi = {}
                # The size limit applies to the validated parts of the component
                if (not skip_top_annotations) and data_type == 'real' and num_peaks > 1 and node_probs is not None:
                    ann_start = time.perf_counter()
                    try:
                        node_features_real = node_features.clone()
                        node_features_real[:, 0] = node_features[:, 0] * 1000 + node_features[:, 6]
                        node_features_real[:, 1] = node_features[:, 1] * 1800
                        node_features_real[:, 2] = torch.expm1(node_features[:, 2])
                        node_features_real[:, 3] = node_features[:, 3] * 60
                        node_features_real[:, 4] = node_features[:, 4] * 60

                        edge_index_np = data_obj.edge_index.cpu().numpy()
                        valid_mask = node_probs_arr >= args.min_node_prob
                        keep_edge = valid_mask[edge_index_np[0]] & valid_mask[edge_index_np[1]]
                        keep_edge_t = torch.from_numpy(keep_edge)

                        edge_index_roi = data_obj.roi_values[data_obj.edge_index[:, keep_edge_t]]
                        edge_attr_valid = data_obj.edge_attr[keep_edge_t]
                        node_probs_map = {
                            (fname, int(roi_ids[idx])): float(node_probs_arr[idx])
                            for idx in range(len(roi_ids))
                        }
                        if charge_states is None:
                            charge_states = _charge_states(graphs)

                        for piece in _validated_components(edge_index_np[:, keep_edge], valid_mask):
                            if len(piece) > args.max_annotation_size:
                                continue
                            ranked = annotate_component(
                                component_gidx_set=piece,
                                node_features=node_features_real,
                                edge_index=edge_index_roi,
                                edge_attr=edge_attr_valid,
                                node_probs=node_probs_map,
                                file_name=fname,
                                roi_values=data_obj.roi_values,
                                prob_threshold=args.min_node_prob,
                                temperature=3.0,
                                ionization_mode=file_modes[fname],
                                ion_hypotheses='default',
                                score_mode='explained',
                                charge_states=charge_states,
                                plausibility=True,
                                dimer_after_loss=False,
                            )
                            for k, hypothesis in enumerate(ranked[:5]):
                                for roi_key, annotation in hypothesis['node_annotations'].items():
                                    annotations_by_roi.setdefault(int(roi_key), [''] * 5)[k] = annotation
                    except Exception as e:
                        print(f"Annotation error in component {component_id}: {e}")
                    t_annotations += time.perf_counter() - ann_start

                if output_per_file or meta_writer is not None:
                    meta_start = time.perf_counter()
                    if data_type == 'real':
                        mz_vals = (node_features[:, 0] * 1000 + node_features[:, 6]).detach().cpu().numpy()
                        rt_vals = (node_features[:, 1] * 1800).detach().cpu().numpy()
                        into_vals = torch.expm1(node_features[:, 2]).detach().cpu().numpy()
                        maxo_vals = torch.expm1(node_features[:, 5]).detach().cpu().numpy() if node_features.shape[1] > 5 else torch.expm1(node_features[:, 2]).detach().cpu().numpy()
                        rtmin_vals = (node_features[:, 3] * 60).detach().cpu().numpy()
                        rtmax_vals = (node_features[:, 4] * 60).detach().cpu().numpy()
                    else:
                        mz_vals = node_features[:, 0].detach().cpu().numpy()
                        rt_vals = node_features[:, 1].detach().cpu().numpy()
                        into_vals = node_features[:, 2].detach().cpu().numpy()
                        maxo_vals = np.full(len(roi_ids), np.nan)
                        rtmin_vals = np.full(len(roi_ids), np.nan)
                        rtmax_vals = np.full(len(roi_ids), np.nan)

                    for idx, (roi, mz_v, rt_v, into_v, maxo_v, rtmin_v, rtmax_v, p_v) in enumerate(zip(
                        roi_ids, mz_vals, rt_vals, into_vals, maxo_vals, rtmin_vals, rtmax_vals, node_probs_arr
                    )):
                        # node-level filtering 
                        if p_v < args.min_node_prob:
                            continue

                        # Filtering threshold validation
                        keep_node = (p_v >= args.min_node_prob) or (graph_prob is not None and graph_prob >= args.min_graph_prob)
                        if not keep_node:
                            continue

                        # Requirement 1: Extract string annotations specifically for the current node under each hypothesis k
                        top_ann_cols = {
                            f'top_annotation_{k+1}': annotation
                            for k, annotation in enumerate(annotations_by_roi.get(int(roi), [''] * 5))
                        }

                        mzmin_v = mz_v
                        mzmax_v = mz_v
                        if int(roi) in roi_mzmin_mzmax_map:
                            mzmin_v, mzmax_v = roi_mzmin_mzmax_map[int(roi)]

                        row_data = {
                            'mz': float(mz_v),
                            'mzmin': mzmin_v,
                            'mzmax': mzmax_v,
                            'rt': float(rt_v),
                            'rtmin': float(rtmin_v) if not np.isnan(rtmin_v) else float(rt_v),
                            'rtmax': float(rtmax_v) if not np.isnan(rtmax_v) else float(rt_v),
                            'into': float(into_v),
                            'maxo': float(maxo_v) if not np.isnan(maxo_v) else float(into_v),
                            'sample': sample_idx,
                            'file_name': fname,
                            'component_id': component_id,
                            'roi_id': int(roi),
                            'node_prob': float(p_v),
                            'graph_prob': float(graph_prob) if graph_prob is not None else np.nan,
                            **top_ann_cols,
                        }
                        
                        if output_per_file:
                            # Initialize writer for this file if not already done
                            if fname not in file_writers:
                                output_fname = os.path.join(str(output_dir), fname.replace('.pt', '.tsv'))
                                fm = open(output_fname, 'w', newline='')
                                fw = csv.DictWriter(fm, fieldnames=meta_fields, delimiter='\t', lineterminator='\n', quoting=csv.QUOTE_NONNUMERIC)
                                fw.writeheader()
                                file_writers[fname] = (fm, fw)
                            file_writers[fname][1].writerow(row_data)
                        else:
                            meta_writer.writerow(row_data)
                        
                        n_meta_rows += 1
                    t_metadata += time.perf_counter() - meta_start

            print(f"[predict] {fname}: {len(graphs)} components written (file {n_files} of {len(pt_files)}) | "
                  f"elapsed {time.time() - start_time:.1f}s", flush=True)
            del graphs, predictions   # free this file before the next one is read

    finally:
        if all_probs_cm is not None:
            all_probs_cm.close()
            print(f'Probability of every ion saved to {all_probs_path}')
        if output_per_file:
            # Close all per-file writers
            for fname, (fm, fw) in file_writers.items():
                fm.flush()
                os.fsync(fm.fileno())
                fm.close()
        else:
            # Close combined file
            metadata_cm.flush()
            os.fsync(metadata_cm.fileno())
            metadata_cm.close()

    total_assembly = time.time() - assembly_start
    if output_per_file:
        print(f'Peak data saved to {len(file_writers)} files in {output_dir} with {n_meta_rows} total rows. Processed in {t_metadata:.2f}s.')
    else:
        print(f'Peak data saved to {metadata_output_csv} with {n_meta_rows} rows. Processed in {t_metadata:.2f}s.')
    print(f'Annotation total time: {t_annotations:.2f}s.')
    print(f'CSV assembly completed in {total_assembly:.2f} seconds.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Predict with trained MassGAT or Baseline model')
    parser.add_argument('--folder', type=str, help='Folder containing .pt files or .npy files')
    parser.add_argument('--data_type', type=str, default='real', choices=['synthetic', 'real'], help='Type of data')
    parser.add_argument('--weights', type=str, required=True, help='Path to model weights (.pth or .pt)')
    parser.add_argument('--output', type=str, default='predictions.tsv', help='Output CSV file')
    parser.add_argument('--output_dir', type=str, default=None, help='Output directory')
    parser.add_argument('--model_type', type=str, default='iterative', choices=['baseline', 'iterative', 'baseline_gnn'], help='Model type')
    parser.add_argument('--baseline_source', type=str, default='independent', choices=['independent', 'iterative_cnn'])
    parser.add_argument('--baseline_use_singleton_head', action='store_true', default=True)
    parser.add_argument('--baseline_use_regular_head', dest='baseline_use_singleton_head', action='store_false')
    parser.add_argument('--encoder_type', type=str, default='transformer', choices=['transformer', 'cnn'], help='Encoder type')
    parser.add_argument('--hidden_dim', type=int, default=32, help='Hidden dimension')
    parser.add_argument('--embedding_dim', type=int, default=64, help='Embedding dimension')
    parser.add_argument('--zero_metadata_all_nodes', action='store_true', default=False)
    parser.add_argument('--block_type', type=str, default='gate', choices=['gate', 'gat', 'gcn'])
    parser.add_argument('--skip_metadata', action='store_true', default=False)
    parser.add_argument('--skip_top_annotations', action='store_true', default=True)
    parser.add_argument('--with_top_annotations', dest='skip_top_annotations', action='store_false')
    parser.add_argument('--output_per_file', action='store_true', default=False, help='Save one peak file per input file (named as input file) instead of combined output')
    parser.add_argument('--ionization_mode', type=str, default=None, choices=['positive', 'negative'],
                        help='Ionization mode used to build the graphs (edge names and charge of the annotations); '
                             'default: the mode stored in each graph file by build_graphs.py')
    
    # Options for filtering and optimization
    parser.add_argument('--min_node_prob', type=float, default=0.5, help='Keep peaks with node_prob >= threshold')
    parser.add_argument('--all_node_probs', action='store_true', default=False,
                        help='also write <output>_all_probs.tsv with the probability of every ion (file_name, roi_id, node_prob), '
                             'rejected ions included; the other outputs are unchanged')
    parser.add_argument('--min_graph_prob', type=float, default=0.0, help='Keep peaks in components with graph_prob >= threshold')
    parser.add_argument('--max_annotation_size', type=int, default=200, help='Skip annotation for validated components larger than this to prevent bottleneck')
    parser.add_argument('--ionshed_output_dir', type=str, default=None, help='Path to ionshed output directory containing _peak.feather files')
    
    args = parser.parse_args()
    main(args)
