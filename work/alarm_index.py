"""Canonical alarm-ID -> matrix-index mapping, shared by THP_LEARN.py and SUMMARY_LAYERS.py.
Rule (Huawei gcastle-hub datasets): matrix index i is alarm_id i, for i = 0..K-1 with K = DAG.shape[0].
Graphs are always re-indexed BY ID VALUE (pandas reindex on integer labels), never by position.
mapping_record() returns the evidence: observed IDs, the canonical sequence and its sha256."""
import hashlib, json, numpy as np
def canonical(K): return list(range(int(K)))
def mapping_record(alarm_ids, dag_shape, learner_labels=None):
    K = int(dag_shape[0]); assert dag_shape[0] == dag_shape[1], 'DAG not square'
    obs = sorted(int(x) for x in set(alarm_ids))
    assert set(obs) <= set(canonical(K)), f'alarm IDs outside 0..{K-1}: {sorted(set(obs) - set(canonical(K)))}'
    rec = dict(rule='matrix index i == alarm_id i (reindex by ID value)', K=K, observed_ids=obs,
               ids_contiguous=obs == canonical(K), canonical_sha256=hashlib.sha256(json.dumps(canonical(K)).encode()).hexdigest())
    if learner_labels is not None:
        lab = [int(float(x)) for x in learner_labels]
        assert len(set(lab)) == len(lab) and set(lab) <= set(canonical(K)), 'learner labels are not distinct alarm IDs'
        rec['learner_label_order'] = lab                                          # order as returned by TTPM, before re-indexing
    return rec
