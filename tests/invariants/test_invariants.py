"""Level 1 reference-free runtime invariance tests.

These checks require no external model implementation and catch the vast
majority of manifest wiring, KV-cache, paging, and CUDA-graph bugs:
  1. Greedy coherence sanity (no NaN, repetition loop, or garbled tokens).
  2. Chunk-size invariance (chunk=16 vs chunk=64 vs chunk=512).
  3. Prefill vs decode KV consistency (full prefill vs prefix + teacher-forced decode).
  4. Eager vs CUDA Graph invariance (`kern run --eager` vs default).
  5. Multi-sequence batching invariance (`bs=1` vs `bs=N` on identical prompt).
"""

import pytest


@pytest.mark.skip(reason="Template placeholder: wire to artifacts/manifests/<sm>/serve.json during bringup")
def test_greedy_coherence_sanity():
    pass


@pytest.mark.skip(reason="Template placeholder: wire to artifacts/manifests/<sm>/serve.json during bringup")
def test_chunk_size_invariance():
    pass


@pytest.mark.skip(reason="Template placeholder: wire to artifacts/manifests/<sm>/serve.json during bringup")
def test_prefill_vs_decode_kv_consistency():
    pass


@pytest.mark.skip(reason="Template placeholder: wire to artifacts/manifests/<sm>/serve.json during bringup")
def test_eager_vs_cuda_graph_invariance():
    pass


@pytest.mark.skip(reason="Template placeholder: wire to artifacts/manifests/<sm>/serve.json during bringup")
def test_multi_sequence_batching_invariance():
    pass
