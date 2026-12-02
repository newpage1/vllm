# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    DirectionalTransferStats,
    OffloadingWorkerMetadata,
    TransferStats,
)

pytestmark = pytest.mark.cpu_test


def test_aggregate_sums_counts():
    meta1 = OffloadingWorkerMetadata(completed_jobs={42: 1, 7: 1})
    meta2 = OffloadingWorkerMetadata(completed_jobs={42: 1, 7: 1})
    result = meta1.aggregate(meta2)
    assert isinstance(result, OffloadingWorkerMetadata)
    assert result.completed_jobs == {42: 2, 7: 2}


def test_aggregate_disjoint_jobs():
    meta1 = OffloadingWorkerMetadata(completed_jobs={42: 1, 7: 1})
    meta2 = OffloadingWorkerMetadata(completed_jobs={43: 1, 8: 1})
    result = meta1.aggregate(meta2)
    assert isinstance(result, OffloadingWorkerMetadata)
    assert result.completed_jobs == {42: 1, 7: 1, 43: 1, 8: 1}


def test_aggregate_multiple_workers():
    meta1 = OffloadingWorkerMetadata(completed_jobs={42: 1, 43: 1, 7: 1})
    meta2 = OffloadingWorkerMetadata(completed_jobs={42: 1, 7: 1, 8: 1})
    meta3 = OffloadingWorkerMetadata(completed_jobs={42: 1, 43: 1, 8: 1})
    result = meta1.aggregate(meta2).aggregate(meta3)
    assert isinstance(result, OffloadingWorkerMetadata)
    assert result.completed_jobs == {42: 3, 43: 2, 7: 2, 8: 2}


def test_aggregate_keeps_a_failure_reported_by_any_worker():
    ok = OffloadingWorkerMetadata(completed_jobs={1: 1})
    failed = OffloadingWorkerMetadata(completed_jobs={1: 1}, failed_jobs={1})
    ok_then_failed = ok.aggregate(failed)
    assert isinstance(ok_then_failed, OffloadingWorkerMetadata)
    assert ok_then_failed.failed_jobs == {1}
    failed_then_ok = failed.aggregate(ok)
    assert isinstance(failed_then_ok, OffloadingWorkerMetadata)
    assert failed_then_ok.failed_jobs == {1}


def test_pending_store_failure_does_not_count_as_completion():
    pending = OffloadingWorkerMetadata(pending_store_failures={7})
    completed = OffloadingWorkerMetadata(completed_jobs={7: 1}, failed_jobs={7})
    for combined in (pending.aggregate(completed), completed.aggregate(pending)):
        assert isinstance(combined, OffloadingWorkerMetadata)
        assert combined.pending_store_failures == {7}
        assert combined.completed_jobs == {7: 1}
        assert combined.failed_jobs == {7}
    duplicate = pending.aggregate(pending)
    assert isinstance(duplicate, OffloadingWorkerMetadata)
    assert duplicate.completed_jobs == {}


def test_pending_store_failure_preserves_positional_metadata_arguments():
    metadata = OffloadingWorkerMetadata({7: 1}, {7}, TransferStats(), {0})
    assert metadata.completed_jobs == {7: 1}
    assert metadata.failed_jobs == {7}
    assert metadata.ready_ranks == {0}
    assert metadata.pending_store_failures == set()


def test_aggregate_transfer_stats():
    meta1 = OffloadingWorkerMetadata(
        transfer_stats=TransferStats(
            load=DirectionalTransferStats(bytes=10, time=0.5, sizes=[10])
        )
    )
    meta2 = OffloadingWorkerMetadata(
        transfer_stats=TransferStats(
            load=DirectionalTransferStats(bytes=20, time=1.0, sizes=[20, 30])
        )
    )

    result = meta1.aggregate(meta2)

    assert isinstance(result, OffloadingWorkerMetadata)
    assert result.transfer_stats.load.bytes == 30
    assert result.transfer_stats.load.time == 1.5
    assert result.transfer_stats.load.sizes == [10, 20, 30]
