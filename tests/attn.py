import json
from typing import Callable
import pytest
import torch
import torch.nn.functional as F
import flashinfer as fi
from flashinfer.testing import set_seed, bench_gpu_time
import numpy as np
from torch.distributions import Normal


SEQ_LENS = [2**x for x in range(15)]
BATCH_SIZES = [2**x for x in range(10)]
DECODE_ITERS = [x for x in range(512, 1024, 10)]
MAX_PAGES = 30000
PAGE_SIZE = 16
TORCH_SEED = 3067

RESULTS = []


def benchmark_case(
    fn: Callable,
    bench_name: str,
    benchmark_log,
    extra_args: dict | None = None,
):
    times = bench_gpu_time(fn)

    mean, median, std = np.mean(times), np.std(times), np.median(times)

    benchmark_log.write(
        json.dumps(
            {
                "name": bench_name,
                "mean": mean,
                "std": std,
                "median": median,
                "page_size": PAGE_SIZE,
                "max_pages": MAX_PAGES,
                "seed": TORCH_SEED,
                **(extra_args or {}),
            }
        )
        + "\n"
    )


@pytest.mark.parametrize("seq_len", SEQ_LENS)
@pytest.mark.parametrize("batch_size", BATCH_SIZES)
@pytest.mark.parametrize("num_heads, num_kv_heads, head_size", [(32, 8, 128)])
def test_decode_fixed_seqlen_across_batch(
    seq_len: int,
    batch_size: int,
    num_heads: int,
    num_kv_heads: int,
    head_size: int,
    benchmark_log,
):
    if (seq_len + PAGE_SIZE - 1) // PAGE_SIZE * batch_size >= MAX_PAGES:
        pytest.skip("max pages not enough")

    device = torch.cuda.current_device()
    torch.manual_seed(TORCH_SEED)
    set_seed(TORCH_SEED)

    seq_lens = torch.full((batch_size,), seq_len, dtype=torch.int32, device=device)

    page_lens = (seq_lens + PAGE_SIZE - 1) // PAGE_SIZE
    total_pages = int(torch.sum(page_lens).item())
    page_indptr = torch.cumsum(F.pad(page_lens, (1, 0), value=0), 0).to(torch.int32)
    page_indices = torch.randperm(MAX_PAGES, dtype=torch.int32, device=device)[
        :total_pages
    ]

    last_page_len = seq_lens % PAGE_SIZE
    last_page_len[last_page_len == 0] = PAGE_SIZE

    q = torch.randn(
        (batch_size, num_heads, head_size),
        dtype=torch.bfloat16,
        device=device,
    )
    kv_cache = torch.randn(
        (MAX_PAGES, 2, PAGE_SIZE, num_kv_heads, head_size),
        dtype=torch.bfloat16,
        device=device,
    )

    workspace_buffer = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device=device)
    decode_wrapper = fi.BatchDecodeWithPagedKVCacheWrapper(workspace_buffer, "NHD")

    decode_wrapper.plan(
        page_indptr,
        page_indices,
        last_page_len,
        num_heads,
        num_kv_heads,
        head_size,
        PAGE_SIZE,
        q_data_type=torch.bfloat16,
        kv_data_type=torch.bfloat16,
        o_data_type=torch.bfloat16,
    )

    o = decode_wrapper.run(q, kv_cache)
    assert o.shape == (batch_size, num_heads, head_size)

    benchmark_case(
        lambda: decode_wrapper.run(q, kv_cache),
        bench_name="test_decode_fixed_seqlen_across_batch",
        benchmark_log=benchmark_log,
        extra_args={
            "batch_size": batch_size,
            "seq_len": seq_len,
            "num_heads": num_heads,
            "num_kv_heads": num_kv_heads,
            "head_size": head_size,
        },
    )


@pytest.mark.parametrize("seq_len", SEQ_LENS)
@pytest.mark.parametrize("batch_size", BATCH_SIZES)
@pytest.mark.parametrize("num_heads, num_kv_heads, head_size", [(32, 8, 128)])
@pytest.mark.parametrize("std_scale", [0.2, 0.5, 0.8])
def test_decode_var_seqlen_across_batch(
    seq_len: int,
    batch_size: int,
    num_heads: int,
    num_kv_heads: int,
    head_size: int,
    std_scale: int,
    benchmark_log,
):

    device = torch.cuda.current_device()
    torch.manual_seed(TORCH_SEED)
    set_seed(TORCH_SEED)

    normal_dist = Normal(torch.Tensor([seq_len]), torch.Tensor([seq_len * std_scale]))

    seq_lens = (
        normal_dist.sample((batch_size,))
        .to(dtype=torch.int32, device=device)
        .squeeze(-1)
    )
    seq_lens = torch.clamp_min(seq_lens, 1)

    total_tokens = int(torch.sum(seq_lens).item())

    page_lens = (seq_lens + PAGE_SIZE - 1) // PAGE_SIZE
    total_pages = int(torch.sum(page_lens).item())

    if total_pages >= MAX_PAGES:
        pytest.skip("max pages not enough")

    page_indptr = torch.cumsum(F.pad(page_lens, (1, 0), value=0), 0).to(torch.int32)
    page_indices = torch.randperm(MAX_PAGES, dtype=torch.int32, device=device)[
        :total_pages
    ]

    last_page_len = seq_lens % PAGE_SIZE
    last_page_len[last_page_len == 0] = PAGE_SIZE

    q = torch.randn(
        (batch_size, num_heads, head_size),
        dtype=torch.bfloat16,
        device=device,
    )
    kv_cache = torch.randn(
        (MAX_PAGES, 2, PAGE_SIZE, num_kv_heads, head_size),
        dtype=torch.bfloat16,
        device=device,
    )

    workspace_buffer = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device=device)
    decode_wrapper = fi.BatchDecodeWithPagedKVCacheWrapper(workspace_buffer, "NHD")

    decode_wrapper.plan(
        page_indptr,
        page_indices,
        last_page_len,
        num_heads,
        num_kv_heads,
        head_size,
        PAGE_SIZE,
        q_data_type=torch.bfloat16,
        kv_data_type=torch.bfloat16,
        o_data_type=torch.bfloat16,
    )

    o = decode_wrapper.run(q, kv_cache)
    assert o.shape == (batch_size, num_heads, head_size)

    benchmark_case(
        lambda: decode_wrapper.run(q, kv_cache),
        bench_name="test_decode_var_seqlen_across_batch",
        benchmark_log=benchmark_log,
        extra_args={
            "batch_size": batch_size,
            "seq_len": seq_len,
            "std_scale": std_scale,
            "num_heads": num_heads,
            "num_kv_heads": num_kv_heads,
            "head_size": head_size,
            "total_tokens": total_tokens,
            "seq_lens_mean": torch.mean(seq_lens, dtype=torch.float).item(),
            "seq_lens_std": torch.std(seq_lens.to(torch.float)).item(),
            "seq_lens_max": torch.max(seq_lens).item(),
            "seq_lens_min": torch.min(seq_lens).item(),
        },
    )


@pytest.mark.parametrize("seq_len", [512])
@pytest.mark.parametrize("batch_size", BATCH_SIZES[::2])
@pytest.mark.parametrize("decode_iter", DECODE_ITERS)
@pytest.mark.parametrize("num_heads, num_kv_heads, head_size", [(32, 8, 128)])
def test_decode_iter_fixed_seqlen_across_batch(
    seq_len: int,
    batch_size: int,
    num_heads: int,
    num_kv_heads: int,
    head_size: int,
    decode_iter: int,
    benchmark_log,
):
    if (seq_len + PAGE_SIZE - 1) // PAGE_SIZE * batch_size >= MAX_PAGES:
        pytest.skip("max pages not enough")

    device = torch.cuda.current_device()
    torch.manual_seed(TORCH_SEED)
    set_seed(TORCH_SEED)

    seq_len += decode_iter

    seq_lens = torch.full((batch_size,), seq_len, dtype=torch.int32, device=device)

    page_lens = (seq_lens + PAGE_SIZE - 1) // PAGE_SIZE
    page_indptr = torch.cumsum(F.pad(page_lens, (1, 0), value=0), 0).to(torch.int32)
    page_indices = torch.randperm(MAX_PAGES, dtype=torch.int32, device=device)[
        : page_indptr[-1]
    ]

    last_page_len = page_lens % PAGE_SIZE
    last_page_len[last_page_len == 0] = PAGE_SIZE

    q = torch.randn(
        (batch_size, num_heads, head_size),
        dtype=torch.bfloat16,
        device=device,
    )
    kv_cache = torch.randn(
        (MAX_PAGES, 2, PAGE_SIZE, num_kv_heads, head_size),
        dtype=torch.bfloat16,
        device=device,
    )

    workspace_buffer = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device=device)
    decode_wrapper = fi.BatchDecodeWithPagedKVCacheWrapper(workspace_buffer, "NHD")

    decode_wrapper.plan(
        page_indptr,
        page_indices,
        last_page_len,
        num_heads,
        num_kv_heads,
        head_size,
        PAGE_SIZE,
        q_data_type=torch.bfloat16,
        kv_data_type=torch.bfloat16,
        o_data_type=torch.bfloat16,
    )

    o = decode_wrapper.run(q, kv_cache)
    assert o.shape == (batch_size, num_heads, head_size)

    benchmark_case(
        lambda: decode_wrapper.run(q, kv_cache),
        bench_name="test_decode_iter_fixed_seqlen_across_batch",
        benchmark_log=benchmark_log,
        extra_args={
            "batch_size": batch_size,
            "seq_len": seq_len,
            "decode_iter": decode_iter,
            "num_heads": num_heads,
            "num_kv_heads": num_kv_heads,
            "head_size": head_size,
        },
    )


@pytest.mark.parametrize("seq_len", [512])
@pytest.mark.parametrize("batch_size", BATCH_SIZES[::2])
@pytest.mark.parametrize("decode_iter", DECODE_ITERS)
@pytest.mark.parametrize("num_heads, num_kv_heads, head_size", [(32, 8, 128)])
@pytest.mark.parametrize("std_scale", [0.5])
def test_decode_iter_var_seqlen_across_batch(
    seq_len: int,
    batch_size: int,
    num_heads: int,
    num_kv_heads: int,
    head_size: int,
    std_scale: int,
    decode_iter: int,
    benchmark_log,
):
    device = torch.cuda.current_device()
    torch.manual_seed(TORCH_SEED)
    set_seed(TORCH_SEED)

    normal_dist = Normal(torch.Tensor([seq_len]), torch.Tensor([seq_len * std_scale]))

    seq_lens = (
        normal_dist.sample((batch_size,))
        .to(dtype=torch.int32, device=device)
        .squeeze(-1)
    )
    seq_lens = torch.clamp_min(seq_lens, 1)
    seq_lens += decode_iter

    total_tokens = int(torch.sum(seq_lens).item())

    page_lens = (seq_lens + PAGE_SIZE - 1) // PAGE_SIZE
    total_pages = int(torch.sum(page_lens).item())

    if total_pages >= MAX_PAGES:
        pytest.skip("max pages not enough")

    page_indptr = torch.cumsum(F.pad(page_lens, (1, 0), value=0), 0).to(torch.int32)
    page_indices = torch.randperm(MAX_PAGES, dtype=torch.int32, device=device)[
        :total_pages
    ]

    last_page_len = seq_lens % PAGE_SIZE
    last_page_len[last_page_len == 0] = PAGE_SIZE

    q = torch.randn(
        (batch_size, num_heads, head_size),
        dtype=torch.bfloat16,
        device=device,
    )
    kv_cache = torch.randn(
        (MAX_PAGES, 2, PAGE_SIZE, num_kv_heads, head_size),
        dtype=torch.bfloat16,
        device=device,
    )

    workspace_buffer = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device=device)
    decode_wrapper = fi.BatchDecodeWithPagedKVCacheWrapper(workspace_buffer, "NHD")

    decode_wrapper.plan(
        page_indptr,
        page_indices,
        last_page_len,
        num_heads,
        num_kv_heads,
        head_size,
        PAGE_SIZE,
        q_data_type=torch.bfloat16,
        kv_data_type=torch.bfloat16,
        o_data_type=torch.bfloat16,
    )

    o = decode_wrapper.run(q, kv_cache)
    assert o.shape == (batch_size, num_heads, head_size)

    benchmark_case(
        lambda: decode_wrapper.run(q, kv_cache),
        bench_name="test_decode_iter_var_seqlen_across_batch",
        benchmark_log=benchmark_log,
        extra_args={
            "batch_size": batch_size,
            "seq_len": seq_len,
            "decode_iter": decode_iter,
            "std_scale": std_scale,
            "num_heads": num_heads,
            "num_kv_heads": num_kv_heads,
            "head_size": head_size,
            "total_tokens": total_tokens,
            "seq_lens_mean": torch.mean(seq_lens, dtype=torch.float).item(),
            "seq_lens_std": torch.std(seq_lens.to(torch.float)).item(),
            "seq_lens_max": torch.max(seq_lens).item(),
            "seq_lens_min": torch.min(seq_lens).item(),
        },
    )


@pytest.mark.parametrize("seq_len", SEQ_LENS)
@pytest.mark.parametrize("batch_size", BATCH_SIZES)
@pytest.mark.parametrize("num_heads, num_kv_heads, head_size", [(32, 8, 128)])
def test_prefill_fixed_seqlen_across_batch(
    seq_len: int,
    batch_size: int,
    num_heads: int,
    num_kv_heads: int,
    head_size: int,
    benchmark_log,
):
    if (seq_len + PAGE_SIZE - 1) // PAGE_SIZE * batch_size >= MAX_PAGES:
        pytest.skip("max pages not enough")

    device = torch.cuda.current_device()
    torch.manual_seed(TORCH_SEED)
    set_seed(TORCH_SEED)

    seq_lens = torch.full((batch_size,), seq_len, dtype=torch.int32, device=device)
    seq_indptr = torch.cumsum(F.pad(seq_lens, (1, 0), value=0), 0).to(torch.int32)

    page_lens = (seq_lens + PAGE_SIZE - 1) // PAGE_SIZE
    total_pages = int(torch.sum(page_lens).item())

    page_indptr = torch.cumsum(F.pad(page_lens, (1, 0), value=0), 0).to(torch.int32)
    page_indices = torch.randperm(MAX_PAGES, dtype=torch.int32, device=device)[
        :total_pages
    ]

    last_page_len = seq_lens % PAGE_SIZE
    last_page_len[last_page_len == 0] = PAGE_SIZE

    q = torch.randn(
        (batch_size * seq_len, num_heads, head_size),
        dtype=torch.bfloat16,
        device=device,
    )
    kv_cache = torch.randn(
        (MAX_PAGES, 2, PAGE_SIZE, num_kv_heads, head_size),
        dtype=torch.bfloat16,
        device=device,
    )

    workspace_buffer = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device=device)
    prefill_wrapper = fi.BatchPrefillWithPagedKVCacheWrapper(workspace_buffer, "NHD")

    prefill_wrapper.plan(
        seq_indptr,
        page_indptr,
        page_indices,
        last_page_len,
        num_heads,
        num_kv_heads,
        head_size,
        PAGE_SIZE,
        q_data_type=torch.bfloat16,
        kv_data_type=torch.bfloat16,
        o_data_type=torch.bfloat16,
        causal=True,
    )

    o = prefill_wrapper.run(q, kv_cache)
    assert o.shape == (batch_size * seq_len, num_heads, head_size)

    benchmark_case(
        lambda: prefill_wrapper.run(q, kv_cache),
        bench_name="test_prefill_fixed_seqlen_across_batch",
        benchmark_log=benchmark_log,
        extra_args={
            "batch_size": batch_size,
            "seq_len": seq_len,
            "num_heads": num_heads,
            "num_kv_heads": num_kv_heads,
            "head_size": head_size,
        },
    )


@pytest.mark.parametrize("seq_len", SEQ_LENS)
@pytest.mark.parametrize("batch_size", BATCH_SIZES)
@pytest.mark.parametrize("num_heads, num_kv_heads, head_size", [(32, 8, 128)])
@pytest.mark.parametrize("std_scale", [0.2, 0.5, 0.8])
def test_prefill_var_seqlen_across_batch(
    seq_len: int,
    batch_size: int,
    num_heads: int,
    num_kv_heads: int,
    head_size: int,
    std_scale: int,
    benchmark_log,
):
    device = torch.cuda.current_device()
    torch.manual_seed(TORCH_SEED)
    set_seed(TORCH_SEED)

    normal_dist = Normal(torch.Tensor([seq_len]), torch.Tensor([seq_len * std_scale]))

    seq_lens = (
        normal_dist.sample((batch_size,))
        .to(dtype=torch.int32, device=device)
        .squeeze(-1)
    )
    seq_lens = torch.clamp_min(seq_lens, 1)
    seq_indptr = torch.cumsum(F.pad(seq_lens, (1, 0), value=0), 0).to(torch.int32)

    total_tokens = int(torch.sum(seq_lens).item())

    page_lens = (seq_lens + PAGE_SIZE - 1) // PAGE_SIZE
    total_pages = int(torch.sum(page_lens).item())
    if total_pages >= MAX_PAGES:
        pytest.skip("max pages not enough")
    page_indptr = torch.cumsum(F.pad(page_lens, (1, 0), value=0), 0).to(torch.int32)
    page_indices = torch.randperm(MAX_PAGES, dtype=torch.int32, device=device)[
        :total_pages
    ]

    last_page_len = seq_lens % PAGE_SIZE
    last_page_len[last_page_len == 0] = PAGE_SIZE

    q = torch.randn(
        (total_tokens, num_heads, head_size),
        dtype=torch.bfloat16,
        device=device,
    )
    kv_cache = torch.randn(
        (MAX_PAGES, 2, PAGE_SIZE, num_kv_heads, head_size),
        dtype=torch.bfloat16,
        device=device,
    )

    workspace_buffer = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device=device)
    prefill_wrapper = fi.BatchPrefillWithPagedKVCacheWrapper(workspace_buffer, "NHD")

    prefill_wrapper.plan(
        seq_indptr,
        page_indptr,
        page_indices,
        last_page_len,
        num_heads,
        num_kv_heads,
        head_size,
        PAGE_SIZE,
        q_data_type=torch.bfloat16,
        kv_data_type=torch.bfloat16,
        o_data_type=torch.bfloat16,
        causal=True,
    )

    o = prefill_wrapper.run(q, kv_cache)
    assert o.shape == (total_tokens, num_heads, head_size)

    benchmark_case(
        lambda: prefill_wrapper.run(q, kv_cache),
        bench_name="test_prefill_var_seqlen_across_batch",
        benchmark_log=benchmark_log,
        extra_args={
            "batch_size": batch_size,
            "seq_len": seq_len,
            "std_scale": std_scale,
            "num_heads": num_heads,
            "num_kv_heads": num_kv_heads,
            "head_size": head_size,
            "total_tokens": total_tokens,
            "seq_lens_mean": torch.mean(seq_lens, dtype=torch.float).item(),
            "seq_lens_std": torch.std(seq_lens.to(torch.float)).item(),
            "seq_lens_max": torch.max(seq_lens).item(),
            "seq_lens_min": torch.min(seq_lens).item(),
        },
    )
