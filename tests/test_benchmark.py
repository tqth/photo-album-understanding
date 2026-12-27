import torch

from photo_album.benchmark import attention_row, count_flops, measure


def test_flops_of_known_layers():
    linear = torch.nn.Linear(100, 50)
    with torch.no_grad():
        assert count_flops(lambda: linear(torch.randn(4, 100))) == 2 * 4 * 100 * 50
        attention = torch.nn.MultiheadAttention(64, 4, batch_first=True).eval()
        x = torch.randn(1, 10, 64)
        # in-projection 3*10*64*64, scores and values 2*10*10*64, out-projection 10*64*64
        expected = 2 * (3 * 10 * 64 * 64 + 2 * 10 * 10 * 64 + 10 * 64 * 64)
        assert count_flops(lambda: attention(x, x, x, need_weights=False)) == expected


def test_measure_reports_time_and_size():
    model = torch.nn.Linear(100, 50)
    x = torch.randn(20, 100)
    row = measure("linear", lambda n: model(x[:n]), 5050, 20, {"warmup": 1, "repeats": 3})
    assert row["ms_single"] > 0 and row["gflops"] == 1e-5
    head = attention_row(1024, 23, 20, {"warmup": 1, "repeats": 3})
    assert head["mparams"] == (1025 + 1025 * 128 + 129 * 23) / 1e6
