import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from ple_model import PLEModel, DiskPLETables

torch.manual_seed(42)
MODEL_NAME = "HuggingFaceTB/SmolLM2-135M"


def assert_identical(a: torch.Tensor, b: torch.Tensor, tol: float = 1e-4, name: str = ""):
    diff = (a - b).abs().max().item()
    if diff > tol:
        raise AssertionError(f"[{name}] tensors differ by {diff:.6e} (tol={tol})")
    print(f"  ✓ {name}: max diff = {diff:.3e}")


def test_identity_at_init():
    print("\n[TEST 1] PLE = identity at init (up_proj initialized to zero)")

    base = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float32)
    base.eval()
    ple = PLEModel.from_pretrained(MODEL_NAME, ple_dim=64, device="cpu")
    ple.eval()

    input_ids = torch.randint(0, 49152, (4, 128))
    with torch.no_grad():
        base_logits = base(input_ids).logits
        ple_logits = ple(input_ids)["logits"]

    assert_identical(base_logits, ple_logits, tol=1e-4, name="full batch of 4")
    for b in range(4):
        assert_identical(base_logits[b], ple_logits[b], tol=1e-4, name=f"batch element {b}")


def test_real_tokens():
    print("\n[TEST 2] Real text tokens (WikiText-style)")

    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    base = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float32)
    base.eval()
    ple = PLEModel.from_pretrained(MODEL_NAME, ple_dim=64, device="cpu")
    ple.eval()

    texts = [
        "The quick brown fox jumps over the lazy dog",
        "In the heart of the city lies a secret garden",
    ]
    encoded = [tok.encode(t, add_special_tokens=False)[:16] for t in texts]
    max_len = max(len(e) for e in encoded)
    encoded = [e + [tok.eos_token_id] * (max_len - len(e)) for e in encoded]
    input_ids = torch.tensor(encoded, dtype=torch.long)

    with torch.no_grad():
        base_logits = base(input_ids).logits
        ple_logits = ple(input_ids)["logits"]

    assert_identical(base_logits, ple_logits, tol=1e-4, name="real text batch")


def test_save_load_roundtrip():
    print("\n[TEST 3] PLE save/load roundtrip")

    import tempfile, shutil
    ple1 = PLEModel.from_pretrained(MODEL_NAME, ple_dim=64, device="cpu")

    with torch.no_grad():
        for t in ple1.ple_tables.tables:
            t.weight.data.normal_(0, 0.1)
        for g in ple1.ple_gates:
            g.up_proj.weight.data.normal_(0, 0.01)

    tmpdir = tempfile.mkdtemp()
    try:
        ple1.save_ple(tmpdir)

        ple2 = PLEModel.from_pretrained(MODEL_NAME, ple_dim=64, device="cpu")
        ple2.load_ple(tmpdir)

        for i, (t1, t2) in enumerate(zip(ple1.ple_tables.tables, ple2.ple_tables.tables)):
            diff = (t1.weight - t2.weight).abs().max().item()
            assert diff < 5e-4, f"Table {i} differs by {diff}"
        for i, (g1, g2) in enumerate(zip(ple1.ple_gates, ple2.ple_gates)):
            for pname in ["down_proj.weight", "up_proj.weight"]:
                p1 = dict(g1.named_parameters())[pname]
                p2 = dict(g2.named_parameters())[pname]
                diff = (p1 - p2).abs().max().item()
                assert diff < 1e-7, f"Gate {i} {pname} differs by {diff}"

        input_ids = torch.randint(0, 49152, (2, 64))
        with torch.no_grad():
            o1 = ple1(input_ids)["logits"]
            o2 = ple2(input_ids)["logits"]
        assert_identical(o1, o2, tol=1e-2, name="forward output after save/load (fp16 tables)")
    finally:
        shutil.rmtree(tmpdir)


def test_disk_backed_lookup():
    print("\n[TEST 4] Disk-backed PLE lookup matches in-memory")

    import tempfile, shutil
    ple = PLEModel.from_pretrained(MODEL_NAME, ple_dim=64, device="cpu")
    with torch.no_grad():
        for t in ple.ple_tables.tables:
            t.weight.data.normal_(0, 0.1)

    tmpdir = tempfile.mkdtemp()
    try:
        ple.save_ple(tmpdir)
        disk = DiskPLETables(tmpdir + "/tables")

        for _ in range(20):
            layer_idx = torch.randint(0, 30, (1,)).item()
            token_id = torch.randint(0, 49152, (1,)).item()

            in_mem = ple.ple_tables.tables[layer_idx].weight[token_id].half().float()
            from_disk = disk.lookup(token_id, layer_idx)

            diff = (in_mem - from_disk).abs().max().item()
            assert diff < 1e-5, f"Layer {layer_idx} token {token_id}: diff {diff}"

        print(f"  ✓ 20 random lookups match between in-memory and disk (fp16 precision)")
        disk.close()
    finally:
        shutil.rmtree(tmpdir)


def test_trained_model_matches_between_devices():
    if not torch.backends.mps.is_available():
        print("\n[TEST 5] MPS unavailable, skipping")
        return

    print("\n[TEST 5] PLE produces same output on CPU and MPS")
    ple_cpu = PLEModel.from_pretrained(MODEL_NAME, ple_dim=64, device="cpu")
    ple_mps = PLEModel.from_pretrained(MODEL_NAME, ple_dim=64, device="mps")
    ple_cpu.eval(); ple_mps.eval()

    input_ids = torch.randint(0, 49152, (2, 64))
    with torch.no_grad():
        out_cpu = ple_cpu(input_ids)["logits"]
        out_mps = ple_mps(input_ids.to("mps"))["logits"].cpu()

    assert_identical(out_cpu, out_mps, tol=1e-2, name="CPU vs MPS")


if __name__ == "__main__":
    print("=" * 60)
    print("PLE CORRECTNESS TEST SUITE")
    print("=" * 60)
    test_identity_at_init()
    test_real_tokens()
    test_save_load_roundtrip()
    test_disk_backed_lookup()
    test_trained_model_matches_between_devices()
    print("\n" + "=" * 60)
    print("ALL TESTS PASSED ✅")
    print("=" * 60)
