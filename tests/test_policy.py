"""Phase 4-1: 정책 뼈대 (모양, 교체 가능성, 직접 구현 attention, 팩토리, obs/batch 형식, train/eval 스모크)."""
import copy
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from torch import nn

from data.dataset import DEFAULT_EPISODES, EpisodeDataset, episode_file, load_stats
from policy.base import Policy, obs_to_batch
from policy.common import FrozenBatchNorm2d, MultiHeadAttention, make_activation, make_norm, sine_pos_2d
from policy.registry import build_policy, register, unregister

REPO = Path(__file__).resolve().parents[1]
H, W = 240, 320


def tiny_cfg(**policy_overrides) -> dict:
    cfg = yaml.safe_load((REPO / "configs" / "act.yaml").read_text())
    cfg["policy"].update(hidden_dim=32, nheads=4, dim_feedforward=64, enc_layers=2, dec_layers=1, latent_dim=4,
                         chunk_size=10, pretrained_backbone=False)
    cfg["policy"].update(policy_overrides)
    return cfg


def fake_batch(B=2, K=10, seed=0) -> dict:
    g = torch.Generator().manual_seed(seed)
    is_pad = torch.zeros(B, K, dtype=torch.bool)
    is_pad[0, K // 2:] = True
    return {"qpos": torch.randn(B, 8, generator=g), "images": torch.randint(0, 256, (B, 2, 3, H, W), dtype=torch.uint8, generator=g),
            "action": torch.randn(B, K, 8, generator=g), "is_pad": is_pad}


@pytest.fixture(scope="module")
def tiny_policy():
    torch.manual_seed(0)
    return build_policy(tiny_cfg())


# ---------------------------------------------------------------------- 모양 / API
def test_module_shapes(tiny_policy):
    p, B, K, D = tiny_policy.eval(), 2, 10, 32
    b = fake_batch(B, K)
    qpos_n, images = p._prep(b)
    tok, pos = p.backbone(images)
    assert tok.shape == (B, 2 * 8 * 10, D) and pos.shape == (1, 160, D)
    x = torch.randn(B, 162, D)
    pos_all = torch.randn(1, 162, D)
    assert p.encoder(x, pos_all).shape == (B, 162, D)
    assert p.decoder(p.query_embed.weight, x, pos_all).shape == (B, K, D)
    assert p.head(torch.randn(B, K, D)).shape == (B, K, 8)
    mu, logvar = p.cvae_encoder(qpos_n, torch.randn(B, K, 8), b["is_pad"])
    assert mu.shape == logvar.shape == (B, 4)


def test_forward_and_predict_chunk(tiny_policy):
    p = tiny_policy.train()
    b = fake_batch()
    out = p(b)
    assert {"loss", "l1", "kl"} <= set(out) and out["loss"].ndim == 0 and torch.isfinite(out["loss"])
    out["loss"].backward()
    assert all(q.grad is not None for n, q in p.named_parameters() if q.requires_grad), "grad가 없는 파라미터"
    p.zero_grad()
    p.eval()
    c = p.predict_chunk({"qpos": b["qpos"], "images": b["images"]})
    assert c.shape == (2, 10, 8) and c.dtype == torch.float32
    p.reset()   # ANN은 no-op
    assert isinstance(p, Policy) and p.chunk_size == 10


def test_padding_does_not_affect_loss(tiny_policy):
    """is_pad 위치의 action 값은 loss에 영향이 없다 (eval 모드: z = mu, dropout 없음)."""
    p = tiny_policy.eval()
    b = fake_batch()
    b2 = copy.deepcopy(b)
    b2["action"][b["is_pad"]] += 100.0
    with torch.no_grad():
        assert torch.allclose(p(b)["l1"], p(b2)["l1"])


def test_predict_chunk_unnormalizes():
    """head가 0(정규화 공간의 평균)을 내면 predict_chunk는 dataset_stats.json의 action mean을 돌려준다."""

    class Zero(nn.Module):
        def forward(self, x):
            return torch.zeros(*x.shape[:2], 8)

    register("head", "_zero_test", override=True)(lambda pcfg, **kw: Zero())
    try:
        p = build_policy(tiny_cfg(head="_zero_test")).eval()
        c = p.predict_chunk({k: v for k, v in fake_batch().items() if k in ("qpos", "images")})
        mean = torch.tensor(load_stats(REPO / "data" / "dataset_stats.json")["action"]["mean"])
        assert torch.allclose(c, mean.expand_as(c), atol=1e-6)
    finally:
        unregister("head", "_zero_test")


# ---------------------------------------------------------------------- 교체 가능성 (팀원 작업의 축소판)
class DummyEncoder(nn.Module):
    """상태를 가진 더미 encoder: 호출 횟수를 세고 reset()으로 지운다 (SNN 뉴런 상태 흉내)."""

    def __init__(self, d):
        super().__init__()
        self.lin = nn.Linear(d, d)
        self.act = make_activation("relu")
        self.calls = 0

    def forward(self, x, pos=None, key_padding_mask=None):
        self.calls += 1
        return self.act(self.lin(x if pos is None else x + pos))


class DummyDecoder(nn.Module):
    def __init__(self, d, scale):
        super().__init__()
        self.lin = nn.Linear(d, d)
        self.scale = scale

    def forward(self, query_pos, memory, memory_pos=None):
        return self.scale * self.lin(memory.mean(1, keepdim=True) + query_pos[None])   # (B, K, D)


def test_swap_modules_by_config_string():
    register("encoder", "_dummy_enc", override=True)(lambda pcfg, **kw: DummyEncoder(pcfg["hidden_dim"]))
    register("decoder", "_dummy_dec", override=True)(lambda pcfg, scale=1.0, **kw: DummyDecoder(pcfg["hidden_dim"], scale))
    try:
        cfg = tiny_cfg(encoder="_dummy_enc", decoder={"name": "_dummy_dec", "scale": 2.0})
        p = build_policy(cfg)
        assert isinstance(p.encoder, DummyEncoder) and isinstance(p.decoder, DummyDecoder) and p.decoder.scale == 2.0
        p.train()
        out = p(fake_batch())
        out["loss"].backward()
        assert p.encoder.lin.weight.grad is not None and p.decoder.lin.weight.grad is not None
        p.eval()
        c = p.predict_chunk({k: v for k, v in fake_batch(B=3).items() if k in ("qpos", "images")})
        assert c.shape == (3, 10, 8) and torch.isfinite(c).all()
        assert p.encoder.calls == 2
        # 나머지 모듈은 그대로 (resnet18 backbone, linear head)
        assert type(p.backbone).__name__ == "ResNetBackbone" and isinstance(p.head, nn.Linear)
    finally:
        unregister("encoder", "_dummy_enc")
        unregister("decoder", "_dummy_dec")


def test_unknown_module_name_lists_registered():
    with pytest.raises(KeyError, match="transformer"):
        build_policy(tiny_cfg(encoder="no_such_encoder"))


def test_duplicate_registration_rejected():
    with pytest.raises(KeyError, match="이미 등록"):
        register("encoder", "transformer")(lambda pcfg: None)


# ---------------------------------------------------------------------- 코드 작성 원칙
BANNED = (nn.MultiheadAttention, nn.TransformerEncoderLayer, nn.TransformerDecoderLayer, nn.Transformer,
          nn.TransformerEncoder, nn.TransformerDecoder)


def test_no_torch_attention_modules():
    p = build_policy(tiny_cfg())
    assert not [n for n, m in p.named_modules() if isinstance(m, BANNED)]
    assert sum(isinstance(m, MultiHeadAttention) for m in p.modules()) == 2 + 2 + 2   # enc 2층, dec 1층(self+cross), cvae 2층


def test_all_activations_and_norms_go_through_factories():
    """활성화/정규화 지정을 바꾸면 모델 전체에서 기본 ReLU/LayerNorm/FrozenBN이 사라져야 한다."""
    p = build_policy(tiny_cfg(activation="gelu", norm="identity", backbone_norm="batchnorm2d"))
    kinds = {type(m) for m in p.modules()}
    assert nn.ReLU not in kinds and nn.LayerNorm not in kinds and FrozenBatchNorm2d not in kinds
    assert nn.GELU in kinds and nn.BatchNorm2d in kinds
    # 활성화 모듈은 사용 위치마다 따로 (상태를 가진 뉴런이 공유되지 않게)
    acts = [m for m in p.modules() if isinstance(m, nn.GELU)]
    assert len(acts) == len({id(m) for m in acts}) == 1 + 2 * 8 + 2 + 1 + 2   # resnet stem + 블록 8개 x 2 + enc/dec/cvae FFN


def test_factories():
    assert isinstance(make_activation("relu"), nn.ReLU)
    assert isinstance(make_activation({"name": "gelu", "approximate": "tanh"}), nn.GELU)
    assert make_activation("relu") is not make_activation("relu")
    assert isinstance(make_norm("layernorm", 8), nn.LayerNorm)
    assert isinstance(make_norm({"name": "layernorm", "eps": 1e-3}, 8), nn.LayerNorm)
    with pytest.raises(KeyError):
        make_activation("lif_not_registered")


# ---------------------------------------------------------------------- 직접 구현이 표준 구현과 같은지
def test_attention_matches_torch_reference():
    torch.manual_seed(0)
    d, h, B, Lq, Lk = 32, 4, 3, 5, 7
    mine = MultiHeadAttention(d, h).eval()
    ref = nn.MultiheadAttention(d, h, batch_first=True).eval()    # 비교용 (정책에는 쓰지 않음)
    with torch.no_grad():
        ref.in_proj_weight.copy_(torch.cat([mine.q_proj.weight, mine.k_proj.weight, mine.v_proj.weight]))
        ref.in_proj_bias.copy_(torch.cat([mine.q_proj.bias, mine.k_proj.bias, mine.v_proj.bias]))
        ref.out_proj.weight.copy_(mine.out_proj.weight)
        ref.out_proj.bias.copy_(mine.out_proj.bias)
    q, k, v = torch.randn(B, Lq, d), torch.randn(B, Lk, d), torch.randn(B, Lk, d)
    mask = torch.zeros(B, Lk, dtype=torch.bool)
    mask[1, 4:] = True
    with torch.no_grad():
        assert torch.allclose(mine(q, k, v, mask), ref(q, k, v, key_padding_mask=mask, need_weights=False)[0], atol=1e-5)


def test_resnet_trunk_matches_torchvision():
    import torchvision

    from policy.act.backbone import ResNet18Trunk

    torch.manual_seed(0)
    tv = torchvision.models.resnet18().eval()
    for m in tv.modules():   # BN 통계를 기본값이 아니게
        if isinstance(m, nn.BatchNorm2d):
            m.running_mean.uniform_(-0.1, 0.1)
            m.running_var.uniform_(0.5, 1.5)
            m.weight.data.uniform_(0.5, 1.5)
    mine = ResNet18Trunk().eval()
    mine.load_state_dict({k: v for k, v in tv.state_dict().items() if not k.startswith("fc.")}, strict=False)
    x = torch.randn(1, 3, H, W)
    with torch.no_grad():
        ref = nn.Sequential(*list(tv.children())[:-2])(x)
        out = mine(x)
    assert out.shape == (1, 512, 8, 10)
    assert torch.allclose(out, ref, atol=1e-4)


def test_sine_pos_2d_distinguishes_cameras():
    pos = sine_pos_2d(8, 20, 32)
    assert pos.shape == (8, 20, 32)
    flat = pos.reshape(-1, 32)
    assert torch.cdist(flat, flat).add(torch.eye(160) * 1e9).min() > 1e-3   # 모든 위치가 서로 다름


# ---------------------------------------------------------------------- obs / batch 형식
def test_obs_to_batch_format():
    rng = np.random.default_rng(0)
    obs = {"state": rng.standard_normal(8).astype(np.float32),
           "images": {c: rng.integers(0, 256, (H, W, 3), dtype=np.uint8) for c in ("wrist", "third")}}
    b = obs_to_batch(obs)
    assert b["qpos"].shape == (1, 8) and b["qpos"].dtype == torch.float32
    assert b["images"].shape == (1, 2, 3, H, W) and b["images"].dtype == torch.uint8
    assert torch.equal(b["images"][0, 0], torch.from_numpy(obs["images"]["wrist"]).permute(2, 0, 1))
    assert torch.equal(b["images"][0, 1], torch.from_numpy(obs["images"]["third"]).permute(2, 0, 1))
    assert obs_to_batch([obs, obs, obs])["images"].shape == (3, 2, 3, H, W)


@pytest.mark.skipif(not episode_file(REPO / DEFAULT_EPISODES, 0).exists(), reason="data/episodes 없음")
def test_env_obs_matches_dataset_sample():
    """env.reset(seed 0)의 obs_to_batch와 수집 데이터 episode 0의 t = 0 샘플이 같은 형식/값이다."""
    from sim.env import PickPlaceEnv

    env = PickPlaceEnv(render=True)
    b = obs_to_batch(env.reset(0))
    env.close()
    s = EpisodeDataset([0], 10, REPO / DEFAULT_EPISODES)[0]
    assert set(b) <= set(s)
    for k in b:
        assert b[k][0].shape == s[k].shape and b[k].dtype == s[k].dtype
    assert torch.equal(b["qpos"][0], s["qpos"])
    assert (b["images"][0].int() - s["images"].int()).abs().max() <= 1   # GPU 렌더링 비결정성 (Phase 3: +-1)


# ---------------------------------------------------------------------- train / eval 스모크
def _write_fake_episode(dir_: Path, ep: int, T: int, stats: dict):
    import h5py

    rng = np.random.default_rng(ep)
    with h5py.File(episode_file(dir_, ep), "w") as f:
        f.create_dataset("observations/qpos", data=(np.array(stats["qpos"]["mean"]) + 0.1 * rng.standard_normal((T, 8))).astype(np.float32))
        f.create_dataset("action", data=(np.array(stats["action"]["mean"]) + 0.1 * rng.standard_normal((T, 8))).astype(np.float32))
        for c in ("wrist", "third"):
            f.create_dataset(f"observations/images/{c}", data=rng.integers(0, 256, (T, H, W, 3), dtype=np.uint8))


def test_train_smoke_and_checkpoint(tmp_path):
    from policy.checkpoint import interface_version, load_policy

    stats = load_stats(REPO / "data" / "dataset_stats.json")
    for ep, T in ((0, 12), (1, 7), (2, 9)):
        _write_fake_episode(tmp_path, ep, T, stats)
    (tmp_path / "splits.json").write_text(json.dumps({"train": [0, 1], "val": [2]}))
    cfg = tiny_cfg()
    cfg["data"].update(episodes_dir=str(tmp_path), splits=str(tmp_path / "splits.json"), num_episodes=2,
                       stats=str(REPO / "data" / "dataset_stats.json"))
    cfg["train"].update(batch_size=2, ckpt_every=3, val_every=2, log_every=1, val_batches=2, num_workers=0)
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg))
    out = tmp_path / "run"
    subprocess.run([sys.executable, "train.py", "--config", str(tmp_path / "cfg.yaml"), "--steps", "4", "--out", str(out),
                    "--device", "cpu"], cwd=REPO, check=True, capture_output=True, text=True)
    recs = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
    assert [r["step"] for r in recs if r["split"] == "train"] == [1, 2, 3, 4]
    assert {"loss", "l1", "kl", "l1_infer"} <= set([r for r in recs if r["split"] == "val"][0])
    assert {p.name for p in out.glob("*.pt")} == {"best.pt", "last.pt", "step_000003.pt"}
    pol, ck = load_policy(out / "last.pt")
    assert ck["interface_version"] == interface_version() and ck["step"] == 4 and "optimizer" in ck
    assert ck["config"]["policy"]["hidden_dim"] == 32 and not pol.training


@pytest.mark.parametrize("te", [False, True])
def test_eval_episode_smoke(te):
    import eval as ev
    from sim.config import load_task_config
    from sim.env import PickPlaceEnv

    torch.manual_seed(0)
    p = build_policy(tiny_cfg()).eval()
    env = PickPlaceEnv(load_task_config(overrides={"control": {"max_steps": 13}}), render=True)
    ecfg = {**ev.load_eval_config(), "exec_horizon": 4, "temporal_ensembling": te}
    dump, frames = ev.ObsDump(2), []
    r = ev.run_episode(env, p, 100000, ecfg, frames, dump)
    env.close()
    assert r["steps"] == 13 and r["num_forward"] == (13 if te else 4) and not r["success"]
    assert len(frames) == 14 and frames[0].shape == (H, 2 * W, 3)
    assert len(dump.qpos) == 2 and dump.step == [0, 1 if te else 4]
    assert 0 <= r["final_xy_dist"] < 1
    assert r["failure_type"] == "grasp" and not r["lifted"]          # 13 step 동안 큐브를 들지 못함
    sm = ev.summarize([r], ecfg)
    assert sm["failure_counts"] == {"grasp": 1, "drop": 0, "place": 0, "timeout": 0}
    assert r["region"] in ("hard", "easy") and sm[f"region_{r['region']}"]["episodes"] == 1


def test_grasp_yaw_region():
    """영역 정의: 파지 yaw(전문가와 같은 grasp_yaw)가 기준 -60°에서 35° 이상 = hard. dev seed 200009 (큐브 yaw -15.5°)는 hard."""
    import eval as ev
    from sim.env import PickPlaceEnv

    env = PickPlaceEnv(render=False)
    ecfg = ev.load_eval_config()
    offs = {s: ev.grasp_yaw_offset_deg(env, s) for s in range(100000, 100100)}
    assert all(0 <= o <= 45 + 1e-6 for o in offs.values())
    assert sum(ev.region_of(o, ecfg) == "hard" for o in offs.values()) == 28     # 공식 100개 중 28개 (v1.0 보고서 4.2절)
    assert ev.region_of(ev.grasp_yaw_offset_deg(env, 200009), ecfg) == "hard"


def test_eval_seeds_are_disjoint_from_collection():
    import eval as ev

    ecfg = ev.load_eval_config()
    seeds = ev.eval_seeds(ecfg)                       # 공식: 기본 100개
    dev = ev.eval_seeds(ecfg, seed_set="dev")         # 체크포인트 선택용 100개 (v1.1, 앞 20개는 v1.0과 같다)
    assert seeds == list(range(100000, 100100)) and dev == list(range(200000, 200100))
    assert ev.eval_seeds(ecfg, 50) == seeds[:50]      # 이전 공식 50개는 새 100개의 앞부분
    splits = json.loads((REPO / "data" / "splits.json").read_text())
    collect = set(splits["train"] + splits["val"])
    assert min(seeds + dev) >= 100000 and not set(seeds) & collect and not set(dev) & collect and not set(seeds) & set(dev)


def test_broken_snn_package_does_not_block_ann(tmp_path, monkeypatch):
    """policy.spiking_act 자리의 패키지가 의존성 누락으로 import에 실패해도 ANN은 만들어지고, 오류는 KeyError에 나온다."""
    import policy.registry as reg

    (tmp_path / "_broken_snn_pkg.py").write_text("import spikingjelly_not_installed_xyz\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(reg, "_BUILTIN_PACKAGES", ("policy.act", "_broken_snn_pkg"))
    monkeypatch.setattr(reg, "_loaded", False)
    monkeypatch.setattr(reg, "_import_errors", {})
    with pytest.warns(UserWarning, match="_broken_snn_pkg import 실패"):
        reg.load_builtin()
    assert isinstance(build_policy(tiny_cfg()), Policy)
    with pytest.raises(KeyError, match="spikingjelly_not_installed_xyz"):
        build_policy(tiny_cfg(encoder="spiking_transformer"))


def test_select_ckpt_rank_rule():
    """v1.2 선택 규칙: 후보 = 3 cm >= 최고 - 2%p -> 후보 중 1.5 cm 최대 -> xy 중앙값 최소 -> 앞 step."""
    sys.path.insert(0, str(REPO / "tools"))
    from select_ckpt import candidates, select

    def row(step, s3, s15, xy):
        return {"step": step, "success_rate": s3, "success_rate_ref_1p5cm": s15, "final_xy_dist_median": xy}

    rows = [row(10, 0.94, 0.99, 0.001),   # 최고 0.97에서 3%p -> 후보 아님 (1.5 cm가 가장 높아도)
            row(20, 0.97, 0.80, 0.009),
            row(30, 0.95, 0.85, 0.009),   # 정확히 2%p -> 후보 (포함)
            row(40, 0.96, 0.85, 0.007),
            row(50, 0.96, 0.85, 0.007)]   # 40과 동률 -> 앞 step
    assert [r["step"] for r in candidates(rows)] == [20, 30, 40, 50]
    assert select(rows)["step"] == 40
    # 2%p는 최고값 기준 한 번만: 0.98 -> 0.96 -> 0.94로 사슬처럼 이어지지 않는다
    chain = [row(1, 0.98, 0.70, 0.005), row(2, 0.96, 0.80, 0.005), row(3, 0.94, 0.95, 0.005)]
    assert [r["step"] for r in candidates(chain)] == [1, 2]
    assert select(chain)["step"] == 2


def test_select_ckpt_regression_small_s0():
    """고정 입력: 작은 ANN seed 0 (runs/act_small_n200_s0)의 dev 100 결과.
    v1.1 규칙은 30k (3 cm 100%, 1.5 cm 80%)를 골랐다. v1.2는 후보 {30k, 50k, 80k, 90k} 중 80k를 고른다
    (1.5 cm 89%로 90k와 동률, xy 중앙값 6.49 < 6.88 mm)."""
    sys.path.insert(0, str(REPO / "tools"))
    from select_ckpt import candidates, select

    table = [(10000, 0.95, 0.74, 0.009395503775863595),
             (20000, 0.87, 0.59, 0.012574143104438433),
             (30000, 1.0, 0.8, 0.008737161662896257),
             (40000, 0.97, 0.9, 0.00624052669256182),
             (50000, 0.98, 0.82, 0.007403788730923321),
             (60000, 0.97, 0.83, 0.0068695253409065266),
             (70000, 0.97, 0.88, 0.007970416539566934),
             (80000, 0.99, 0.89, 0.006492133607373636),
             (90000, 0.99, 0.89, 0.006875336532945614),
             (100000, 0.97, 0.9, 0.005576728214772027)]
    rows = [{"step": a, "success_rate": b, "success_rate_ref_1p5cm": c, "final_xy_dist_median": d}
            for a, b, c, d in table]
    assert [r["step"] for r in candidates(rows)] == [30000, 50000, 80000, 90000]
    assert select(rows)["step"] == 80000
