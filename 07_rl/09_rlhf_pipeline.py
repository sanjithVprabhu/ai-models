"""Full RLHF pipeline end-to-end (Stiennon 2020 / Ouyang 2022 / InstructGPT).
   Three stages:
     1) SFT: supervised fine-tuning on (prompt, completion) demonstrations
     2) RM: train a reward model on (prompt, chosen, rejected) preferences -- Bradley-Terry loss
     3) PPO: optimize the policy against the RM while penalizing KL from the SFT reference.

   We use a tiny char-level GPT to keep things runnable in seconds."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import sys, os
from importlib import import_module
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "05_transformers_core"))
gpt_mod = import_module("03_gpt")  # type: ignore


# ===== Stage 1: SFT =====
def sft_step(model, x, y, opt):
    _, loss = model(x, y)
    opt.zero_grad(); loss.backward(); opt.step()
    return loss.item()


# ===== Stage 2: Reward Model =====
class RewardModel(nn.Module):
    def __init__(self, backbone: gpt_mod.GPT):
        super().__init__()
        self.backbone = backbone
        d = backbone.head.in_features
        self.value_head = nn.Linear(d, 1)
        # remove LM head from backbone usage; we'll re-extract features
        for p in self.value_head.parameters(): p.requires_grad_(True)

    def features(self, idx):
        x = self.backbone.tok(idx) + self.backbone.pos(torch.arange(idx.size(1), device=idx.device).unsqueeze(0))
        for b in self.backbone.blocks: x = b(x)
        return self.backbone.ln_f(x)

    def reward(self, idx):
        h = self.features(idx)
        return self.value_head(h[:, -1]).squeeze(-1)


def rm_loss(rm, chosen, rejected):
    r_c = rm.reward(chosen); r_r = rm.reward(rejected)
    return -F.logsigmoid(r_c - r_r).mean()


# ===== Stage 3: PPO with KL penalty =====
def ppo_step(policy, ref, rm, prompts, max_new=8, lr=1e-3, kl_beta=0.1, clip_eps=0.2, opt=None):
    # rollout
    seqs = policy.generate(prompts, max_new=max_new)
    with torch.no_grad():
        logits_pi, _ = policy(seqs[:, :-1])
        logits_ref, _ = ref(seqs[:, :-1])
        rewards = rm.reward(seqs)             # scalar per sequence
        new_lp = F.log_softmax(logits_pi, -1).gather(2, seqs[:, 1:].unsqueeze(-1)).squeeze(-1)
        ref_lp = F.log_softmax(logits_ref, -1).gather(2, seqs[:, 1:].unsqueeze(-1)).squeeze(-1)
    # combine reward with KL penalty token-wise: r_t = -kl_beta * (lp - lp_ref); terminal r = RM(seq)
    kl_pen = -kl_beta * (new_lp - ref_lp)
    rewards_full = kl_pen.clone()
    rewards_full[:, -1] += rewards
    returns = rewards_full.flip(1).cumsum(1).flip(1)
    # PPO clipped update
    logits_pi2, _ = policy(seqs[:, :-1])
    lp = F.log_softmax(logits_pi2, -1).gather(2, seqs[:, 1:].unsqueeze(-1)).squeeze(-1)
    ratio = (lp - new_lp).exp()
    adv = (returns - returns.mean()) / (returns.std() + 1e-6)
    s1 = ratio * adv; s2 = ratio.clamp(1 - clip_eps, 1 + clip_eps) * adv
    loss = -torch.min(s1, s2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    return loss.item(), rewards.mean().item()


def main():
    torch.manual_seed(0)
    text = "hello world hello there world how are you " * 20
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in text])

    T, V = 16, len(chars)
    sft = gpt_mod.GPT(vocab=V, T=T, d=32, h=4, n=2, ff=128)
    opt = torch.optim.AdamW(sft.parameters(), lr=3e-3)
    for step in range(150):
        ix = torch.randint(0, len(data) - T - 1, (8,))
        x = torch.stack([data[i:i + T] for i in ix])
        y = torch.stack([data[i + 1:i + T + 1] for i in ix])
        if step % 50 == 0:
            print(f"SFT step {step}  loss={sft_step(sft, x, y, opt):.4f}")
        else:
            sft_step(sft, x, y, opt)

    # snapshot SFT as reference
    import copy
    ref = copy.deepcopy(sft); ref.eval()
    for p in ref.parameters(): p.requires_grad_(False)

    # train reward model: prefer continuations that contain 'world'
    rm = RewardModel(copy.deepcopy(sft))
    opt_rm = torch.optim.AdamW(rm.parameters(), lr=3e-3)
    for step in range(150):
        ix = torch.randint(0, len(data) - T - 1, (4,))
        chosen = torch.stack([data[i:i + T] for i in ix])
        rejected = chosen.clone()
        # corrupt rejected by random shuffle
        rejected = rejected[:, torch.randperm(T)]
        loss = rm_loss(rm, chosen, rejected)
        opt_rm.zero_grad(); loss.backward(); opt_rm.step()
        if step % 50 == 0:
            print(f"RM step {step}  loss={loss.item():.4f}")

    # PPO
    opt_ppo = torch.optim.AdamW(sft.parameters(), lr=5e-4)
    for step in range(50):
        prompt = torch.randint(0, V, (4, 4))
        l, r = ppo_step(sft, ref, rm, prompt, max_new=6, opt=opt_ppo)
        if step % 10 == 0:
            print(f"PPO step {step}  loss={l:.4f}  reward={r:.3f}")


if __name__ == "__main__":
    main()
