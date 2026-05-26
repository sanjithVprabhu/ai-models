"""Group Relative Policy Optimization (DeepSeekMath, 2024; later DeepSeek-R1).
   Variant of PPO that avoids training a separate value network. For each prompt, sample G
   completions; the advantage of a completion is its reward minus the *group mean* (and
   normalized by group std). Cheaper, used heavily for reasoning RL on LLMs."""
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
import sys, os
from importlib import import_module
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "05_transformers_core"))
gpt_mod = import_module("03_gpt")  # type: ignore


def sample_completions(model, prompt, G, max_new):
    out = []
    for _ in range(G):
        out.append(model.generate(prompt, max_new=max_new))
    return torch.cat(out, dim=0), prompt.repeat(G, 1)


def reward_fn(seqs, target_token):
    """Reward = fraction of `target_token` in the completion (toy task)."""
    return (seqs == target_token).float().mean(-1)


def grpo_step(policy, ref, prompt, target_token, G=4, max_new=8, beta=0.04, eps=0.2, opt=None):
    seqs, prompts = sample_completions(policy, prompt, G, max_new)
    rewards = reward_fn(seqs[:, prompts.size(1):], target_token)
    adv = (rewards - rewards.mean()) / (rewards.std() + 1e-6)
    # token-level log-probs
    logits_pi, _ = policy(seqs[:, :-1])
    logits_ref, _ = ref(seqs[:, :-1])
    lp_pi = F.log_softmax(logits_pi, -1).gather(2, seqs[:, 1:].unsqueeze(-1)).squeeze(-1)
    lp_ref = F.log_softmax(logits_ref, -1).gather(2, seqs[:, 1:].unsqueeze(-1)).squeeze(-1)
    with torch.no_grad():
        old_lp = lp_pi.clone()
    ratio = (lp_pi - old_lp).exp()
    surr1 = ratio * adv.unsqueeze(-1)
    surr2 = ratio.clamp(1 - eps, 1 + eps) * adv.unsqueeze(-1)
    pg_loss = -torch.min(surr1, surr2).mean()
    kl = (lp_pi.exp() * (lp_pi - lp_ref)).mean()
    loss = pg_loss + beta * kl
    opt.zero_grad(); loss.backward(); opt.step()
    return loss.item(), rewards.mean().item()


def main():
    torch.manual_seed(0)
    V, T, target = 20, 16, 7
    base = gpt_mod.GPT(vocab=V, T=T, d=32, h=4, n=2, ff=128)
    ref = copy.deepcopy(base); ref.eval()
    for p in ref.parameters(): p.requires_grad_(False)
    opt = torch.optim.AdamW(base.parameters(), lr=1e-3)
    for step in range(60):
        prompt = torch.randint(0, V, (1, 4))
        l, r = grpo_step(base, ref, prompt, target_token=target, opt=opt)
        if step % 10 == 0:
            print(f"step {step}  loss={l:.4f}  reward={r:.3f}")


if __name__ == "__main__":
    main()
