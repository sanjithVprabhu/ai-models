"""Direct Preference Optimization (Rafailov 2023). Optimize the policy directly on
   preference data without an explicit reward model, by deriving a closed-form solution
   under a KL constraint:
       L_DPO = -E[ log sig( beta * (log pi(y_w|x)/pi_ref(y_w|x) - log pi(y_l|x)/pi_ref(y_l|x)) ) ]
   Far simpler & more stable than RLHF-PPO. Used heavily in modern LLM fine-tuning."""
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
import sys, os
from importlib import import_module
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "05_transformers_core"))
gpt_mod = import_module("03_gpt")  # type: ignore


def seq_logprob(model, prompt, completion):
    """Sum of log-probs of `completion` given `prompt` (teacher-forced)."""
    full = torch.cat([prompt, completion], dim=1)
    logits, _ = model(full[:, :-1])
    lp = F.log_softmax(logits, -1).gather(2, full[:, 1:].unsqueeze(-1)).squeeze(-1)
    return lp[:, prompt.size(1) - 1:].sum(-1)


def dpo_loss(policy, ref, prompt, chosen, rejected, beta=0.1):
    lp_pi_c = seq_logprob(policy, prompt, chosen)
    lp_pi_r = seq_logprob(policy, prompt, rejected)
    with torch.no_grad():
        lp_rf_c = seq_logprob(ref, prompt, chosen)
        lp_rf_r = seq_logprob(ref, prompt, rejected)
    pi_logr = lp_pi_c - lp_pi_r
    ref_logr = lp_rf_c - lp_rf_r
    return -F.logsigmoid(beta * (pi_logr - ref_logr)).mean()


def main():
    torch.manual_seed(0)
    V, T = 30, 16
    base = gpt_mod.GPT(vocab=V, T=T, d=32, h=4, n=2, ff=128)
    ref = copy.deepcopy(base); ref.eval()
    for p in ref.parameters(): p.requires_grad_(False)
    opt = torch.optim.AdamW(base.parameters(), lr=1e-3)
    for step in range(200):
        prompt = torch.randint(0, V, (4, 4))
        chosen = torch.randint(0, V // 2, (4, 4))             # prefer first half of vocab
        rejected = torch.randint(V // 2, V, (4, 4))
        loss = dpo_loss(base, ref, prompt, chosen, rejected)
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 40 == 0:
            print(f"step {step}  DPO_loss={loss.item():.4f}")


if __name__ == "__main__":
    main()
