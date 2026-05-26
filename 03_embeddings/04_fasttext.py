"""FastText (Bojanowski 2016). Each word is the sum of its char n-gram vectors --
   gives subword generalization to OOV / rare / morphologically rich words."""
import torch
import torch.nn as nn


def char_ngrams(word, nmin=3, nmax=6):
    word = f"<{word}>"
    out = set([word])
    for n in range(nmin, nmax + 1):
        for i in range(len(word) - n + 1):
            out.add(word[i:i + n])
    return list(out)


class FastText(nn.Module):
    def __init__(self, hash_size=2 ** 14, dim=32, n_classes=2):
        super().__init__()
        self.emb = nn.EmbeddingBag(hash_size, dim, mode="mean")
        self.fc = nn.Linear(dim, n_classes)
        self.hash_size = hash_size

    def hash_ngrams(self, sentence):
        ids, offsets = [], [0]
        for w in sentence.split():
            for g in char_ngrams(w):
                ids.append(hash(g) % self.hash_size)
            offsets.append(len(ids))
        offsets.pop()
        return torch.tensor(ids), torch.tensor(offsets)

    def forward(self, sentences):
        all_ids, offs, cursor = [], [], 0
        for s in sentences:
            ids, _ = self.hash_ngrams(s)
            all_ids.append(ids)
            offs.append(cursor)
            cursor += len(ids)
        ids = torch.cat(all_ids)
        offs = torch.tensor(offs)
        vec = self.emb(ids, offs)
        return self.fc(vec)


def main():
    sents = ["i love this movie", "this is terrible", "amazing film really enjoyed",
             "bad acting and bad plot", "fantastic", "awful", "great great great",
             "horrible horrible"]
    labels = torch.tensor([1, 0, 1, 0, 1, 0, 1, 0])
    model = FastText(n_classes=2)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    for ep in range(200):
        loss = nn.functional.cross_entropy(model(sents), labels)
        opt.zero_grad(); loss.backward(); opt.step()
        if ep % 40 == 0:
            print(f"epoch {ep}  loss={loss.item():.4f}")
    preds = model(sents).argmax(-1).tolist()
    print("predictions:", preds, "  labels:", labels.tolist())


if __name__ == "__main__":
    main()
