import torch.nn.functional as F
import torch

def ratio_loss(p, b, N=3):
    """
    This loss is needed to prevent the H-Net to converge on trival soluions
    N controls the target compression ratio"""
    F = b.mean()
    G = p.mean()
    return (N / (N - 1)) * (((N - 1) * F * G) + (1 - F) * (1 - G))


def matryoshka_infoNCE_loss(emb_a, emb_b, dims=[128, 256, 512, 1024, 2048], temperature=0.05):
    """InfoNCE loss"""
    total = 0
    for d in dims:
        # Normalize for cosine similarity
        a = F.normalize(emb_a[:, :d], dim=-1)
        b = F.normalize(emb_b[:, :d], dim=-1)

        # Cross-similarity matrix
        sim = torch.matmul(a, b.T)  # [B, B]

        # Ground-truth: diagonal 
        labels = torch.arange(len(a), device=a.device)

        # Contrastive loss
        loss = F.cross_entropy(sim / temperature, labels)
        total += loss
    return total / len(dims)


def matryoshka_cosine_loss(emb_a, emb_b, dims=[128, 256, 512, 1024, 2048]):
    total = 0
    for d in dims:
        a = F.normalize(emb_a[:, :d], dim=-1)
        b = F.normalize(emb_b[:, :d], dim=-1)
        loss = 1 - F.cosine_similarity(a, b, dim=-1).mean()
        total += loss
    return total / len(dims)


def variance_loss(x, eps=1e-4):
    std = torch.sqrt(x.var(dim=0) + eps)
    return torch.mean(F.relu(1 - std))


def distillation_loss(student_emb, teacher_emb, temperature=0.05):
    """
    Aligns student embeddings to teacher embeddings using InfoNCE-like objective.
    """
    # Normalize
    student_emb = F.normalize(student_emb, dim=-1)
    teacher_emb = F.normalize(teacher_emb, dim=-1)

    # Similarity
    sim = torch.matmul(student_emb, teacher_emb.T)  # [B, B]
    labels = torch.arange(len(student_emb), device=sim.device)

    return F.cross_entropy(sim / temperature, labels)


def matryoshka_infoNCE_group_loss(q_emb, d_emb, labels, 
                                  dims=[128, 256, 512, 1024, 2048],
                                  temperature=0.05):
    """
    Matryoshka InfoNCE for query–doc with group-aware positives.

    q_emb: [Bq, D]
    d_emb: [Bd, D]
    labels: list of str ("positive"/"negative")
    group_ids: list of ints, aligns with d_emb (docs)

    For each query, its positive doc is the one with the same group_id and label="positive".
    """
    total = 0.0

    for d in dims:
        sim = torch.matmul(
            F.normalize(q_emb[:, :d], dim=-1), 
            F.normalize(d_emb[:, :d], dim=-1).T
        )
        sim = sim / temperature  

        pos_idx = labels.index("positive")
        target = torch.tensor([pos_idx], device=sim.device)

        loss = F.cross_entropy(sim, target)
        total += loss

    return total / len(dims)
