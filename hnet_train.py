import torch
import pytorch_lightning as pl
from lightning.pytorch.loggers import CSVLogger
from pytorch_lightning.callbacks import ModelCheckpoint
import glob, os
from model_scripts.Losses import ratio_loss, matryoshka_infoNCE_group_loss, matryoshka_cosine_loss, variance_loss
from model_scripts.utils import save_model_safetensors,load_model_safetensors, get_hardneg_dataloader
from model_scripts.HNet import HNetEmbedding
import torch.nn.functional as F
import torch.nn as nn


def get_last_ckpt(log_dir="lightning_logs"):
    versions = [d for d in glob.glob(os.path.join(log_dir, "version_*")) if os.path.isdir(d)]
    if not versions: 
        return None
    latest_version = max(versions, key=os.path.getmtime)
    ckpts = glob.glob(os.path.join(latest_version, "checkpoints", "*.ckpt"))
    return max(ckpts, key=os.path.getmtime) if ckpts else None

# ------------------------
# Trainer
# ------------------------

class HNetEmbeddingTrainer(pl.LightningModule):
    """distill_mode: infonce|cosine"""
    def __init__(
        self,
        dim=256,
        max_dim=2048,
        lr=2e-4,
        alpha=0.03,
        distill_mode="infonce",
        model_path=None,
    ):
        super().__init__()

        # ---- Student ----
        self.model = load_model_safetensors(model_path, dim=dim, max_dim=max_dim) if model_path \
                     else HNetEmbedding(dim, max_dim)
        self.lr = lr
        self.alpha = alpha
        self.distill_mode = distill_mode

        # Mixed precision friendly
        self.save_hyperparameters(ignore=["model"])

    def forward(self, x):
        return self.model(x)


    def training_step(self, batch, batch_idx):

        (q_x, q_teacher, _), (d_x, d_teacher, d_labels, _) = batch

        q_emb, q_stats = self.model(q_x)   # [1, D]
        d_emb, d_stats = self.model(d_x)   # [N_docs, D]

        # --- InfoNCE ---
        info_loss = matryoshka_infoNCE_group_loss(q_emb,d_emb,d_labels)
        
        # --- Cosine teacher supervision ---
        # cos_loss = matryoshka_cosine_loss(q_emb, q_teacher) + \
        #         matryoshka_cosine_loss(d_emb, d_teacher)

        # --- Mix schedule ---
        step = self.global_step if hasattr(self, "global_step") else 0
        # T = 10_000
        # mix_info = max(0.3, 1.0 - step / float(T))
        # mix_cos  = 1.0 - mix_info
        # loss_embed = mix_info * info_loss + mix_cos * cos_loss

        loss_embed = info_loss

        # --- Ratio regularization ---
        rloss = ratio_loss(*q_stats[0]) + ratio_loss(*d_stats[1])
        W = 5000
        alpha_warm = self.alpha * min(1.0, step / max(1, W))
        cap_frac = 0.2
        with torch.no_grad():
            cap = cap_frac * (loss_embed.detach() + 1e-6) / (rloss.detach() + 1e-6)
        effective_alpha = alpha_warm * torch.clamp(cap, max=1.0)

        total_loss = loss_embed + effective_alpha * rloss

        # logging
        self.log("loss/infoNCE", info_loss, on_step=True, on_epoch=True, prog_bar=True, logger=True)
        # self.log("loss/cosine", cos_loss, on_step=True, on_epoch=True, prog_bar=True, logger=True)
        self.log("loss/ratio", rloss, on_step=True, on_epoch=True, prog_bar=False, logger=True)
        self.log("loss/total", total_loss, on_step=True, on_epoch=True, prog_bar=True, logger=True)

        return total_loss


    def configure_optimizers(self):
        outer, inner, head = [], [], []
        for name, p in self.model.named_parameters():
            if "stage0" in name:     
                outer.append(p)
            elif "stage1" in name:   
                inner.append(p)
            else:
                head.append(p)

        return torch.optim.AdamW(
            [
                {"params": outer, "lr": self.lr * 1},   
                {"params": inner, "lr": self.lr * 0.05},   
                {"params": head, "lr": self.lr * 0.5},          
            ],
            weight_decay=0.01
        )


def main():
    train_loader = get_hardneg_dataloader()
    model = HNetEmbeddingTrainer(
        dim=256,
        max_dim=2048,
        lr=2e-4,
        alpha=0.2,
        distill_mode="cosine",
        model_path="models/H-Net-2stage-gte-base-2048Metroishka-DestilStella.safetensors"
    )

    # last_ckpt = get_last_ckpt()
    logger = CSVLogger("./")

    torch.set_float32_matmul_precision('medium')


    # if last_ckpt is not None:
    #     ckpt = torch.load(last_ckpt, map_location="cpu")
    #     model.load_state_dict(ckpt["state_dict"], strict=False)

    trainer = pl.Trainer(
        max_epochs=5,
        precision="bf16-mixed", 
        accelerator="gpu",
        gradient_clip_val=1.0,
        accumulate_grad_batches=512,
        log_every_n_steps=10,
        enable_model_summary=False,
        callbacks=[ModelCheckpoint(save_top_k=2, monitor="loss/total")],
        logger=logger
    )


    trainer.fit(model, train_loader)

    save_model_safetensors(model, "models/H-Net-2stage-gte-base-2048Metroishka-DestilStella.safetensors")


if __name__ == "__main__":
    main()
