import re
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from mamba_ssm import Mamba 
from transformers import AutoModel, BitsAndBytesConfig
import warnings
from model_scripts.configs import CACHE_DIR

warnings.filterwarnings("ignore", message="MatMul8bitLt: inputs will be cast from .* to float16 during quantization")

# =============
# HNet Modules
# =============

class ByteEmbedding(nn.Module):
    "creates embeddings from bytes so they can pass through the Routing module"
    def __init__(self, dim):
        super().__init__()
        self.embedding = nn.Embedding(256, dim) 

    def forward(self, x):
        return self.embedding(x)
    

# Encoder part (chunking part of the architecture)
class RoutingModule(nn.Module):
    """Figures out the boundries in the sequence"""
    def __init__(self, dim):
        super().__init__()
        self.Wq = nn.Linear(dim, dim, bias=False)
        self.Wk = nn.Linear(dim, dim, bias=False)

    def forward(self, x):
        # x: [B, T, D]
        q = self.Wq(x)          # [B, T, D]
        k = self.Wk(x)          # [B, T, D]
        sim = F.cosine_similarity(q[:, 1:], k[:, :-1], dim=-1)  # [B, T-1]
        p = 0.5 * (1.0 - sim)   # [B, T-1]
        ones = torch.ones(p.size(0), 1, device=x.device, dtype=x.dtype)
        p = torch.cat([ones, p], dim=1)                          # [B, T]
        b = (p >= 0.5).float()                                   # [B, T]
        return p, b


class Downsampler(nn.Module):
    """Compresses the output of the routing module so it can pass into the main net effectively"""
    def forward(self, x, b):
        # x: [B, T, D], b: [B, T] in {0,1}
        B, T, D = x.shape
        idxs_list, x_list = [], []
        lengths = []

        for bi in range(B):
            idxs = torch.nonzero(b[bi] > 0.5, as_tuple=False).squeeze(-1)  # [K_i]
            if idxs.numel() == 0:
                # ensure at least one index (fallback to first position)
                idxs = torch.tensor([0], device=x.device)
            xi = x[bi, idxs]  # [K_i, D]
            idxs_list.append(idxs)
            x_list.append(xi)
            lengths.append(xi.size(0))

        Kmax = max(lengths)
        x_pad = x_list[0].new_zeros((B, Kmax, D))
        idxs_pad = b.new_full((B, Kmax), fill_value=-1, dtype=torch.long)
        mask = b.new_zeros((B, Kmax))

        for bi in range(B):
            k = lengths[bi]
            x_pad[bi, :k] = x_list[bi]
            idxs_pad[bi, :k] = idxs_list[bi]
            mask[bi, :k] = 1.0

        return x_pad, idxs_pad, mask, lengths


# Decoder part (De- chunking part of the architecture)
class SmoothingModule(nn.Module):
    def forward(self, z, p_sel, mask):
        """
        z:      [B, Kmax, D]   (downsampled sequence)
        p_sel:  [B, Kmax]      (p gathered at boundary indices, padded)
        mask:   [B, Kmax]      (1 for valid, 0 for pad)
        """
        B, Kmax, D = z.shape
        out = z.new_zeros(B, Kmax, D)
        prev = z.new_zeros(B, D)

        for t in range(Kmax):
            m = mask[:, t].unsqueeze(-1)        # [B,1]
            pt = p_sel[:, t].unsqueeze(-1)      # [B,1]
            curr = pt * z[:, t, :] + (1.0 - pt) * prev  # [B, D]
            prev = torch.where(m > 0, curr, prev)
            out[:, t, :] = torch.where(m > 0, curr, out[:, t, :])
        return out


class Upsampler(nn.Module):
    def forward(self, z_smooth, idxs_pad, T):
        """
        z_smooth: [B, Kmax, D]
        idxs_pad: [B, Kmax] (original positions; -1 where padded)
        T:        int (original sequence length)
        returns:  [B, T, D] (filled at boundary positions; zeros elsewhere)
        """
        B, Kmax, D = z_smooth.shape
        up = z_smooth.new_zeros(B, T, D)
        for bi in range(B):
            valid = idxs_pad[bi] >= 0
            idxs = idxs_pad[bi][valid]                # [K_i]
            if idxs.numel() == 0: continue
            up[bi, idxs] = z_smooth[bi, valid]        # scatter
        return up


# Transformer-Model
class TransformerModule(nn.Module):
    def __init__(self, dim=256, 
                 model_name='Alibaba-NLP/gte-base-en-v1.5', 
                 freeze=True):
        """
        dim:        external interface dimension (fixed at 256 for HNet)
        model_name: pretrained transformer to wrap (e.g. MiniLM, GTE, etc.)
        freeze:     whether to freeze the transformer weights
        """
        super().__init__()

        # Define quantization configuration
        quantization_config = BitsAndBytesConfig(
            load_in_8bit=True,
            bnb_8bit_compute_dtype=torch.bfloat16
        )

        # Load transformer with quantization and flash attention
        self.transformer = AutoModel.from_pretrained(
            model_name,
            trust_remote_code=True,
            cache_dir=CACHE_DIR,
            quantization_config=quantization_config,
        )

        self.transformer.eval()

        # Grab hidden size
        hidden_size = self.transformer.config.hidden_size

        # Project into transformer space
        self.input_proj = nn.Linear(dim, hidden_size)

        if freeze:
            for p in self.transformer.parameters():
                p.requires_grad = False
        
        self.transformer.gradient_checkpointing_enable()

        self.output_proj = nn.Linear(hidden_size, dim)

    def forward(self, x, attention_mask=None):
        # Project into transformer hidden space
        x_proj = self.input_proj(x)

        max_len = self.transformer.config.max_position_embeddings  # 512
        if x_proj.size(1) > max_len:
            x_proj = x_proj[:, :max_len, :]
            if attention_mask is not None:
                attention_mask = attention_mask[:, :max_len]
        
        # Forward through transformer
        outputs = self.transformer(inputs_embeds=x_proj, attention_mask=attention_mask)
        h = outputs.last_hidden_state   # [B, T, hidden_size]

        # Project back to HNet space
        return self.output_proj(h)
    
    
# ==========
# HNet-Stage
# ==========
class HNetStage(nn.Module):
    def __init__(self, dim, main_transformer=True, model_name="Alibaba-NLP/gte-base-en-v1.5", freeze=True):
        super().__init__()
        self.main_transformer = main_transformer
        self.encoder = Mamba(d_model=dim, d_state=16, d_conv=4, expand=2)
        self.router = RoutingModule(dim)
        self.downsampler = Downsampler()
        if main_transformer:
            self.main = TransformerModule(
                dim=dim,
                model_name=model_name,
                freeze=freeze
            )
            self.window_size = self.main.transformer.config.max_position_embeddings
            self.stride = int(self.window_size * 0.875)  
        else:
            self.main = Mamba(d_model=dim, d_state=16, d_conv=4, expand=2)

        self.smoothing = SmoothingModule()
        self.upsampler = Upsampler()
        self.decoder = Mamba(d_model=dim, d_state=16, d_conv=4, expand=2)
        self.norm_out = nn.LayerNorm(dim)

    def forward(self, x):
        B, T, D = x.shape
        xe = self.encoder(x)                     # [B, T, D]
        p, b = self.router(xe)                   # [B, T], [B, T]
        x_down, idxs_pad, mask, lengths = self.downsampler(xe, b)  # [B, Kmax, D]
        p_sel = torch.gather(p, 1, torch.clamp(idxs_pad, min=0))
        p_sel = p_sel * (idxs_pad >= 0).float()
        Kmax = x_down.shape[1]

        ar = torch.arange(Kmax, device=x.device)[None, :]
        lengths = torch.tensor(lengths, device=x.device)
        hf_attention_mask = (ar < lengths[:, None]).long()

        # === Sliding-window pass ===
        if self.main_transformer:
            z_chunks = []
            for start in range(0, Kmax, self.stride):
                end = min(start + self.window_size, Kmax)
                if start >= end:
                    break
                z_chunk = self.main(
                    x_down[:, start:end, :],
                    attention_mask=hf_attention_mask[:, start:end]
                )  # [B, end-start, D]
                z_chunks.append(z_chunk)

            # concat back (truncate/pad to Kmax to keep shape consistent)
            z = torch.cat(z_chunks, dim=1)
            if z.size(1) < Kmax:
                pad_len = Kmax - z.size(1)
                pad = z.new_zeros(B, pad_len, D)
                z = torch.cat([z, pad], dim=1)
            elif z.size(1) > Kmax:
                z = z[:, :Kmax, :]

        else:
            z = self.main(x_down)

        z_smooth = self.smoothing(z, p_sel, mask)   # [B, Kmax, D]
        zu = self.upsampler(z_smooth, idxs_pad, T)  # [B, T, D]
        out = self.decoder(zu + xe)   # [B, T, D]
        out = self.norm_out(out)
        return out, (p, b, idxs_pad, mask)
    

class HNetEmbedding(nn.Module):
    """
    dim: the dimensions that input bytes will be encoded to pass through the model
    max_dim: model output dimension (embedding)
    """
    def __init__(self, dim=256, max_dim=2048):
        super().__init__()
        self.byte_embed = ByteEmbedding(dim)  
        self.stage0 = HNetStage(dim, main_transformer=False)
        self.stage1 = HNetStage(dim, main_transformer=True)
        self.proj = self.proj = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, 1024),
            nn.ReLU(),
            nn.Linear(1024, max_dim)
        )
        self.norm_final = nn.LayerNorm(dim)

    def forward(
        self,
        x_ids: torch.LongTensor,
        return_sequence: bool = False,
        sequence_stage: str = "last", 
    ):
        """
        x_ids: [B, T] bytes
        return_sequence: if True, also return the full sequence from selected stage
        sequence_stage: which stage's sequence to return for chunking ("last"=stage2)
        """
        # Byte embed
        x = self.byte_embed(x_ids)  # [B, T, D]

        # Stage 0
        x0, (p0, b0, idxs0, mask0) = self.stage0(x)

        # Stage 1 (Transformer)
        x1, (p1, b1, idxs1, mask1) = self.stage1(x0)


        pooled = self._safe_mean_pool(x1)     # [B, D]

        pooled = self.norm_final(pooled)
        emb = self.proj(pooled)     # [B, max_dim]

        stats_all = [(p0, b0), (p1, b1)]

        if not return_sequence:
            return emb, stats_all

        # Choose which sequence to expose for external chunking
        if sequence_stage == "last":
            seq_out = x1
        elif sequence_stage == "stage0":
            seq_out = x0
        else:
            raise ValueError("sequence_stage must be one of {'last','stage0'}")

        return emb, stats_all, seq_out
    
    def _safe_mean_pool(self, x):
        # x: [B, T, D]
        denom = (x.size(1) + 1e-8)
        pooled = x.sum(dim=1) / denom
        return torch.nan_to_num(pooled, nan=0.0, posinf=1e4, neginf=-1e4)


    def _snap_boundary_to_whitespace(self, boundary: int, text: str, search_window: int = 16):
        """Helper to find the nearest whitespace to a proposed boundary index."""
        # Search for a space/newline before and after the boundary
        start = max(0, boundary - search_window)
        end = min(len(text), boundary + search_window)
        
        best_pos = boundary
        min_dist = float('inf')

        # Find all whitespace characters in the window
        for match in re.finditer(r'\s', text[start:end]):
            pos = start + match.start()
            dist = abs(pos - boundary)
            if dist < min_dist:
                min_dist = dist
                best_pos = pos
        
        return best_pos + 1
    

    def encode(self, texts:list[str], device="cuda")->list[torch.Tensor]:
        """
        Generates global embeddings of the texts in bulk, no chunking involved.
        Text limit is your vram
        """
        self.eval()
        if type(texts) == str:
            texts = [texts]

        byte_seqs = [list(t.encode("utf-8")) for t in texts]
        lengths = [len(b) for b in byte_seqs]
        max_len_batch = max(lengths)

        padded = torch.zeros(len(byte_seqs), max_len_batch, dtype=torch.long)
        for i, b in enumerate(byte_seqs):
            padded[i, :len(b)] = torch.tensor(b, dtype=torch.long)

        padded = padded.to(device)

        with torch.no_grad() and torch.amp.autocast('cuda'):
            emb, _ = self.forward(padded) 
            global_embs = F.normalize(emb, dim=-1)

        return global_embs.cpu()


    def encode_with_chunks_batch(
        self,
        texts: list[str],
        max_embeddings: int = 250,
        device="cuda",
        min_chunk_size: int = 4000,
        min_factor=0.5,
    ):
        """
        Encode a batch of texts into global + chunk embeddings.
        Global embeddings are computed in parallel on GPU.
        Chunk embeddings are computed per-string but reuse the batched forward pass.

        Returns a list of

        {
            "global_embedding": global_emb,
            "chunk_embeddings": chunk_embeddings
        }

        If text is too small the embedding in chunk_embeddings = global_emb.
        Chunks are determined by snapping router boundaries to nearest whitespace,
        plus heuristics to keep cohesion for RAG.
        """
        self.eval()
        results = []
        if not texts:
            return results
        if isinstance(texts, str):
            texts = [texts]

        # --- 1. Convert texts to byte sequences and pad ---
        byte_seqs = [list(t.encode("utf-8")) for t in texts]
        seqlens = [len(b) for b in byte_seqs]
        max_len_batch = max(seqlens)

        padded = torch.zeros(len(byte_seqs), max_len_batch, dtype=torch.long)
        for i, b in enumerate(byte_seqs):
            padded[i, :len(b)] = torch.tensor(b, dtype=torch.long)

        padded = padded.to(device)

        # --- 2. Run forward in batch (always take last stage seq + boundaries) ---
        with torch.no_grad(), torch.amp.autocast("cuda"):
            emb, stats_all, encoder_output = self.forward(
                padded, return_sequence=True, sequence_stage="last"
            )
            global_embs = F.normalize(emb, dim=-1).cpu()

        # --- 3. Process each text individually (CPU loop) ---
        for idx, text in enumerate(texts):
            seqlen = seqlens[idx]
            global_emb = global_embs[idx]

            if seqlen <= min_chunk_size:
                results.append(
                    {
                        "global_embedding": global_emb,
                        "chunk_embeddings": [
                            {"chunkText": text, "embedding": global_emb}
                        ],
                    }
                )
                continue

            # ---- Use boundaries from last stage only ----
            p, b = stats_all[-1]  # stage2
            p = p[idx].squeeze(0)
            b = b[idx].squeeze(0)

            full_text_decoded = text

            # raw router boundaries
            raw_router_boundaries = (b.nonzero().squeeze(-1)).tolist()
            snapped_router_boundaries = [
                self._snap_boundary_to_whitespace(boundary, full_text_decoded)
                for boundary in raw_router_boundaries
            ]

            # heuristic boundaries
            heuristic_boundaries = []
            char_to_byte_map = {0: 0}
            byte_pos = 0
            for i, char in enumerate(full_text_decoded):
                byte_pos += len(char.encode("utf-8"))
                char_to_byte_map[i + 1] = byte_pos

            for match in re.finditer(r"\n\s*\n|[.!?]\s+", full_text_decoded):
                heuristic_boundaries.append(char_to_byte_map[match.end()])

            boundaries = sorted(
                set([0] + snapped_router_boundaries + heuristic_boundaries + [seqlen])
            )

            # ---- chunk splitting ----
            chunks = []
            for i in range(len(boundaries) - 1):
                start, end = boundaries[i], boundaries[i + 1]
                if start < end:
                    chunks.append([start, end])
            if not chunks:
                chunks.append([0, seqlen])

            # merge small chunks
            merged_chunks = []
            if chunks:
                current_chunk = chunks[0]
                for next_chunk in chunks[1:]:
                    if (current_chunk[1] - current_chunk[0]) < min_chunk_size:
                        current_chunk[1] = next_chunk[1]
                    else:
                        merged_chunks.append(tuple(current_chunk))
                        current_chunk = next_chunk
                merged_chunks.append(tuple(current_chunk))
            chunks = merged_chunks

            if (
                len(chunks) > 1
                and (chunks[-1][1] - chunks[-1][0]) < min_chunk_size * min_factor
            ):
                new_end = chunks[-1][1]
                prev_start = chunks[-2][0]
                chunks[-2] = (prev_start, new_end)
                chunks.pop()

            # enforce max_embeddings
            while len(chunks) > max_embeddings:
                chunk_sizes = [end - start for start, end in chunks]
                smallest_idx = min(range(len(chunk_sizes)), key=chunk_sizes.__getitem__)
                if smallest_idx == 0:
                    merge_idx = 1
                elif smallest_idx == len(chunks) - 1:
                    merge_idx = smallest_idx - 1
                else:
                    merge_idx = (
                        smallest_idx - 1
                        if chunk_sizes[smallest_idx - 1] < chunk_sizes[smallest_idx + 1]
                        else smallest_idx + 1
                    )
                if merge_idx < smallest_idx:
                    chunks[merge_idx] = (chunks[merge_idx][0], chunks[smallest_idx][1])
                    chunks.pop(smallest_idx)
                else:
                    chunks[merge_idx] = (chunks[smallest_idx][0], chunks[merge_idx][1])
                    chunks.pop(smallest_idx)

            # --- 4. Build chunk embeddings ---
            chunk_embeddings = []
            enc_out = encoder_output[idx]  # [seq, dim]
            for start, end in chunks:
                span_text = full_text_decoded[start:end]
                if not span_text.strip():
                    continue
                span_emb_raw = enc_out[start:end].mean(dim=0)
                with torch.amp.autocast("cuda"):
                    span_emb = self.proj(span_emb_raw.to(device))
                chunk_embeddings.append(
                    {
                        "chunkText": span_text.strip(),
                        "embedding": F.normalize(span_emb, dim=-1).cpu(),
                    }
                )

            results.append(
                {"global_embedding": global_emb, "chunk_embeddings": chunk_embeddings}
            )

        return results


