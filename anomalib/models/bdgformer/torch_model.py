from __future__ import annotations

import torch
import math
from torch import nn
import torch.nn.functional as F
import numpy as np
from math import sqrt


def infonce_loss_cosine(x1, x2, temperature=0.9):
    x1_flat = x1.reshape(-1, x1.size()[-1])
    x2_flat = x2.reshape(-1, x2.size()[-1])
    
    x1_norm = F.normalize(x1_flat, p=2, dim=1)
    x2_norm = F.normalize(x2_flat, p=2, dim=1)
    similarity_matrix = torch.matmul(x1_norm, x2_norm.T) / temperature
    
    positive_samples = similarity_matrix.diag()
    negative_samples = similarity_matrix - torch.diag(positive_samples)
    
    numerator = torch.exp(positive_samples)
    denominator = torch.sum(torch.exp(negative_samples), dim=1) + numerator
    loss = -torch.log(numerator / denominator)
    
    loss = loss.mean()
    
    return loss

class BdgformerModel(nn.Module):
    def __init__(self, sub_dim, flw_len, pkt_len, enc_in, c_out, d_model=512, n_heads=8, e_layers=3, d_ff=512,
                    dropout=0.0, activation='gelu', output_attention=False, temperature=1):
        super(BdgformerModel, self).__init__()
        self.flw_len = flw_len
        self.pkt_len = pkt_len
        self.output_attention = output_attention
        self.d_model = d_model

        self.plot_count = 0

        # Encoding
        self.embedding = DataEmbedding(enc_in, d_model, flw_len=self.flw_len, pkt_len=self.pkt_len, dropout=dropout)

        # Encoder
        self.encoder = TransformerEncoder(
            [
                TransformerLayer(
                    SelfAttention(
                        AttentionLayer(False, attention_dropout=dropout, output_attention=output_attention),
                        d_model, n_heads),  #pkt attention
                    SelfAttention(
                        AttentionLayer(False, attention_dropout=dropout, output_attention=output_attention),
                        d_model, n_heads),  #flw attention
                    flw_len+1,
                    pkt_len+1,
                    d_model,
                    d_ff,
                    dropout=dropout,
                    activation=activation,
                    temperature=temperature
                ) for l in range(e_layers)
            ],
            norm_layer=torch.nn.LayerNorm(d_model)
        )

        self.projection = nn.Sequential(
            nn.Linear(d_model, c_out, bias=True),
            )

    def forward(self, x):
        batch_size = x.shape[0]
        enc_out = self.embedding(x)
        enc_out = enc_out.reshape(enc_out.shape[0], self.flw_len+1, self.pkt_len+1, -1)

        enc_out, info_loss = self.encoder(enc_out)
        enc_out = self.projection(enc_out.reshape(batch_size, -1, self.d_model))

        if self.training:
            self.plot_count = 0
            return enc_out, info_loss
        
        enc_out = enc_out.reshape(batch_size, self.flw_len+1, self.pkt_len+1, -1)[:, :self.flw_len, :self.pkt_len, :]
        ad_score = 1-F.cosine_similarity(x[:, :self.flw_len, :self.pkt_len].reshape(x.shape[0], -1), enc_out.reshape(batch_size, -1), dim=-1)
        return ad_score, enc_out


class PositionalEmbedding(nn.Module):
    def __init__(self, d_model, max_len=100):
        super(PositionalEmbedding, self).__init__()
        # Compute the positional encodings once in log space.
        pe = torch.zeros(max_len, d_model).float()
        pe.require_grad = False

        position = torch.arange(0, max_len).float().unsqueeze(1)
        div_term = (torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model)).exp()

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return self.pe[:, :x.size(1)]

class TokenEmbedding(nn.Module):
    
    def __init__(self, enc_in, d_model):
        """ """
        super(TokenEmbedding, self).__init__()
        padding = 1 if torch.__version__ >= '1.5.0' else 2
        self.tokenConv = nn.Conv1d(in_channels=enc_in, out_channels=d_model,
                                    kernel_size=3, padding=padding, padding_mode='circular', bias=False)
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='leaky_relu')

    def forward(self, x):
        x = self.tokenConv(x.permute(0, 2, 1)).transpose(1, 2)
        return x


class DataEmbedding(nn.Module):
    """
        input: x [B, L, D] [128, 5, 40]-here d is enc_in, 40
        output: x [B, L, D] [128, 5, 128]-here d is d_model, 512.
        transform embedding en_in to d_model.
    """
    def __init__(self, enc_in, d_model, flw_len, pkt_len, dropout=0.0):
        super(DataEmbedding, self).__init__()

        self.value_embedding = TokenEmbedding(enc_in=enc_in, d_model=d_model)
        self.position_embedding = PositionalEmbedding(d_model=d_model)
        self.dropout = nn.Dropout(p=dropout)
        self.flw_len = flw_len
        self.pkt_len = pkt_len

        self.global_embedding = nn.Linear(enc_in, d_model)

    def forward(self, x):
        global_token = x[:, -1, -1]
        bridging_embedding = self.global_embedding(global_token.view(-1, 1))

        x = x.reshape(x.shape[0], -1, 1)

        x1 = self.value_embedding(x).reshape(x.shape[0], self.flw_len+1, self.pkt_len+1, -1)
        x2 = self.position_embedding(x).reshape(1, self.flw_len+1, self.pkt_len+1, -1)

        x2[:, self.flw_len:, :, :] = 1
        x2[:, :, self.pkt_len:, :] = 1

        x1[:, -1, :, :] = bridging_embedding.unsqueeze(1).repeat(1, x1.shape[2], 1)
        x1[:, :, -1, :] = bridging_embedding.unsqueeze(1).repeat(1, x1.shape[1], 1)

        return self.dropout(x1 + x2)


class TransformerEncoder(nn.Module):
    def __init__(self, attn_layers, norm_layer=None):
        super(TransformerEncoder, self).__init__()
        self.attn_layers = nn.ModuleList(attn_layers)
        self.norm = norm_layer

    def forward(self, x, attn_mask=None):
        total_loss = torch.tensor(0.0, requires_grad=True).to(x.device)
        for i, attn_layer in enumerate(self.attn_layers):
            x, loss, x_pkt_view, x_flw_view = attn_layer(x, attn_mask=attn_mask)
            if i !=0:
                total_loss += loss

        if self.norm is not None:
            x = self.norm(x)

        return x, total_loss, x_pkt_view, x_flw_view


class TransformerLayer(nn.Module):
    def __init__(self, pkt_attention, flw_attention, flw_len, pkt_len, d_model, d_ff=None, dropout=0.1, activation="relu", temperature=1):
        super(TransformerLayer, self).__init__()
        d_ff = d_ff or 4 * d_model
        self.pkt_attention = pkt_attention
        self.flw_attention = flw_attention
        self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1)
        self.conv3 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1)
        self.conv4 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.norm4 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu
        self.temperature = temperature
        self.flw_len = flw_len
        self.pkt_len = pkt_len

    def forward(self, x, attn_mask=None):
        for i in range(x.shape[1]):
            p = x[:, i,:,:]
            new_p = self.pkt_attention(
                p, p, p,
                attn_mask=attn_mask
            )
            p = p + self.dropout(new_p)
            y = p = self.norm1(p)
            y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))
            y = self.dropout(self.conv2(y).transpose(-1, 1))
            y = self.norm2(p + y)
            x[:, i,:,:] = y

        for j in range(x.shape[2]):
            new_f = self.flw_attention(
                f, f, f,
                attn_mask=attn_mask
            )
            f = f + self.dropout(new_f)
            y = f = self.norm3(f)
            y = self.dropout(self.activation(self.conv3(y.transpose(-1, 1))))
            y = self.dropout(self.conv4(y).transpose(-1, 1))
            y = self.norm4(f + y)
            x[:,:, j,:] = y

        x_pkt_view = torch.mean(x[:, -1, :-1,:].clone(), dim=1)
        x_flw_view = torch.mean(x[:, :-1, -1,:].clone(), dim=1) 

        loss = infonce_loss_cosine(x_pkt_view, x_flw_view, temperature=self.temperature)
        return x, loss


class SelfAttention(nn.Module):
    def __init__(self, attention, d_model, n_heads, d_keys=None,
                    d_values=None):
        super(SelfAttention, self).__init__()

        d_keys = d_keys or (d_model // n_heads)
        d_values = d_values or (d_model // n_heads)
        self.norm = nn.LayerNorm(d_model)
        self.inner_attention = attention
        self.query_projection = nn.Linear(d_model,
                                          d_keys * n_heads)
        self.key_projection = nn.Linear(d_model,
                                        d_keys * n_heads)
        self.value_projection = nn.Linear(d_model,
                                          d_values * n_heads)
        self.out_projection = nn.Linear(d_values * n_heads, d_model)

        self.n_heads = n_heads

    def forward(self, queries, keys, values, attn_mask, save_atten=False):
        B, L, _ = queries.shape
        _, S, _ = keys.shape
        H = self.n_heads

        queries = self.query_projection(queries).view(B, L, H, -1)  # here denote L length, _ dimension vec, reshape (H,-1) shape.
        keys = self.key_projection(keys).view(B, S, H, -1)
        values = self.value_projection(values).view(B, S, H, -1)

        out = self.inner_attention(
            queries,
            keys,
            values,
            attn_mask,
            save_atten,
        )
        out = out.view(B, L, -1)

        return self.out_projection(out)


class TriangularCausalMask():
    def __init__(self, B, L, device="cpu"):
        mask_shape = [B, 1, L, L]
        with torch.no_grad():
            self._mask = torch.triu(torch.ones(mask_shape, dtype=torch.bool), diagonal=1).to(device)

    @property
    def mask(self):
        return self._mask

class AttentionLayer(nn.Module):
    def __init__(self, mask_flag=True, scale=None, attention_dropout=0.0, output_attention=False):
        super(AttentionLayer, self).__init__()
        self.scale = scale
        self.mask_flag = mask_flag
        self.output_attention = output_attention
        self.dropout = nn.Dropout(attention_dropout)
        self.heatmap_count = 0

    def forward(self, queries, keys, values, attn_mask):
        # here q k v product and softmax layer
        B, L, H, E = queries.shape
        
        scale = self.scale or 1. / sqrt(E)

        scores = torch.einsum("blhe,bshe->bhls", queries, keys)
        if self.mask_flag:
            if attn_mask is None:
                attn_mask = TriangularCausalMask(B, L, device=queries.device)
            scores.masked_fill_(attn_mask.mask, -np.inf)
        attn = scale * scores

        qk_output = self.dropout(torch.softmax(attn, dim=-1))
        V = torch.einsum("bhls,bshd->blhd", qk_output, values)

        if self.output_attention:
            return (V.contiguous(), qk_output)
        else:
            return V.contiguous()