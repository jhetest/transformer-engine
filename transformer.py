import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch import Tensor
from typing import Optional


def causal_mask(size: int):
    # torch.triu returns the upper triangular part of a matrix
    # diagonal=1 means we keep the elements above the main diagonal
    mask = torch.triu(torch.ones((1, size, size)), diagonal=1).type(torch.int)
    return mask == 0 # Returns a matrix of True (keep) and False (mask)

def create_masks(src: Tensor, tgt: Tensor, pad_token: int):
    # 1. Source Padding Mask
    # Shape: (batch, 1, 1, seq_len)
    src_mask = (src != pad_token).unsqueeze(1).unsqueeze(2)

    # 2. Target Padding Mask
    # Shape: (batch, 1, 1, seq_len)
    tgt_padding_mask = (tgt != pad_token).unsqueeze(1).unsqueeze(2)

    # 3. Target Causal Mask (Look-ahead mask)
    # Shape: (1, seq_len, seq_len)
    size = tgt.size(1) # sequence length
    causal_mask = torch.triu(torch.ones((1, size, size)), diagonal=1).type(torch.int)
    causal_mask = (causal_mask == 0).to(tgt.device) # True for valid, False for future

    # 4. Final Target Mask
    # Logical AND: Must be NOT padding AND NOT future
    tgt_mask = tgt_padding_mask & causal_mask

    return src_mask, tgt_mask

class AttentionBlock(nn.Module):
    def __init__(self, d_model: int, h: int, dropout: float) -> None:
        super().__init__()
        self.d_model = d_model
        self.h = h

        assert d_model % h == 0, "d_model should be divisible by head(h)"
        self.d_k = d_model // h

        self.wq = nn.Linear(d_model, d_model, bias = False) # Query
        self.wk = nn.Linear(d_model, d_model, bias = False) # Key
        self.wv = nn.Linear(d_model, d_model, bias = False) # Value
        self.wo = nn.Linear(d_model, d_model, bias = False) # merged

        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def compute_attention(
        query: Tensor,
        key: Tensor,
        value: Tensor,
        mask: Optional[Tensor],
        dropout: nn.Dropout
        ):
        d_k = query.shape[-1]
        assert d_k != 0, "d_k should not be zero"
        attention_scores = query @ key.transpose(-2,-1) / math.sqrt(d_k)
        if mask is not None:
            attention_scores = attention_scores.masked_fill(mask == 0, -1e9)
        attention_scores = attention_scores.softmax(dim=-1)
        if dropout is not None:
          attention_scores = dropout(attention_scores)
        return (attention_scores @ value), attention_scores

    def forward(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        mask: Optional[Tensor] = None,
        skip_res: bool = True
        ):
        query = self.wq(q) # (batch, seq_len, d_model) -> (batch, seq_len, d_model)
        key = self.wk(k) # (batch, seq_len, d_model) -> (batch, seq_len, d_model)
        value = self.wv(v) # (batch, seq_len, d_model) -> (batch, seq_len, d_model)

        # adjust shape
        # (batch, seq_len, d_model) -> (batch, seq_len, h, d_k) -> (batch, h, seq_len, d_k)
        query = query.view(query.shape[0], query.shape[1], self.h, self.d_k).transpose(1,2)
        key = key.view(key.shape[0], key.shape[1], self.h, self.d_k).transpose(1,2)
        value = value.view(value.shape[0], value.shape[1], self.h, self.d_k).transpose(1,2)

        # calculate multi-head attention
        scores, self.attention_scores = AttentionBlock.compute_attention(query, key, value, mask, self.dropout)
        # Combine all the heads together
        # (batch, h, seq_len, d_k) --> (batch, seq_len, h, d_k) --> (batch, seq_len, d_model)
        scores = scores.transpose(1, 2).contiguous().view(scores.shape[0], -1, self.h * self.d_k)

        # Multiply by Wo
        # (batch, seq_len, d_model) --> (batch, seq_len, d_model)
        return self.wo(scores)

class LayerNorm(nn.Module):

  def __init__(self, features: int, epsilon: float = 10**-6) -> None:
    super().__init__()
    self.eps = epsilon
    self.alpha = nn.Parameter(torch.ones(features))
    self.bias = nn.Parameter(torch.zeros(features))

  def forward(self, x):
    mean = x.mean(dim=-1, keepdim=True)
    std = x.std(dim=-1, keepdim=True)
    return self.alpha * (x - mean) / (std + self.eps) + self.bias


class FeedForwardBlock(nn.Module):

  def __init__(self, d_model: int, d_ff: int, dropout: float) -> None:
    super().__init__()
    self.linear1 = nn.Linear(d_model, d_ff)
    self.linear2 = nn.Linear(d_ff, d_model)
    self.dropout = nn.Dropout(dropout)

  def forward(self, x: Tensor):
    return self.linear2(self.dropout(F.relu(self.linear1(x))))


class InputEmbeddings(nn.Module):

  def __init__(self, d_model: int, voc_size: int) -> None:
    super().__init__()
    self.d_model = d_model
    self.voc_size = voc_size
    self.embedding = nn.Embedding(voc_size, d_model)

  def forward(self, x: int) -> Tensor:
    return self.embedding(x) * math.sqrt(self.d_model)


class PositionalEncoding(nn.Module):

  def __init__(self, d_model: int, seq_len: int, dropout: float) -> None:
    super().__init__()
    self.d_model = d_model
    self.seq_len = seq_len
    self.dropout = nn.Dropout(dropout)

    pe = torch.zeros(seq_len, d_model)
    position = torch.arange(seq_len, dtype=torch.float).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)) # (d_model / 2)
    pe[:, 0::2] = torch.sin(position * div_term) # sin(position * (10000 ** (2i / d_model))
    pe[:, 1::2] = torch.cos(position * div_term) # cos(position * (10000 ** (2i / d_model))
    pe = pe.unsqueeze(0)
    self.register_buffer('pe', pe)

  def forward(self, x):
    x = x + (self.pe[:, :x.shape[1], :]).requires_grad_(False) # (batch, seq_len, d_model)
    return self.dropout(x)

class ResidualConnection(nn.Module):

  def __init__(self, features: int, dropout: float) -> None:
    super().__init__()
    self.dropout = nn.Dropout(dropout)
    self.layernorm = LayerNorm(features)

  def forward(self, x, sublayer):
    return x + self.dropout(sublayer(self.layernorm(x)))


class EncoderBlock(nn.Module):

  def __init__(self, features: int, attention_block: AttentionBlock, ff: FeedForwardBlock, dropout: float) -> None:
    super().__init__()
    self.attention_block = attention_block
    self.ff_block = ff
    self.residual_connections = nn.ModuleList([ResidualConnection(features, dropout) for _ in range(2)])

  def forward(self, x, src_mask):
    x = self.residual_connections[0](x, lambda x: self.attention_block(x, x, x, src_mask))
    x = self.residual_connections[1](x, self.ff_block)
    return x

class Encoder(nn.Module):

  def __init__(self, features: int, layers: nn.ModuleList) -> None:
    super().__init__()
    self.layers = layers
    self.norm = LayerNorm(features)

  def forward(self, x, mask):
    for layer in self.layers:
      x = layer(x, mask)
    return self.norm(x)

class DecoderBlock(nn.Module):

  def __init__(self, features: int, self_attention_block: AttentionBlock, cross_attention_block: AttentionBlock, ffn: FeedForwardBlock, dropout: float) -> None:
    super().__init__()
    self.self_attention_block = self_attention_block
    self.cross_attention_block = cross_attention_block
    self.feed_forward_block = ffn
    self.residual_connections = nn.ModuleList([ResidualConnection(features, dropout) for _ in range(3)])

  def forward(self, x, encoder_output, src_mask, tgt_mask):
    x = self.residual_connections[0](x, lambda x: self.self_attention_block(x, x, x, tgt_mask))
    x = self.residual_connections[1](x, lambda x: self.cross_attention_block(x, encoder_output, encoder_output, src_mask))
    x = self.residual_connections[2](x, self.feed_forward_block)
    return x

class Decoder(nn.Module):

    def __init__(self, features: int, layers: nn.ModuleList) -> None:
        super().__init__()
        self.layers = layers
        self.norm = LayerNorm(features)

    def forward(self, x, encoder_output, src_mask, tgt_mask):
        for layer in self.layers:
            x = layer(x, encoder_output, src_mask, tgt_mask)
        return self.norm(x)

class ProjectionLayer(nn.Module):

    def __init__(self, d_model, vocab_size) -> None:
        super().__init__()
        self.proj = nn.Linear(d_model, vocab_size)

    def forward(self, x) -> None:
        # (batch, seq_len, d_model) --> (batch, seq_len, vocab_size)
        return self.proj(x)


class Transformer(nn.Module):

  def __init__(self, encoder: Encoder, decoder: Decoder, src_embed: InputEmbeddings, tgt_embed: InputEmbeddings, src_pos: PositionalEncoding, tgt_pos: PositionalEncoding, projection_layer: ProjectionLayer) -> None:
    super().__init__()
    self.encoder = encoder
    self.decoder = decoder
    self.src_embed = src_embed
    self.tgt_embed = tgt_embed
    self.src_pos = src_pos
    self.tgt_pos = tgt_pos
    self.projection_layer = projection_layer

  def forward(self, src, tgt, src_mask, tgt_mask):
    enc_out = self.encode(src, src_mask)
    dec_out = self.decode(enc_out, src_mask, tgt, tgt_mask)
    return self.project(dec_out)

  def encode(self, src, src_mask):
    # (batch, seq_len, d_model)
    src = self.src_embed(src)
    src = self.src_pos(src)
    return self.encoder(src, src_mask)

  def decode(self, encoder_output: torch.Tensor, src_mask: torch.Tensor, tgt: torch.Tensor, tgt_mask: torch.Tensor):
    # (batch, seq_len, d_model)
    tgt = self.tgt_embed(tgt)
    tgt = self.tgt_pos(tgt)
    return self.decoder(tgt, encoder_output, src_mask, tgt_mask)

  def project(self, x):
    # (batch, seq_len, vocab_size)
    return self.projection_layer(x)

def create_transformer(src_vocab_size: int, tgt_vocab_size: int, src_seq_len: int, tgt_seq_len: int, d_model: int=512, N: int=6, h: int=8, dropout: float=0.1, d_ff: int=2048) -> Transformer:
  # Create the embedding layers
  src_embed = InputEmbeddings(d_model, src_vocab_size)
  tgt_embed = InputEmbeddings(d_model, tgt_vocab_size)

  # Create the positional encoding layers
  src_pos = PositionalEncoding(d_model, src_seq_len, dropout)
  tgt_pos = PositionalEncoding(d_model, tgt_seq_len, dropout)

  # Create the encoder blocks
  encoder_blocks = []
  for _ in range(N):
    encoder_self_attention_block = AttentionBlock(d_model, h, dropout)
    feed_forward_block = FeedForwardBlock(d_model, d_ff, dropout)
    encoder_block = EncoderBlock(d_model, encoder_self_attention_block, feed_forward_block, dropout)
    encoder_blocks.append(encoder_block)

  # Create the decoder blocks
  decoder_blocks = []
  for _ in range(N):
    decoder_self_attention_block = AttentionBlock(d_model, h, dropout)
    decoder_cross_attention_block = AttentionBlock(d_model, h, dropout)
    feed_forward_block = FeedForwardBlock(d_model, d_ff, dropout)
    decoder_block = DecoderBlock(d_model, decoder_self_attention_block, decoder_cross_attention_block, feed_forward_block, dropout)
    decoder_blocks.append(decoder_block)

  # Create the encoder and decoder
  encoder = Encoder(d_model, nn.ModuleList(encoder_blocks))
  decoder = Decoder(d_model, nn.ModuleList(decoder_blocks))

  # Create the projection layer
  projection_layer = ProjectionLayer(d_model, tgt_vocab_size)

  # Create the transformer
  transformer = Transformer(encoder, decoder, src_embed, tgt_embed, src_pos, tgt_pos, projection_layer)

  # Initialize the parameters
  for p in transformer.parameters():
    if p.dim() > 1:
        nn.init.xavier_uniform_(p)

  return transformer

######## Test session ##################
def test_transformer():
    # 1. Define Hyperparameters
    num_batches = 2
    src_vocab_size = 100
    tgt_vocab_size = 100
    src_seq_len = 10
    tgt_seq_len = 12
    d_model = 512

    # 2. Initialize Model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_transformer(src_vocab_size, tgt_vocab_size, src_seq_len, tgt_seq_len, d_model).to(device)

    # 3. Create Dummy Inputs (Word IDs)
    src = torch.randint(0, src_vocab_size, (num_batches, src_seq_len)).to(device)
    tgt = torch.randint(0, tgt_vocab_size, (num_batches, tgt_seq_len)).to(device)

    # 4. Create Dummy Masks (1 = Keep, 0 = Mask)
    # src_mask = torch.ones((num_batches, 1, 1, src_seq_len)).to(device)
    # tgt_mask = torch.ones((num_batches, 1, tgt_seq_len, tgt_seq_len)).to(device)
    print(f"Input Source Shape: {src.shape}") # [2, 10]
    print(f"Input Target Shape: {tgt.shape}") # [2, 12]

    # print(f"Source mask Shape 1: {src_mask}") # 
    # print(f"Target mask Shape 1: {tgt_mask}") #
    src_mask, tgt_mask = create_masks(src, tgt, 0)
    print(f"Source mask Shape 2: {src_mask}") # 
    print(f"Target mask Shape 2: {tgt_mask}") #

    # 5. Run Forward Pass
    model.eval()
    with torch.no_grad():
        # Using the methods you defined in the Transformer class
        encoder_output = model.encode(src, src_mask)
        print(f"Encoder Output Shape: {encoder_output.shape}") # Should be [2, 10, 512]

        decoder_output = model.decode(encoder_output, src_mask, tgt, tgt_mask)
        print(f"Decoder Output Shape: {decoder_output.shape}") # Should be [2, 12, 512]

        logits = model.project(decoder_output)
        print(f"Final Logits Shape: {logits.shape}") # Should be [2, 12, 100]

    print("\n✅ Smoke test passed! No shape mismatches detected.")


test_transformer()
