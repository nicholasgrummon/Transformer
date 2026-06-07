#!/usr/bin/env python3
"""Bare-bones Transformer (Vaswani et al., 2017) trained from scratch on numpy.

No autodiff/NN libraries are used: this file implements its own tiny reverse-mode
autodiff (a graph of `Tensor`s with `.backward()`), the Transformer forward pass
(embeddings, sinusoidal positional encoding, multi-head scaled dot-product
attention, position-wise feed-forward layers, residual connections + layer norm,
encoder/decoder stacks, final linear+softmax) and an Adam optimizer with the
paper's warmup learning-rate schedule. Hyperparameters are scaled down massively
since the vocabulary and dataset here are tiny compared to WMT.

The task: translate English to German using only the 101-word vocabulary in
data/raw/vocabulary.{en,de} (line i of one file is the translation of line i of
the other). Since no parallel corpus exists for these words, a synthetic parallel
corpus of random word sequences is generated from that word-for-word mapping and
used for training; data/raw/test_sentences.en is translated at the end.
"""

import re
from pathlib import Path

import numpy as np

RNG = np.random.default_rng(0)

ROOT = Path(__file__).resolve().parent.parent
PAD, BOS, EOS, UNK = "<pad>", "<bos>", "<eos>", "<unk>"
SPECIALS = [PAD, BOS, EOS, UNK]


# ---------------------------------------------------------------------------
# Minimal reverse-mode autodiff over numpy arrays
# ---------------------------------------------------------------------------

def _unbroadcast(grad, shape):
    """Sum-reduce `grad` back to `shape` after a numpy broadcasted operation."""
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    for axis, size in enumerate(shape):
        if size == 1 and grad.shape[axis] != 1:
            grad = grad.sum(axis=axis, keepdims=True)
    return grad


class Tensor:
    """A numpy array plus the bits needed to backpropagate through it."""

    def __init__(self, data, children=(), op=""):
        self.data = np.asarray(data, dtype=np.float64)
        self.grad = np.zeros_like(self.data)
        self._backward = lambda: None
        self._prev = children
        self._op = op

    # -- graph traversal -------------------------------------------------
    def backward(self):
        topo, visited = [], set()

        def build(node):
            if id(node) not in visited:
                visited.add(id(node))
                for child in node._prev:
                    build(child)
                topo.append(node)

        build(self)
        self.grad = np.ones_like(self.data)
        for node in reversed(topo):
            node._backward()

    # -- elementwise arithmetic ------------------------------------------
    def __add__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor(self.data + other.data, (self, other), "+")

        def _backward():
            self.grad += _unbroadcast(out.grad, self.data.shape)
            other.grad += _unbroadcast(out.grad, other.data.shape)

        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor(self.data * other.data, (self, other), "*")

        def _backward():
            self.grad += _unbroadcast(other.data * out.grad, self.data.shape)
            other.grad += _unbroadcast(self.data * out.grad, other.data.shape)

        out._backward = _backward
        return out

    def __pow__(self, exponent):
        assert isinstance(exponent, (int, float))
        out = Tensor(self.data ** exponent, (self,), "**")

        def _backward():
            self.grad += (exponent * self.data ** (exponent - 1)) * out.grad

        out._backward = _backward
        return out

    def __neg__(self):
        return self * -1.0

    def __sub__(self, other):
        return self + (-(other if isinstance(other, Tensor) else Tensor(other)))

    def __rsub__(self, other):
        return Tensor(other) + (-self)

    def __truediv__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        return self * other ** -1.0

    __radd__ = __add__
    __rmul__ = __mul__

    # -- matrix / shape ops ------------------------------------------------
    def matmul(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor(self.data @ other.data, (self, other), "matmul")

        def _backward():
            a, b = self.data, other.data
            self.grad += _unbroadcast(out.grad @ np.swapaxes(b, -1, -2), a.shape)
            other.grad += _unbroadcast(np.swapaxes(a, -1, -2) @ out.grad, b.shape)

        out._backward = _backward
        return out

    __matmul__ = matmul

    def transpose(self, axes):
        out = Tensor(np.transpose(self.data, axes), (self,), "transpose")
        inverse = np.argsort(axes)

        def _backward():
            self.grad += np.transpose(out.grad, inverse)

        out._backward = _backward
        return out

    def reshape(self, shape):
        original_shape = self.data.shape
        out = Tensor(self.data.reshape(shape), (self,), "reshape")

        def _backward():
            self.grad += out.grad.reshape(original_shape)

        out._backward = _backward
        return out

    # -- reductions ---------------------------------------------------------
    def sum(self, axis=None, keepdims=False):
        out = Tensor(self.data.sum(axis=axis, keepdims=keepdims), (self,), "sum")

        def _backward():
            grad = out.grad
            if not keepdims and axis is not None:
                grad = np.expand_dims(grad, axis)
            self.grad += np.ones_like(self.data) * grad

        out._backward = _backward
        return out

    def mean(self, axis=None, keepdims=False):
        count = self.data.size if axis is None else self.data.shape[axis]
        return self.sum(axis=axis, keepdims=keepdims) * (1.0 / count)

    # -- nonlinearities ------------------------------------------------------
    def relu(self):
        out = Tensor(np.maximum(self.data, 0.0), (self,), "relu")

        def _backward():
            self.grad += (self.data > 0.0) * out.grad

        out._backward = _backward
        return out


def softmax(t, axis=-1):
    x = t.data
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exp = np.exp(shifted)
    probs = exp / np.sum(exp, axis=axis, keepdims=True)
    out = Tensor(probs, (t,), "softmax")

    def _backward():
        g = out.grad
        dot = np.sum(g * probs, axis=axis, keepdims=True)
        t.grad += probs * (g - dot)

    out._backward = _backward
    return out


def embedding_lookup(table, ids):
    """Gather rows `ids` (int array) from embedding matrix `table` (Tensor)."""
    out = Tensor(table.data[ids], (table,), "embedding")

    def _backward():
        np.add.at(table.grad, ids, out.grad)

    out._backward = _backward
    return out


def cross_entropy(logits, target_ids, mask):
    """Mean negative log-likelihood of `target_ids` under softmax(logits).

    logits: Tensor (N, vocab); target_ids: int array (N,); mask: float array (N,)
    with 1.0 for real (non-pad) positions and 0.0 for positions to ignore.
    """
    x = logits.data
    shifted = x - np.max(x, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    probs = exp / np.sum(exp, axis=-1, keepdims=True)
    n = mask.sum()
    rows = np.arange(len(target_ids))
    chosen = probs[rows, target_ids]
    loss_value = -np.sum(np.log(chosen + 1e-12) * mask) / n
    out = Tensor(loss_value, (logits,), "cross_entropy")

    def _backward():
        grad = probs.copy()
        grad[rows, target_ids] -= 1.0
        grad *= (mask / n)[:, None]
        logits.grad += grad * out.grad

    out._backward = _backward
    return out


# ---------------------------------------------------------------------------
# Transformer building blocks (Vaswani et al., 2017, section 3)
# ---------------------------------------------------------------------------

def linear(x, weight, bias=None):
    out = x @ weight
    return out + bias if bias is not None else out


def layer_norm(x, gamma, beta, eps=1e-6):
    mu = x.mean(axis=-1, keepdims=True)
    centered = x - mu
    variance = (centered * centered).mean(axis=-1, keepdims=True)
    normalized = centered * (variance + eps) ** -0.5
    return normalized * gamma + beta


def sinusoidal_positional_encoding(length, d_model):
    position = np.arange(length)[:, None]
    dim = np.arange(d_model)[None, :]
    angle_rates = 1.0 / np.power(10000.0, (2 * (dim // 2)) / d_model)
    angles = position * angle_rates
    pe = np.zeros((length, d_model))
    pe[:, 0::2] = np.sin(angles[:, 0::2])
    pe[:, 1::2] = np.cos(angles[:, 1::2])
    return pe


def split_heads(x, h, d_head):
    batch, seq_len, _ = x.data.shape
    return x.reshape((batch, seq_len, h, d_head)).transpose((0, 2, 1, 3))


def merge_heads(x):
    batch, h, seq_len, d_head = x.data.shape
    return x.transpose((0, 2, 1, 3)).reshape((batch, seq_len, h * d_head))


def multi_head_attention(query, key, value, p, h, d_k, d_v, mask=None):
    q = split_heads(linear(query, p["w_q"]), h, d_k)
    k = split_heads(linear(key, p["w_k"]), h, d_k)
    v = split_heads(linear(value, p["w_v"]), h, d_v)

    scores = (q @ k.transpose((0, 1, 3, 2))) * (1.0 / np.sqrt(d_k))
    if mask is not None:
        scores = scores + mask
    attn = softmax(scores, axis=-1)
    context = merge_heads(attn @ v)
    return linear(context, p["w_o"])


def feed_forward(x, p):
    return linear(linear(x, p["w1"], p["b1"]).relu(), p["w2"], p["b2"])


def residual_block(x, sublayer_out, gamma, beta):
    return layer_norm(x + sublayer_out, gamma, beta)


def encoder_layer(x, p, hp, mask):
    attn_out = multi_head_attention(x, x, x, p["self_attn"], hp.h, hp.d_k, hp.d_v, mask)
    x = residual_block(x, attn_out, p["ln1_gamma"], p["ln1_beta"])
    ffn_out = feed_forward(x, p["ffn"])
    return residual_block(x, ffn_out, p["ln2_gamma"], p["ln2_beta"])


def decoder_layer(x, enc_out, p, hp, self_mask, cross_mask):
    self_attn_out = multi_head_attention(x, x, x, p["self_attn"], hp.h, hp.d_k, hp.d_v, self_mask)
    x = residual_block(x, self_attn_out, p["ln1_gamma"], p["ln1_beta"])
    cross_attn_out = multi_head_attention(x, enc_out, enc_out, p["cross_attn"], hp.h, hp.d_k, hp.d_v, cross_mask)
    x = residual_block(x, cross_attn_out, p["ln2_gamma"], p["ln2_beta"])
    ffn_out = feed_forward(x, p["ffn"])
    return residual_block(x, ffn_out, p["ln3_gamma"], p["ln3_beta"])


# ---------------------------------------------------------------------------
# Hyperparameters & parameter initialization
# ---------------------------------------------------------------------------

class Hyperparams:
    def __init__(self, vocab_size, d_model=64, d_ff=128, n_layers=2, h=4, max_len=32):
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.d_ff = d_ff
        self.n_layers = n_layers
        self.h = h
        self.d_k = d_model // h
        self.d_v = d_model // h
        self.max_len = max_len


def glorot(shape):
    fan_in, fan_out = shape[0], shape[-1]
    limit = np.sqrt(6.0 / (fan_in + fan_out))
    return Tensor(RNG.uniform(-limit, limit, size=shape))


def zeros(shape):
    return Tensor(np.zeros(shape))


def ones(shape):
    return Tensor(np.ones(shape))


def init_attention_params(d_model, h, d_k, d_v):
    return {
        "w_q": glorot((d_model, h * d_k)),
        "w_k": glorot((d_model, h * d_k)),
        "w_v": glorot((d_model, h * d_v)),
        "w_o": glorot((h * d_v, d_model)),
    }


def init_ffn_params(d_model, d_ff):
    return {
        "w1": glorot((d_model, d_ff)),
        "b1": zeros((d_ff,)),
        "w2": glorot((d_ff, d_model)),
        "b2": zeros((d_model,)),
    }


def init_encoder_layer(hp):
    return {
        "self_attn": init_attention_params(hp.d_model, hp.h, hp.d_k, hp.d_v),
        "ffn": init_ffn_params(hp.d_model, hp.d_ff),
        "ln1_gamma": ones((hp.d_model,)), "ln1_beta": zeros((hp.d_model,)),
        "ln2_gamma": ones((hp.d_model,)), "ln2_beta": zeros((hp.d_model,)),
    }


def init_decoder_layer(hp):
    return {
        "self_attn": init_attention_params(hp.d_model, hp.h, hp.d_k, hp.d_v),
        "cross_attn": init_attention_params(hp.d_model, hp.h, hp.d_k, hp.d_v),
        "ffn": init_ffn_params(hp.d_model, hp.d_ff),
        "ln1_gamma": ones((hp.d_model,)), "ln1_beta": zeros((hp.d_model,)),
        "ln2_gamma": ones((hp.d_model,)), "ln2_beta": zeros((hp.d_model,)),
        "ln3_gamma": ones((hp.d_model,)), "ln3_beta": zeros((hp.d_model,)),
    }


def init_params(src_vocab_size, tgt_vocab_size, hp):
    return {
        "src_embed": glorot((src_vocab_size, hp.d_model)),
        "tgt_embed": glorot((tgt_vocab_size, hp.d_model)),
        "encoder": [init_encoder_layer(hp) for _ in range(hp.n_layers)],
        "decoder": [init_decoder_layer(hp) for _ in range(hp.n_layers)],
        "out_proj": glorot((hp.d_model, tgt_vocab_size)),
        "out_bias": zeros((tgt_vocab_size,)),
    }


def collect_tensors(obj, out):
    if isinstance(obj, Tensor):
        out.append(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            collect_tensors(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            collect_tensors(v, out)
    return out


# ---------------------------------------------------------------------------
# Forward pass: encode -> decode -> project to vocabulary logits
# ---------------------------------------------------------------------------

def embed_with_position(table, ids, pe, hp):
    scaled = embedding_lookup(table, ids) * np.sqrt(hp.d_model)
    return scaled + Tensor(pe[: ids.shape[1]])


def encode(src_ids, params, hp, pe, src_mask):
    x = embed_with_position(params["src_embed"], src_ids, pe, hp)
    for layer_params in params["encoder"]:
        x = encoder_layer(x, layer_params, hp, src_mask)
    return x


def decode(tgt_ids, enc_out, params, hp, pe, self_mask, cross_mask):
    x = embed_with_position(params["tgt_embed"], tgt_ids, pe, hp)
    for layer_params in params["decoder"]:
        x = decoder_layer(x, enc_out, layer_params, hp, self_mask, cross_mask)
    return x


def project_to_logits(decoder_out, params):
    batch, seq_len, d_model = decoder_out.data.shape
    flat = decoder_out.reshape((batch * seq_len, d_model))
    logits = linear(flat, params["out_proj"], params["out_bias"])
    return logits.reshape((batch, seq_len, -1))


def make_padding_mask(ids, pad_id):
    """Shape (batch, 1, 1, seq) additive mask: 0 for real tokens, -inf for pad."""
    return ((ids == pad_id) * -1e9)[:, None, None, :]


def make_causal_mask(seq_len):
    """Shape (1, 1, seq, seq) additive mask preventing attention to future tokens."""
    return (np.triu(np.ones((seq_len, seq_len)), k=1) * -1e9)[None, None, :, :]


def forward(src_ids, tgt_in_ids, params, hp, pe):
    src_mask = make_padding_mask(src_ids, PAD_ID)
    tgt_mask = make_causal_mask(tgt_in_ids.shape[1]) + make_padding_mask(tgt_in_ids, PAD_ID)
    enc_out = encode(src_ids, params, hp, pe, src_mask)
    dec_out = decode(tgt_in_ids, enc_out, params, hp, pe, tgt_mask, src_mask)
    return project_to_logits(dec_out, params)


# ---------------------------------------------------------------------------
# Adam optimizer with the paper's warm-up / inverse-sqrt learning-rate schedule
# ---------------------------------------------------------------------------

class Adam:
    def __init__(self, params, d_model, warmup_steps=100, beta1=0.9, beta2=0.98, eps=1e-9):
        self.params = params
        self.d_model = d_model
        self.warmup_steps = warmup_steps
        self.beta1, self.beta2, self.eps = beta1, beta2, eps
        self.m = [np.zeros_like(p.data) for p in params]
        self.v = [np.zeros_like(p.data) for p in params]
        self.t = 0

    def lr(self):
        step = max(self.t, 1)
        return self.d_model ** -0.5 * min(step ** -0.5, step * self.warmup_steps ** -1.5)

    def step(self):
        self.t += 1
        lr = self.lr()
        for i, p in enumerate(self.params):
            g = p.grad
            self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * g
            self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * (g * g)
            m_hat = self.m[i] / (1 - self.beta1 ** self.t)
            v_hat = self.v[i] / (1 - self.beta2 ** self.t)
            p.data -= lr * m_hat / (np.sqrt(v_hat) + self.eps)

    def zero_grad(self):
        for p in self.params:
            p.grad = np.zeros_like(p.data)


# ---------------------------------------------------------------------------
# Vocabulary, synthetic parallel data, and batching
# ---------------------------------------------------------------------------

def load_word_list(path):
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_vocab(words):
    vocab = SPECIALS + words
    word_to_id = {w: i for i, w in enumerate(vocab)}
    return vocab, word_to_id


PAD_ID = SPECIALS.index(PAD)
BOS_ID = SPECIALS.index(BOS)
EOS_ID = SPECIALS.index(EOS)
UNK_ID = SPECIALS.index(UNK)


def make_synthetic_corpus(n_pairs, min_len, max_len, vocab_words_count, rng):
    """Random word-index sequences; translation = same indices (vocab files are
    line-aligned word-for-word translations), each wrapped with bos/eos ids."""
    pairs = []
    for _ in range(n_pairs):
        length = int(rng.integers(min_len, max_len + 1))
        word_ids = rng.integers(0, vocab_words_count, size=length)
        ids = [BOS_ID] + [int(w) + len(SPECIALS) for w in word_ids] + [EOS_ID]
        pairs.append((ids, list(ids)))
    return pairs


def pad_batch(sequences, pad_id):
    max_len = max(len(s) for s in sequences)
    return np.array([s + [pad_id] * (max_len - len(s)) for s in sequences])


def make_batches(pairs, batch_size, rng):
    order = rng.permutation(len(pairs))
    for start in range(0, len(order), batch_size):
        batch = [pairs[i] for i in order[start:start + batch_size]]
        src = pad_batch([s for s, _ in batch], PAD_ID)
        tgt = pad_batch([t for _, t in batch], PAD_ID)
        yield src, tgt[:, :-1], tgt[:, 1:]


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(params, hp, pe, pairs, epochs, batch_size, rng):
    tensors = collect_tensors(params, [])
    optimizer = Adam(tensors, hp.d_model)
    for epoch in range(1, epochs + 1):
        losses = []
        for src, tgt_in, tgt_out in make_batches(pairs, batch_size, rng):
            logits = forward(src, tgt_in, params, hp, pe)
            batch, seq_len, vocab = logits.data.shape
            flat_logits = logits.reshape((batch * seq_len, vocab))
            mask = (tgt_out != PAD_ID).astype(np.float64).reshape(-1)
            loss = cross_entropy(flat_logits, tgt_out.reshape(-1), mask)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.data))
        print(f"epoch {epoch:3d}  loss {np.mean(losses):.4f}  lr {optimizer.lr():.2e}")


# ---------------------------------------------------------------------------
# Greedy decoding / translation
# ---------------------------------------------------------------------------

def tokenize_english(sentence, word_to_id):
    words = re.findall(r"[A-Za-z']+", sentence.lower())
    return [word_to_id.get(w, UNK_ID) for w in words]


def translate(sentence, params, hp, pe, src_word_to_id, tgt_vocab, max_len=20):
    src_ids = np.array([[BOS_ID] + tokenize_english(sentence, src_word_to_id) + [EOS_ID]])
    src_mask = make_padding_mask(src_ids, PAD_ID)
    enc_out = encode(src_ids, params, hp, pe, src_mask)

    tgt_ids = [BOS_ID]
    for _ in range(max_len):
        tgt_arr = np.array([tgt_ids])
        self_mask = make_causal_mask(tgt_arr.shape[1])
        dec_out = decode(tgt_arr, enc_out, params, hp, pe, self_mask, src_mask)
        logits = project_to_logits(dec_out, params)
        next_id = int(np.argmax(logits.data[0, -1]))
        tgt_ids.append(next_id)
        if next_id == EOS_ID:
            break

    words = [tgt_vocab[i] for i in tgt_ids[1:] if i not in (BOS_ID, EOS_ID, PAD_ID)]
    return " ".join(words)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    raw_dir = ROOT / "data" / "raw"
    en_words = load_word_list(raw_dir / "vocabulary.en")
    de_words = load_word_list(raw_dir / "vocabulary.de")
    assert len(en_words) == len(de_words), "vocabulary.en and vocabulary.de must be line-aligned"

    src_vocab, src_word_to_id = build_vocab(en_words)
    tgt_vocab, _ = build_vocab(de_words)

    hp = Hyperparams(vocab_size=len(tgt_vocab), d_model=64, d_ff=128, n_layers=2, h=4, max_len=32)
    pe = sinusoidal_positional_encoding(hp.max_len, hp.d_model)
    params = init_params(len(src_vocab), len(tgt_vocab), hp)

    pairs = make_synthetic_corpus(n_pairs=600, min_len=2, max_len=8,
                                  vocab_words_count=len(en_words), rng=RNG)
    train(params, hp, pe, pairs, epochs=30, batch_size=32, rng=RNG)

    print()
    out_dir = ROOT / "data" / "outs"
    out_dir.mkdir(parents=True, exist_ok=True)
    test_path = raw_dir / "test_sentences.en"
    lines = []
    for sentence in load_word_list(test_path):
        translation = translate(sentence, params, hp, pe, src_word_to_id, tgt_vocab)
        print(f"EN: {sentence}")
        print(f"DE: {translation}")
        print()
        lines.append(f"EN: {sentence}\nDE: {translation}\n")

    out_path = out_dir / "translations.txt"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote translations to {out_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
