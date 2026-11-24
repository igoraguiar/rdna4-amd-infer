#!/usr/bin/env python3
"""Small hybrid Qwen3.5 fixture: recurrent state, gated full attention,
partial RoPE, and the quantization families of Qwen3.8 UD-Q4_K_XL.
Usage: python3 tools/make_tiny_qwen35_gguf.py OUT.gguf (numpy only).
"""
import sys
import argparse
import numpy as np
from make_tiny_gguf import (
    ALIGN, GGML_F32, GGML_Q8_0, GGML_Q4_K, GGML_Q5_K, GGML_Q6_K, GGML_IQ4_XS,
    T_U32, T_F32, T_STR, T_ARR, T_I32, anyq, f32, gpt2_vocab, write_gguf,
)


def make(path, wide=False):
    rng = np.random.default_rng(1100)
    dim, ffn, vocab, hd, qd, kvd, inner, conv = 5120 if wide else 256, 512, 320, 256, 512, 256, 256, 512
    a = "qwen35"
    ints = {"block_count": 2, "context_length": 512, "embedding_length": dim,
            "feed_forward_length": ffn, "attention.head_count": 2, "attention.head_count_kv": 1,
            "attention.key_length": hd, "attention.value_length": hd, "rope.dimension_count": 64,
            "ssm.conv_kernel": 4, "ssm.state_size": 128, "ssm.group_count": 1,
            "ssm.time_step_rank": 2, "ssm.inner_size": inner, "full_attention_interval": 2}
    kvs = [("general.architecture", T_STR, a), ("general.name", T_STR, "tiny-qwen35"),
           ("general.alignment", T_U32, ALIGN)]
    kvs += [(a + "." + k, T_U32, v) for k, v in ints.items()]
    kvs += [(a + ".attention.layer_norm_rms_epsilon", T_F32, 1e-6),
            (a + ".rope.freq_base", T_F32, 1000000.0),
            ("tokenizer.ggml.model", T_STR, "gpt2"),
            ("tokenizer.ggml.tokens", T_ARR, (T_STR, gpt2_vocab(vocab))),
            ("tokenizer.ggml.token_type", T_ARR, (T_I32, [1] * vocab)),
            ("tokenizer.ggml.merges", T_ARR, (T_STR, ["Ġ t", "h e"]))]
    tensors = []

    def vec(name, values):
        values = np.asarray(values, dtype=np.float32)
        tensors.append((name, list(values.shape[::-1]), GGML_F32, f32(values)))

    def mat(name, rows, cols, typ):
        # Match all quantized families without needing a quantization library.
        if typ == 11:
            blocks = rng.integers(0, 256, (rows * cols // 256, 110), dtype=np.uint8)
            scales = np.full(len(blocks), 0.0001, dtype=np.float16)
            blocks[:, 108:] = scales.view(np.uint8).reshape(-1, 2)
            raw = blocks.tobytes()
        else:
            raw = anyq(rng, rows, cols, 0.08 / np.sqrt(cols), typ)
        tensors.append((name, [cols, rows], typ, raw))

    mat("token_embd.weight", vocab, dim, GGML_Q8_0)
    for i in range(2):
        p = f"blk.{i}."
        vec(p + "attn_norm.weight", np.ones(dim))
        vec(p + "post_attention_norm.weight", np.ones(dim))
        mat(p + "ffn_gate.weight", ffn, dim, GGML_IQ4_XS)
        mat(p + "ffn_up.weight", ffn, dim, 11 if i == 0 else GGML_Q5_K)
        mat(p + "ffn_down.weight", dim, ffn, GGML_Q6_K)
        if i == 0:
            mat(p + "attn_qkv.weight", conv, dim, GGML_Q5_K)
            mat(p + "attn_gate.weight", inner, dim, GGML_Q5_K)
            mat(p + "ssm_alpha.weight", 2, dim, GGML_Q8_0)
            mat(p + "ssm_beta.weight", 2, dim, GGML_Q8_0)
            vec(p + "ssm_conv1d.weight", rng.normal(0, 0.1, (conv, 4)))
            vec(p + "ssm_dt.bias", np.zeros(2))
            vec(p + "ssm_a", np.full(2, -1.0))
            vec(p + "ssm_norm.weight", np.ones(128))
            mat(p + "ssm_out.weight", dim, inner, GGML_Q8_0)
        else:
            vec(p + "attn_q_norm.weight", np.ones(hd))
            vec(p + "attn_k_norm.weight", np.ones(hd))
            mat(p + "attn_q.weight", 2 * qd, dim, GGML_Q5_K)
            mat(p + "attn_k.weight", kvd, dim, GGML_Q4_K)
            mat(p + "attn_v.weight", kvd, dim, GGML_Q5_K)
            mat(p + "attn_output.weight", dim, qd, GGML_Q6_K)
    vec("output_norm.weight", np.ones(dim))
    mat("output.weight", vocab, dim, GGML_Q6_K)
    write_gguf(path, kvs, tensors)
    print("wrote", path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out")
    parser.add_argument("--wide", action="store_true", help="5120-wide Qwen projections to exercise 160-block Q5_K tails")
    args = parser.parse_args()
    make(args.out, args.wide)
